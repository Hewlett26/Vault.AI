"""Anthropic (Claude) adapter: native Messages API."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import AsyncIterator, Sequence

import httpx

from .base import (ChatMessage, Completion, LLMProvider, ModelCapabilities, ModelInfo, ProviderAuthError,
                   ProviderBadRequest, ProviderBadResponse, ProviderError, ProviderModelUnavailable,
                   ProviderRateLimited, ProviderTimeout, ProviderUnavailable, Usage)
from .openai_compat import provider_message

BASE_URL = "https://api.anthropic.com/v1"


def to_turns(messages: Sequence[ChatMessage]) -> tuple[str, list[dict]]:
    """Anthropic wants the system prompt separate and strictly alternating user/assistant turns that start with user."""
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    turns: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "assistant" if m.role == "assistant" else "user"
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n\n" + m.content
        elif turns or role == "user":
            turns.append({"role": role, "content": m.content})
    return system, turns


def map_error(status: int, headers, body: str, model: str | None = None) -> ProviderError:
    detail = provider_message(body)
    if status in (401, 403):
        return ProviderAuthError("Anthropic rejected the configured API key.")
    if status == 404:
        return ProviderModelUnavailable(f'The model "{model}" isn\'t available from Anthropic. Choose another model.' if model
                                        else "That model isn't available from Anthropic. Choose another model.")
    if status == 429:
        try:
            ra = float(headers.get("retry-after", ""))
        except ValueError:
            ra = None
        return ProviderRateLimited("Anthropic rate limit reached. Try again shortly.", retry_after=ra)
    if status == 400 or status == 413:
        return ProviderBadRequest(f"Anthropic rejected the request. {detail}".strip())
    if status >= 500:  # includes 529 "overloaded"
        return ProviderUnavailable("Anthropic is temporarily overloaded or unavailable.")
    return ProviderBadResponse(f"Unexpected response from Anthropic (HTTP {status}).")


class AnthropicProvider(LLMProvider):
    id = "anthropic"

    def __init__(self, api_key: str, *, client: httpx.AsyncClient | None = None, timeout: float = 60.0, base_url: str = BASE_URL):
        self._key, self._client_inst, self._timeout, self._base = api_key, client, timeout, base_url.rstrip("/")

    def _headers(self):
        return {"x-api-key": self._key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}

    @asynccontextmanager
    async def _client(self):
        if self._client_inst is not None:
            yield self._client_inst
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as c:
                yield c

    async def _request(self, method, path, body=None, model=None) -> dict:
        try:
            async with self._client() as c:
                r = await c.request(method, self._base + path, json=body, headers=self._headers())
        except httpx.TimeoutException:
            raise ProviderTimeout("Anthropic took too long to respond.")
        except httpx.TransportError:
            raise ProviderUnavailable("Could not reach Anthropic.")
        if r.status_code >= 400:
            raise map_error(r.status_code, r.headers, r.text, model)
        try:
            data = r.json()
        except ValueError:
            raise ProviderBadResponse("Anthropic returned an unreadable response.")
        if not isinstance(data, dict):
            raise ProviderBadResponse("Anthropic returned an unreadable response.")
        return data

    @staticmethod
    def _payload(model, messages, temperature, max_tokens, stream=False) -> dict:
        system, turns = to_turns(messages)
        p = {"model": model, "max_tokens": max_tokens or 1024, "messages": turns, "stream": stream}
        if system:
            p["system"] = system
        if temperature is not None:
            p["temperature"] = min(max(temperature, 0), 1)   # Anthropic accepts 0..1
        return p

    async def list_models(self) -> list[ModelInfo]:
        data = await self._request("GET", "/models?limit=1000")
        items = data.get("data")
        if not isinstance(items, list):
            raise ProviderBadResponse("Anthropic returned an unreadable model list.")
        return [ModelInfo(id=i["id"], context_window=i.get("max_input_tokens"), owned_by="anthropic")
                for i in items if isinstance(i, dict) and "id" in i]

    def capabilities(self, model: ModelInfo | None) -> ModelCapabilities:
        return ModelCapabilities(text=True, streaming=True, context_window=model.context_window if model else None)

    async def generate(self, model, messages, *, temperature=0.2, max_tokens=None) -> Completion:
        data = await self._request("POST", "/messages", self._payload(model, messages, temperature, max_tokens), model=model)
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ProviderBadResponse("Anthropic returned an unexpected response shape.")
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        u = data.get("usage") or {}
        usage = Usage(u.get("input_tokens"), u.get("output_tokens"),
                      (u.get("input_tokens") or 0) + (u.get("output_tokens") or 0)) if u else None
        return Completion(text=text, model=data.get("model", model), usage=usage)

    async def stream(self, model, messages, *, temperature=0.2, max_tokens=None) -> AsyncIterator[str]:
        body = self._payload(model, messages, temperature, max_tokens, stream=True)
        try:
            async with self._client() as c:
                async with c.stream("POST", self._base + "/messages", json=body, headers=self._headers()) as r:
                    if r.status_code >= 400:
                        raise map_error(r.status_code, r.headers, (await r.aread()).decode("utf-8", "replace"), model)
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            ev = json.loads(line[5:].strip())
                        except ValueError:
                            raise ProviderBadResponse("Anthropic sent a malformed stream.")
                        t = ev.get("type")
                        if t == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                            if ev["delta"].get("text"):
                                yield ev["delta"]["text"]
                        elif t == "message_stop":
                            return
                        elif t == "error":
                            kind = ev.get("error", {}).get("type", "")
                            if kind == "overloaded_error":
                                raise ProviderUnavailable("Anthropic is temporarily overloaded. Try again shortly.")
                            if kind == "rate_limit_error":
                                raise ProviderRateLimited("Anthropic rate limit reached. Try again shortly.")
                            if kind == "authentication_error":
                                raise ProviderAuthError("Anthropic rejected the configured API key.")
                            raise ProviderBadResponse("Anthropic reported an error while answering.")
        except httpx.TimeoutException:
            raise ProviderTimeout("Anthropic took too long to respond.")
        except httpx.TransportError:
            raise ProviderUnavailable("Could not reach Anthropic.")
