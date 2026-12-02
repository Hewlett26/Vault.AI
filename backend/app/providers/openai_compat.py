"""Generic adapter for any OpenAI-compatible chat API (OpenAI, Groq, Ollama, OpenRouter, Mistral, xAI, DeepSeek...)."""
from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable, Sequence

import httpx

from .base import (ChatMessage, Completion, LLMProvider, ModelCapabilities, ModelInfo, ProviderAuthError,
                   ProviderBadRequest, ProviderBadResponse, ProviderError, ProviderModelUnavailable,
                   ProviderRateLimited, ProviderTimeout, ProviderUnavailable, Usage)

_KINDS = [("audio", re.compile(r"whisper|tts|playai|orpheus|speech|transcri|realtime|audio", re.I)),
          ("safety", re.compile(r"guard|safeguard|moderat", re.I)),
          ("embedding", re.compile(r"embed|rerank", re.I)),
          ("image", re.compile(r"dall-e|image|imagen|sora|veo|diffusion", re.I))]


def classify_generic(model_id: str) -> str:
    """Non-text models are recognised by id. Anything unrecognised is treated as a text chat model."""
    for kind, rx in _KINDS:
        if rx.search(model_id):
            return kind
    return "chat"


def provider_message(body: str) -> str:
    try:
        err = json.loads(body).get("error", {})
        msg = err.get("message", "") if isinstance(err, dict) else str(err)
    except (ValueError, AttributeError):
        msg = ""
    return str(msg)[:200]


def map_error(status: int, headers, body: str, model: str | None = None, label: str = "The AI provider",
              not_found: Callable[[str | None], str] | None = None) -> ProviderError:
    detail = provider_message(body)
    if status in (401, 403):
        return ProviderAuthError(f"{label} rejected the configured API key.")
    if status == 404:
        if not_found:
            return ProviderModelUnavailable(not_found(model))
        which = f'The model "{model}"' if model else "That model"
        return ProviderModelUnavailable(
            f"{which} isn't available from {label}. It may have been retired, or it may not be a text chat model. Choose another model.")
    if status == 429:
        try:
            ra = float(headers.get("retry-after", ""))
        except ValueError:
            ra = None
        return ProviderRateLimited(f"{label} rate limit reached. Try again shortly.", retry_after=ra)
    if status == 400:
        return ProviderBadRequest(f"{label} rejected the request. {detail}".strip())
    if status >= 500:
        return ProviderUnavailable(f"{label} is temporarily unavailable.")
    return ProviderBadResponse(f"Unexpected response from {label} (HTTP {status}).")


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, provider_id: str, base_url: str, api_key: str = "", *, label: str | None = None,
                 client: httpx.AsyncClient | None = None, timeout: float = 60.0,
                 classify: Callable[[str], str] = classify_generic, token_param: str = "max_tokens",
                 skip_temperature: re.Pattern | None = None, unreachable: str | None = None,
                 not_found: Callable[[str | None], str] | None = None):
        self.id, self._base, self._key = provider_id, base_url.rstrip("/"), api_key
        self._label = label or provider_id
        self._client_inst, self._timeout, self._classify = client, timeout, classify
        self._token_param, self._skip_temp, self._not_found = token_param, skip_temperature, not_found
        self._unreachable = unreachable or f"Could not reach {self._label}."

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        return h

    @asynccontextmanager
    async def _client(self):
        if self._client_inst is not None:
            yield self._client_inst
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as c:
                yield c

    def _err(self, status, headers, body, model=None) -> ProviderError:
        return map_error(status, headers, body, model, self._label, self._not_found)

    async def _request(self, method: str, path: str, body: dict | None = None, model: str | None = None) -> dict:
        try:
            async with self._client() as c:
                r = await c.request(method, self._base + path, json=body, headers=self._headers())
        except httpx.TimeoutException:
            raise ProviderTimeout(f"{self._label} took too long to respond.")
        except httpx.TransportError:
            raise ProviderUnavailable(self._unreachable)
        if r.status_code >= 400:
            raise self._err(r.status_code, r.headers, r.text, model)
        try:
            data = r.json()
        except ValueError:
            raise ProviderBadResponse(f"{self._label} returned an unreadable response.")
        if not isinstance(data, dict):
            raise ProviderBadResponse(f"{self._label} returned an unreadable response.")
        return data

    def _payload(self, model, messages, temperature, max_tokens, stream=False) -> dict:
        p = {"model": model, "stream": stream, "messages": [{"role": m.role, "content": m.content} for m in messages]}
        if not (self._skip_temp and self._skip_temp.search(model)):
            p["temperature"] = temperature
        if max_tokens:
            p[self._token_param] = max_tokens
        return p

    async def list_models(self) -> list[ModelInfo]:
        data = await self._request("GET", "/models")
        items = data.get("data")
        if not isinstance(items, list):
            raise ProviderBadResponse(f"{self._label} returned an unreadable model list.")
        return [ModelInfo(id=i["id"], context_window=i.get("context_window"), owned_by=i.get("owned_by"),
                          kind="inactive" if i.get("active") is False else self._classify(i["id"]))
                for i in items if isinstance(i, dict) and "id" in i]

    def capabilities(self, model: ModelInfo | None) -> ModelCapabilities:
        return ModelCapabilities(text=True, streaming=True, context_window=model.context_window if model else None)

    async def generate(self, model: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
                       max_tokens: int | None = None) -> Completion:
        data = await self._request("POST", "/chat/completions", self._payload(model, messages, temperature, max_tokens), model=model)
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderBadResponse(f"{self._label} returned an unexpected response shape.")
        if not isinstance(text, str):
            raise ProviderBadResponse(f"{self._label} returned an unexpected response shape.")
        u = data.get("usage") or {}
        usage = Usage(u.get("prompt_tokens"), u.get("completion_tokens"), u.get("total_tokens")) if u else None
        return Completion(text=text, model=data.get("model", model), usage=usage)

    async def stream(self, model: str, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
                     max_tokens: int | None = None) -> AsyncIterator[str]:
        body = self._payload(model, messages, temperature, max_tokens, stream=True)
        try:
            async with self._client() as c:
                async with c.stream("POST", self._base + "/chat/completions", json=body, headers=self._headers()) as r:
                    if r.status_code >= 400:
                        raise self._err(r.status_code, r.headers, (await r.aread()).decode("utf-8", "replace"), model)
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == "[DONE]":
                            return
                        try:
                            delta = json.loads(chunk)["choices"][0].get("delta", {}).get("content")
                        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                            raise ProviderBadResponse(f"{self._label} sent a malformed stream.")
                        if delta:
                            yield delta
        except httpx.TimeoutException:
            raise ProviderTimeout(f"{self._label} took too long to respond.")
        except httpx.TransportError:
            raise ProviderUnavailable(self._unreachable)
