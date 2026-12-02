"""Google Gemini adapter: native generateContent API. The key is sent in a header, never in the URL."""
from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from typing import AsyncIterator, Sequence

import httpx

from .base import (ChatMessage, Completion, LLMProvider, ModelCapabilities, ModelInfo, ProviderAuthError,
                   ProviderBadRequest, ProviderBadResponse, ProviderError, ProviderModelUnavailable,
                   ProviderRateLimited, ProviderTimeout, ProviderUnavailable, Usage)
from .openai_compat import provider_message

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_NOT_TEXT = [("embedding", re.compile(r"embed", re.I)), ("audio", re.compile(r"tts|audio|live|native-audio", re.I)),
             ("image", re.compile(r"image|imagen|veo", re.I)), ("other", re.compile(r"aqa|robotics|computer-use", re.I))]


def classify_google_id(model_id: str) -> str:
    for kind, rx in _NOT_TEXT:
        if rx.search(model_id):
            return kind
    return "chat"


def map_error(status: int, headers, body: str, model: str | None = None) -> ProviderError:
    detail = provider_message(body)
    if status in (401, 403) or (status == 400 and ("API key" in body or "API_KEY_INVALID" in body)):
        return ProviderAuthError("Google rejected the configured API key (or denied access).")
    if status == 404:
        return ProviderModelUnavailable(f'The model "{model}" isn\'t available from Google. Choose another model.' if model
                                        else "That model isn't available from Google. Choose another model.")
    if status == 429:
        return ProviderRateLimited("Google rate limit reached. Try again shortly.")
    if status == 400:
        return ProviderBadRequest(f"Google rejected the request. {detail}".strip())
    if status >= 500:
        return ProviderUnavailable("Google's AI service is temporarily unavailable.")
    return ProviderBadResponse(f"Unexpected response from Google (HTTP {status}).")


def build_contents(messages: Sequence[ChatMessage], model: str) -> tuple[str, list[dict]]:
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    turns: list[dict] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "model" if m.role == "assistant" else "user"
        if turns and turns[-1]["role"] == role:
            turns[-1]["parts"][0]["text"] += "\n\n" + m.content
        elif turns or role == "user":
            turns.append({"role": role, "parts": [{"text": m.content}]})
    if model.lower().startswith("gemma") and system and turns:   # Gemma models don't accept a system instruction
        turns[0]["parts"][0]["text"] = system + "\n\n" + turns[0]["parts"][0]["text"]
        system = ""
    return system, turns


def _extract(data: dict) -> str:
    cands = data.get("candidates") or []
    if not cands:
        reason = (data.get("promptFeedback") or {}).get("blockReason")
        raise ProviderBadResponse(f"Gemini blocked the request ({reason})." if reason else "Gemini returned no answer.")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    if not text and cands[0].get("finishReason") in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT"):
        raise ProviderBadResponse(f"Gemini stopped the answer ({cands[0]['finishReason'].lower()} filter). Try rephrasing.")
    return text


class GoogleProvider(LLMProvider):
    id = "google"

    def __init__(self, api_key: str, *, client: httpx.AsyncClient | None = None, timeout: float = 60.0, base_url: str = BASE_URL):
        self._key, self._client_inst, self._timeout, self._base = api_key, client, timeout, base_url.rstrip("/")

    def _headers(self):
        return {"x-goog-api-key": self._key, "Content-Type": "application/json"}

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
            raise ProviderTimeout("Google took too long to respond.")
        except httpx.TransportError:
            raise ProviderUnavailable("Could not reach Google's AI service.")
        if r.status_code >= 400:
            raise map_error(r.status_code, r.headers, r.text, model)
        try:
            data = r.json()
        except ValueError:
            raise ProviderBadResponse("Google returned an unreadable response.")
        if not isinstance(data, dict):
            raise ProviderBadResponse("Google returned an unreadable response.")
        return data

    @staticmethod
    def _body(model, messages, temperature, max_tokens) -> dict:
        system, contents = build_contents(messages, model)
        gc = {"temperature": temperature}
        if max_tokens:
            gc["maxOutputTokens"] = max_tokens
        b = {"contents": contents, "generationConfig": gc}
        if system:
            b["systemInstruction"] = {"parts": [{"text": system}]}
        return b

    async def list_models(self) -> list[ModelInfo]:
        out, token = [], ""
        for _ in range(5):
            data = await self._request("GET", "/models?pageSize=1000" + (f"&pageToken={token}" if token else ""))
            for m in data.get("models") or []:
                if not isinstance(m, dict) or "name" not in m:
                    continue
                mid = m["name"].removeprefix("models/")
                can_chat = "generateContent" in (m.get("supportedGenerationMethods") or [])
                kind = classify_google_id(mid) if can_chat else ("embedding" if "embed" in mid else "other")
                out.append(ModelInfo(id=mid, context_window=m.get("inputTokenLimit"), owned_by="google", kind=kind))
            token = data.get("nextPageToken") or ""
            if not token:
                break
        return out

    def capabilities(self, model: ModelInfo | None) -> ModelCapabilities:
        return ModelCapabilities(text=True, streaming=True, context_window=model.context_window if model else None)

    async def generate(self, model, messages, *, temperature=0.2, max_tokens=None) -> Completion:
        data = await self._request("POST", f"/models/{model}:generateContent", self._body(model, messages, temperature, max_tokens), model=model)
        u = data.get("usageMetadata") or {}
        usage = Usage(u.get("promptTokenCount"), u.get("candidatesTokenCount"), u.get("totalTokenCount")) if u else None
        return Completion(text=_extract(data), model=model, usage=usage)

    async def stream(self, model, messages, *, temperature=0.2, max_tokens=None) -> AsyncIterator[str]:
        body = self._body(model, messages, temperature, max_tokens)
        try:
            async with self._client() as c:
                async with c.stream("POST", f"{self._base}/models/{model}:streamGenerateContent?alt=sse", json=body, headers=self._headers()) as r:
                    if r.status_code >= 400:
                        raise map_error(r.status_code, r.headers, (await r.aread()).decode("utf-8", "replace"), model)
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        try:
                            data = json.loads(line[5:].strip())
                        except ValueError:
                            raise ProviderBadResponse("Google sent a malformed stream.")
                        cands = data.get("candidates") or []
                        if not cands:
                            reason = (data.get("promptFeedback") or {}).get("blockReason")
                            if reason:
                                raise ProviderBadResponse(f"Gemini blocked the request ({reason}).")
                            continue
                        text = "".join(p.get("text", "") for p in (cands[0].get("content") or {}).get("parts") or [] if isinstance(p, dict))
                        if text:
                            yield text
        except httpx.TimeoutException:
            raise ProviderTimeout("Google took too long to respond.")
        except httpx.TransportError:
            raise ProviderUnavailable("Could not reach Google's AI service.")
