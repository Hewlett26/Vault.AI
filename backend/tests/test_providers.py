import json

import httpx
import pytest

from app.providers.base import (ChatMessage, ProviderAuthError, ProviderBadRequest, ProviderBadResponse,
                                ProviderModelUnavailable, ProviderRateLimited, ProviderTimeout,
                                ProviderUnavailable)
from app.providers.groq import GroqProvider

MSGS = [ChatMessage("system", "be brief"), ChatMessage("user", "hi")]
KEY = "gsk_SECRET_DO_NOT_LEAK"


def provider(handler):
    return GroqProvider(KEY, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_generate_success_sends_model_and_returns_usage():
    seen = {}

    def h(req):
        seen["body"], seen["auth"] = json.loads(req.content), req.headers["authorization"]
        return httpx.Response(200, json={"model": "m1", "choices": [{"message": {"content": "hello"}}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})
    c = await provider(h).generate("m1", MSGS, max_tokens=50)
    assert c.text == "hello" and c.usage.total_tokens == 7
    assert seen["body"]["model"] == "m1" and seen["body"]["max_tokens"] == 50
    assert seen["body"]["messages"][0] == {"role": "system", "content": "be brief"}
    assert seen["auth"] == f"Bearer {KEY}"


@pytest.mark.parametrize("status,exc", [(401, ProviderAuthError), (403, ProviderAuthError),
                                        (404, ProviderModelUnavailable), (429, ProviderRateLimited),
                                        (400, ProviderBadRequest), (500, ProviderUnavailable),
                                        (503, ProviderUnavailable)])
async def test_http_errors_map_without_leaking_key(status, exc):
    p = provider(lambda r: httpx.Response(status, headers={"retry-after": "7"},
                                          json={"error": {"message": "bad thing"}}))
    with pytest.raises(exc) as e:
        await p.generate("m", MSGS)
    assert KEY not in e.value.user_message
    if status == 429:
        assert e.value.retry_after == 7


async def test_timeout_network_and_malformed_responses():
    def boom(req):
        raise httpx.ReadTimeout("slow")
    with pytest.raises(ProviderTimeout):
        await provider(boom).generate("m", MSGS)

    def down(req):
        raise httpx.ConnectError("no route")
    with pytest.raises(ProviderUnavailable):
        await provider(down).generate("m", MSGS)

    with pytest.raises(ProviderBadResponse):
        await provider(lambda r: httpx.Response(200, content=b"<html>nope")).generate("m", MSGS)
    with pytest.raises(ProviderBadResponse):
        await provider(lambda r: httpx.Response(200, json={"choices": []})).generate("m", MSGS)


async def test_list_models_reports_only_what_api_says():
    p = provider(lambda r: httpx.Response(200, json={"data": [
        {"id": "a", "context_window": 8192, "owned_by": "x"}, {"id": "b"}, {"nope": 1}]}))
    models = await p.list_models()
    assert [m.id for m in models] == ["a", "b"]
    caps = p.capabilities(models[0])
    assert caps.context_window == 8192
    assert caps.vision is None and caps.tool_calling is None  # unknown, not assumed


async def test_streaming_yields_deltas_and_stops_at_done():
    sse = ('data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
           'data: {"choices":[{"delta":{}}]}\n\n'
           'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
           'data: [DONE]\n\n')
    p = provider(lambda r: httpx.Response(200, content=sse.encode()))
    assert [t async for t in p.stream("m", MSGS)] == ["Hel", "lo"]


async def test_streaming_errors():
    with pytest.raises(ProviderRateLimited):
        _ = [t async for t in provider(lambda r: httpx.Response(429, json={})).stream("m", MSGS)]
    with pytest.raises(ProviderBadResponse):
        _ = [t async for t in provider(lambda r: httpx.Response(200, content=b"data: {broken\n\n")).stream("m", MSGS)]


from app.providers.groq import classify_model_id


@pytest.mark.parametrize("mid,kind", [
    ("whisper-large-v3", "audio"), ("whisper-large-v3-turbo", "audio"), ("distil-whisper-large-v3-en", "audio"),
    ("playai-tts", "audio"), ("canopylabs/orpheus-v1-english", "audio"),
    ("meta-llama/llama-guard-4-12b", "safety"), ("meta-llama/llama-prompt-guard-2-86m", "safety"),
    ("openai/gpt-oss-safeguard-20b", "safety"), ("nomic-embed-text-v1.5", "embedding"),
    ("llama-3.3-70b-versatile", "chat"), ("openai/gpt-oss-120b", "chat"), ("moonshotai/kimi-k2-instruct", "chat"),
    ("qwen/qwen3-32b", "chat"), ("meta-llama/llama-4-scout-17b-16e-instruct", "chat"), ("groq/compound", "chat"),
])
def test_model_kinds_are_inferred_from_ids(mid, kind):
    assert classify_model_id(mid) == kind


async def test_list_models_marks_kinds_and_inactive():
    p = provider(lambda r: httpx.Response(200, json={"data": [
        {"id": "llama-3.3-70b-versatile", "active": True}, {"id": "whisper-large-v3"},
        {"id": "meta-llama/llama-guard-4-12b"}, {"id": "retired-chat-model", "active": False}]}))
    kinds = {m.id: m.kind for m in await p.list_models()}
    assert kinds == {"llama-3.3-70b-versatile": "chat", "whisper-large-v3": "audio",
                     "meta-llama/llama-guard-4-12b": "safety", "retired-chat-model": "inactive"}


async def test_404_names_the_model_and_explains():
    p = provider(lambda r: httpx.Response(404, json={"error": {"message": "model_not_found"}}))
    with pytest.raises(ProviderModelUnavailable) as e:
        await p.generate("whisper-large-v3", MSGS)
    assert "whisper-large-v3" in e.value.user_message and "Choose another model" in e.value.user_message
    with pytest.raises(ProviderModelUnavailable) as e2:
        _ = [t async for t in provider(lambda r: httpx.Response(404, json={})).stream("old-model", MSGS)]
    assert "old-model" in e2.value.user_message
