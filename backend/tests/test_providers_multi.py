"""Every provider adapter, tested against mocked HTTP (no network, no keys). NOT verified against the live APIs."""
import json

import httpx
import pytest

from app.config import Settings
from app.providers.anthropic import AnthropicProvider, to_turns
from app.providers.base import (ChatMessage, ProviderAuthError, ProviderBadResponse, ProviderModelUnavailable,
                                ProviderNotConfigured, ProviderRateLimited, ProviderUnavailable)
from app.providers.google import GoogleProvider, build_contents
from app.providers.openai_compat import OpenAICompatibleProvider
from app.providers.registry import SPECS, build_provider, classify_openai, model_kind

MSGS = [ChatMessage("system", "be brief"), ChatMessage("user", "hi")]


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ───────── registry ─────────
def test_all_major_providers_are_registered():
    assert set(SPECS) == {"openai", "anthropic", "google", "groq", "ollama", "openrouter", "mistral", "xai", "deepseek"}
    assert SPECS["ollama"].local and not SPECS["ollama"].key_required
    assert SPECS["google"].key_env == "GEMINI_API_KEY"


def test_registry_builds_every_provider_and_explains_missing_keys():
    s = Settings.from_env({k: f"key-{i}-abcdef" for i, k in enumerate(
        ["GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "MISTRAL_API_KEY", "XAI_API_KEY", "DEEPSEEK_API_KEY"])})
    for pid in SPECS:
        assert build_provider(pid, s).id == pid
    with pytest.raises(ProviderNotConfigured) as e:
        build_provider("anthropic", Settings.from_env({}))
    assert "ANTHROPIC_API_KEY" in e.value.user_message and "backend/.env" in e.value.user_message
    assert build_provider("ollama", Settings.from_env({})).id == "ollama"             # no key needed
    with pytest.raises(Exception, match="Unknown provider"):
        build_provider("nope", Settings.from_env({}))


def test_model_kinds_per_provider():
    chat = [("openai", "gpt-4o"), ("openai", "gpt-5-mini"), ("openai", "o3-mini"), ("anthropic", "claude-sonnet-4-5"),
            ("google", "gemini-2.0-flash"), ("ollama", "llama3.2:latest"), ("mistral", "mistral-large-latest"),
            ("deepseek", "deepseek-chat"), ("xai", "grok-4"), ("openrouter", "anthropic/claude-3.5-sonnet")]
    for p, m in chat:
        assert model_kind(p, m) == "chat", (p, m)
    not_text = [("openai", "whisper-1"), ("openai", "text-embedding-3-small"), ("openai", "dall-e-3"), ("openai", "gpt-image-1"),
                ("openai", "omni-moderation-latest"), ("openai", "tts-1"), ("openai", "gpt-4o-transcribe"), ("openai", "davinci-002"),
                ("openai", "gpt-3.5-turbo-instruct"), ("openai", "o1-pro"), ("google", "text-embedding-004"),
                ("google", "gemini-2.0-flash-preview-image-generation"), ("ollama", "nomic-embed-text"), ("mistral", "mistral-embed")]
    for p, m in not_text:
        assert model_kind(p, m) != "chat", (p, m)
    assert classify_openai("gpt-4o-mini") == "chat"


# ───────── OpenAI flavour ─────────
async def test_openai_uses_max_completion_tokens_and_skips_temperature_for_reasoning_models():
    seen = []

    def h(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    p = build_provider("openai", Settings.from_env({"OPENAI_API_KEY": "sk-real-key-123"}), client=client(h))
    await p.generate("gpt-4o", MSGS, temperature=0.3, max_tokens=99)
    await p.generate("gpt-5-mini", MSGS, temperature=0.3, max_tokens=99)
    await p.generate("o3-mini", MSGS, temperature=0.3, max_tokens=99)
    assert seen[0]["max_completion_tokens"] == 99 and seen[0]["temperature"] == 0.3 and "max_tokens" not in seen[0]
    assert "temperature" not in seen[1] and "temperature" not in seen[2]


async def test_other_compatible_providers_use_max_tokens():
    seen = []

    def h(req):
        seen.append((str(req.url), json.loads(req.content), req.headers.get("authorization")))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    p = build_provider("mistral", Settings.from_env({"MISTRAL_API_KEY": "mkey-123456"}), client=client(h))
    await p.generate("mistral-large-latest", MSGS, max_tokens=50)
    url, body, auth = seen[0]
    assert url == "https://api.mistral.ai/v1/chat/completions" and body["max_tokens"] == 50 and auth == "Bearer mkey-123456"


async def test_base_url_override_works_for_proxies():
    seen = []

    def h(req):
        seen.append(str(req.url)); return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    p = build_provider("openai", Settings.from_env({"OPENAI_API_KEY": "sk-real-key-123", "OPENAI_BASE_URL": "https://proxy.example/v1"}), client=client(h))
    await p.generate("gpt-4o", MSGS)
    assert seen[0] == "https://proxy.example/v1/chat/completions"


# ───────── Ollama (fully local) ─────────
async def test_ollama_needs_no_key_and_lists_installed_models():
    seen = []

    def h(req):
        seen.append((str(req.url), req.headers.get("authorization")))
        return httpx.Response(200, json={"data": [{"id": "llama3.2:latest"}, {"id": "nomic-embed-text:latest"}]})
    p = build_provider("ollama", Settings.from_env({"OLLAMA_URL": "http://box:11434"}), client=client(h))
    models = await p.list_models()
    assert seen[0] == ("http://box:11434/v1/models", None)                       # no Authorization header at all
    assert {m.id: m.kind for m in models} == {"llama3.2:latest": "chat", "nomic-embed-text:latest": "embedding"}


async def test_ollama_errors_tell_you_what_to_do():
    def down(req):
        raise httpx.ConnectError("refused")
    p = build_provider("ollama", Settings.from_env({}), client=client(down))
    with pytest.raises(ProviderUnavailable) as e:
        await p.list_models()
    assert "ollama serve" in e.value.user_message and "localhost:11434" in e.value.user_message
    p2 = build_provider("ollama", Settings.from_env({}), client=client(lambda r: httpx.Response(404, json={"error": {"message": "x"}})))
    with pytest.raises(ProviderModelUnavailable) as e2:
        await p2.generate("llama3.2", MSGS)
    assert "ollama pull llama3.2" in e2.value.user_message


# ───────── Anthropic ─────────
def test_anthropic_turns_are_alternating_and_system_is_separate():
    system, turns = to_turns([ChatMessage("system", "S"), ChatMessage("user", "a"), ChatMessage("user", "b"),
                              ChatMessage("assistant", "c"), ChatMessage("user", "d")])
    assert system == "S" and turns == [{"role": "user", "content": "a\n\nb"}, {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}]
    assert to_turns([ChatMessage("assistant", "orphan"), ChatMessage("user", "q")])[1] == [{"role": "user", "content": "q"}]


async def test_anthropic_request_shape_and_parsing():
    seen = {}

    def h(req):
        seen["h"], seen["b"], seen["u"] = dict(req.headers), json.loads(req.content), str(req.url)
        return httpx.Response(200, json={"model": "claude-x", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "!"}],
                                         "usage": {"input_tokens": 5, "output_tokens": 2}})
    p = AnthropicProvider("sk-ant-secret", client=client(h))
    c = await p.generate("claude-x", MSGS, temperature=1.7)
    assert c.text == "Hello!" and c.usage.total_tokens == 7
    assert seen["u"].endswith("/v1/messages") and seen["h"]["x-api-key"] == "sk-ant-secret" and seen["h"]["anthropic-version"] == "2023-06-01"
    assert seen["b"]["system"] == "be brief" and seen["b"]["max_tokens"] == 1024 and seen["b"]["temperature"] == 1   # clamped to 0..1
    assert seen["b"]["messages"] == [{"role": "user", "content": "hi"}]


async def test_anthropic_stream_and_errors():
    sse = ("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"
           "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n"
           "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n"
           "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
    p = AnthropicProvider("k", client=client(lambda r: httpx.Response(200, content=sse.encode())))
    assert [t async for t in p.stream("m", MSGS)] == ["Hel", "lo"]
    for status, exc in [(401, ProviderAuthError), (404, ProviderModelUnavailable), (429, ProviderRateLimited), (529, ProviderUnavailable)]:
        with pytest.raises(exc):
            await AnthropicProvider("k", client=client(lambda r, s=status: httpx.Response(s, json={}))).generate("m", MSGS)
    overloaded = 'data: {"type":"error","error":{"type":"overloaded_error"}}\n\n'
    with pytest.raises(ProviderUnavailable):
        _ = [t async for t in AnthropicProvider("k", client=client(lambda r: httpx.Response(200, content=overloaded.encode()))).stream("m", MSGS)]


async def test_anthropic_lists_models():
    p = AnthropicProvider("k", client=client(lambda r: httpx.Response(200, json={"data": [{"id": "claude-a", "max_input_tokens": 200000}, {"id": "claude-b"}]})))
    assert [(m.id, m.kind, m.context_window) for m in await p.list_models()] == [("claude-a", "chat", 200000), ("claude-b", "chat", None)]


# ───────── Google Gemini ─────────
def test_gemini_contents_roles_and_gemma_system_fold():
    system, contents = build_contents([ChatMessage("system", "S"), ChatMessage("user", "q"), ChatMessage("assistant", "a"), ChatMessage("user", "q2")], "gemini-2.0-flash")
    assert system == "S" and [c["role"] for c in contents] == ["user", "model", "user"]
    system, contents = build_contents(MSGS, "gemma-3-27b-it")
    assert system == "" and contents[0]["parts"][0]["text"].startswith("be brief")


async def test_gemini_request_shape_key_in_header_and_parsing():
    seen = {}

    def h(req):
        seen["u"], seen["h"], seen["b"] = str(req.url), dict(req.headers), json.loads(req.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Hi "}, {"text": "there"}]}}],
                                         "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6}})
    p = GoogleProvider("AIza-secret", client=client(h))
    c = await p.generate("gemini-2.0-flash", MSGS, temperature=0.4, max_tokens=77)
    assert c.text == "Hi there" and c.usage.total_tokens == 6
    assert "AIza-secret" not in seen["u"] and seen["h"]["x-goog-api-key"] == "AIza-secret"      # never in the URL
    assert seen["u"].endswith("/models/gemini-2.0-flash:generateContent")
    assert seen["b"]["systemInstruction"]["parts"][0]["text"] == "be brief" and seen["b"]["generationConfig"] == {"temperature": 0.4, "maxOutputTokens": 77}


async def test_gemini_stream_blocks_and_errors():
    sse = ('data: {"candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}\n\n'
           'data: {"candidates":[{"content":{"parts":[{"text":"lo"}]}}]}\n\n')
    assert [t async for t in GoogleProvider("k", client=client(lambda r: httpx.Response(200, content=sse.encode()))).stream("g", MSGS)] == ["Hel", "lo"]
    blocked = httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(ProviderBadResponse, match="SAFETY"):
        await GoogleProvider("k", client=client(lambda r: blocked)).generate("g", MSGS)
    bad_key = httpx.Response(400, json={"error": {"message": "API key not valid. Please pass a valid API key."}})
    with pytest.raises(ProviderAuthError):
        await GoogleProvider("k", client=client(lambda r: bad_key)).generate("g", MSGS)
    for status, exc in [(403, ProviderAuthError), (404, ProviderModelUnavailable), (429, ProviderRateLimited), (503, ProviderUnavailable)]:
        with pytest.raises(exc):
            await GoogleProvider("k", client=client(lambda r, s=status: httpx.Response(s, json={}))).generate("g", MSGS)


async def test_gemini_model_listing_marks_non_text_models():
    page1 = {"models": [{"name": "models/gemini-2.0-flash", "inputTokenLimit": 1048576, "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]}], "nextPageToken": "p2"}
    page2 = {"models": [{"name": "models/gemini-2.0-flash-preview-image-generation", "supportedGenerationMethods": ["generateContent"]}]}
    pages = iter([page1, page2])
    p = GoogleProvider("k", client=client(lambda r: httpx.Response(200, json=next(pages))))
    got = {m.id: (m.kind, m.context_window) for m in await p.list_models()}
    assert got == {"gemini-2.0-flash": ("chat", 1048576), "text-embedding-004": ("embedding", None),
                   "gemini-2.0-flash-preview-image-generation": ("image", None)}
