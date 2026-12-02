"""Provider catalogue. To add a provider: add a ProviderSpec (and an adapter if it is not OpenAI-compatible)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import KEY_ENVS, Settings
from .anthropic import AnthropicProvider
from .base import LLMProvider, ProviderBadRequest, ProviderNotConfigured
from .google import GoogleProvider, classify_google_id
from .groq import GroqProvider, classify_model_id
from .openai_compat import OpenAICompatibleProvider, classify_generic


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    adapter: str          # groq | openai | anthropic | google | ollama | compat
    base_url: str
    key_required: bool = True
    local: bool = False
    hint: str = ""
    signup: str = ""

    @property
    def key_env(self) -> str:
        return KEY_ENVS[self.id][0] if self.id in KEY_ENVS else ""


SPECS: dict[str, ProviderSpec] = {s.id: s for s in [
    ProviderSpec("openai", "OpenAI", "openai", "https://api.openai.com/v1", hint="GPT models.", signup="platform.openai.com/api-keys"),
    ProviderSpec("anthropic", "Anthropic", "anthropic", "https://api.anthropic.com/v1", hint="Claude models.", signup="console.anthropic.com/settings/keys"),
    ProviderSpec("google", "Google Gemini", "google", "https://generativelanguage.googleapis.com/v1beta", hint="Gemini models. Free tier available.", signup="aistudio.google.com/apikey"),
    ProviderSpec("groq", "Groq", "groq", "https://api.groq.com/openai/v1", hint="Fast hosted open models. Free tier available.", signup="console.groq.com/keys"),
    ProviderSpec("ollama", "Ollama (local)", "ollama", "http://localhost:11434", key_required=False, local=True,
                 hint="Runs models on your own computer. No account, no key, nothing leaves your machine.", signup="ollama.com/download"),
    ProviderSpec("openrouter", "OpenRouter", "compat", "https://openrouter.ai/api/v1", hint="One key for hundreds of models.", signup="openrouter.ai/keys"),
    ProviderSpec("mistral", "Mistral", "compat", "https://api.mistral.ai/v1", hint="Mistral models.", signup="console.mistral.ai/api-keys"),
    ProviderSpec("xai", "xAI (Grok)", "compat", "https://api.x.ai/v1", hint="Grok models.", signup="console.x.ai"),
    ProviderSpec("deepseek", "DeepSeek", "compat", "https://api.deepseek.com/v1", hint="DeepSeek models.", signup="platform.deepseek.com/api_keys"),
]}

_OPENAI_REASONING = re.compile(r"^(o\d|gpt-5)", re.I)
_OPENAI_RESPONSES_ONLY = re.compile(r"instruct|-pro(-|$)|codex|deep-research", re.I)


def classify_openai(model_id: str) -> str:
    kind = classify_generic(model_id)
    if kind != "chat":
        return kind
    if not re.match(r"^(gpt-|chatgpt-|o\d)", model_id, re.I) or _OPENAI_RESPONSES_ONLY.search(model_id):
        return "other"     # legacy completion models, or models that only work through OpenAI's Responses API
    return "chat"


def model_kind(provider: str, model_id: str) -> str:
    """'chat' for text models; otherwise what it is (audio, safety, embedding, image, other)."""
    if provider == "groq":
        return classify_model_id(model_id)
    if provider == "openai":
        return classify_openai(model_id)
    if provider == "google":
        return classify_google_id(model_id)
    if provider == "anthropic":
        return "chat"
    return classify_generic(model_id)


def build_provider(name: str, settings: Settings, *, client=None) -> LLMProvider:
    sp = SPECS.get(name)
    if sp is None:
        raise ProviderBadRequest(f"Unknown provider '{name}'. Supported: {', '.join(SPECS)}.")
    if sp.key_required and not settings.key_usable(name):
        raise ProviderNotConfigured(f"{sp.label} isn't set up. Add your key in Settings (or set {sp.key_env}=... in backend/.env and restart Vault.AI; use a real key, not the placeholder), then try again.")
    key, base = settings.key_for(name), settings.base_url_for(name, sp.base_url)
    if sp.adapter == "groq":
        return GroqProvider(key, client=client, base_url=base)
    if sp.adapter == "anthropic":
        return AnthropicProvider(key, client=client, base_url=base)
    if sp.adapter == "google":
        return GoogleProvider(key, client=client, base_url=base)
    if sp.adapter == "openai":
        return OpenAICompatibleProvider("openai", base, key, label="OpenAI", client=client, classify=classify_openai,
                                        token_param="max_completion_tokens", skip_temperature=_OPENAI_REASONING)
    if sp.adapter == "ollama":
        return OpenAICompatibleProvider(
            "ollama", base.rstrip("/") + "/v1", "", label="Ollama", client=client, timeout=300.0,
            unreachable=f"Can't reach Ollama at {base}. Install it from ollama.com and start it (`ollama serve`), then try again.",
            not_found=lambda m: f'Ollama doesn\'t have the model "{m}" yet. Install it with: ollama pull {m}')
    return OpenAICompatibleProvider(name, base, key, label=sp.label, client=client)
