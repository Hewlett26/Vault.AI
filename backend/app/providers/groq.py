"""Groq adapter: the OpenAI-compatible core plus Groq's model-kind rules."""
from __future__ import annotations

import re

from .openai_compat import OpenAICompatibleProvider, map_error  # noqa: F401  (map_error re-exported)

BASE_URL = "https://api.groq.com/openai/v1"
_KINDS = [("audio", re.compile(r"whisper|tts|playai|orpheus|speech|transcri", re.I)),
          ("safety", re.compile(r"guard|safeguard|moderat", re.I)),
          ("embedding", re.compile(r"embed|rerank", re.I))]


def classify_model_id(model_id: str) -> str:
    """Groq's /models list mixes text models with speech, safety and embedding models and has no type field,
    so the kind is inferred from the id. Anything unrecognised is treated as a text chat model."""
    for kind, rx in _KINDS:
        if rx.search(model_id):
            return kind
    return "chat"


class GroqProvider(OpenAICompatibleProvider):
    def __init__(self, api_key: str, *, client=None, timeout: float = 30.0, base_url: str = BASE_URL):
        super().__init__("groq", base_url, api_key, label="Groq", client=client, timeout=timeout, classify=classify_model_id)
