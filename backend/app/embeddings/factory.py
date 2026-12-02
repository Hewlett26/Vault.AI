from __future__ import annotations

from ..config import Settings
from .base import EmbeddingProvider


def build_embedder(s: Settings) -> EmbeddingProvider:
    cache = s.model_cache_dir or None
    if s.embedder == "sentence-transformers":
        from .minilm import SentenceTransformerEmbedder
        return SentenceTransformerEmbedder(s.embedding_model, s.embedding_dim, cache)
    from .fastembed_adapter import FastEmbedEmbedder
    return FastEmbedEmbedder(s.embedding_model, s.embedding_dim, cache)
