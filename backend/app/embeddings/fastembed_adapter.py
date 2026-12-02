"""Lightweight local embedder (ONNX runtime, no PyTorch). Models download once, then run offline."""
from __future__ import annotations

from typing import Sequence

from .base import EmbeddingError, EmbeddingProvider


class FastEmbedEmbedder(EmbeddingProvider):
    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
                 dimension: int = 384, cache_dir: str | None = None):
        self.model_id, self.dimension, self._cache, self._model = model_id, dimension, cache_dir, None

    def _load(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding
                self._model = TextEmbedding(model_name=self.model_id, cache_dir=self._cache or None)
            except Exception as e:
                raise EmbeddingError(
                    f"Could not load embedding model '{self.model_id}' ({type(e).__name__}). "
                    "It must be downloaded once, so check your internet connection and that the model id is valid.") from e
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        import numpy as np
        try:
            arr = np.asarray(list(self._load().embed(list(texts))), dtype="float32")
        except EmbeddingError:
            raise
        except Exception as e:
            raise EmbeddingError(f"Embedding failed ({type(e).__name__}).") from e
        if arr.ndim != 2 or arr.shape[1] != self.dimension:
            raise EmbeddingError(f"Model produced {arr.shape[-1]}-dim vectors but {self.dimension} is configured.")
        arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
        return arr.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
