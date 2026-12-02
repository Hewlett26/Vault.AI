"""Local sentence-transformers embedder. Heavy deps are imported lazily."""
from __future__ import annotations

from typing import Sequence

from .base import EmbeddingError, EmbeddingProvider


class SentenceTransformerEmbedder(EmbeddingProvider):
    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
                 dimension: int = 384, cache_dir: str | None = None):
        self.model_id, self.dimension, self._cache, self._model = model_id, dimension, cache_dir, None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_id, cache_folder=self._cache or None)
            except Exception as e:  # missing dep, no network on first run, bad model id
                raise EmbeddingError(
                    f"Could not load embedding model '{self.model_id}': {type(e).__name__}. "
                    "Install requirements-ml.txt and ensure the model can be downloaded once.") from e
            actual = self._model.get_sentence_embedding_dimension()
            if actual != self.dimension:
                self._model = None
                raise EmbeddingError(
                    f"Model produces {actual}-dim vectors but the database expects {self.dimension}.")
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            return self._load().encode(list(texts), normalize_embeddings=True, batch_size=32).tolist()
        except EmbeddingError:
            raise
        except Exception as e:
            raise EmbeddingError(f"Embedding failed: {type(e).__name__}") from e

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
