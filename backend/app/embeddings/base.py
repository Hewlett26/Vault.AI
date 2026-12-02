from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class EmbeddingError(Exception):
    """Raised when an embedding model cannot load or run."""


class EmbeddingProvider(ABC):
    model_id: str
    dimension: int

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...
