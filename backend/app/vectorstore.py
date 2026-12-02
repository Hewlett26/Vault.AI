"""Vector search interface + a local implementation (cosine similarity over SQLite-stored vectors)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .db import Repository


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    document_id: str
    kb_id: str
    filename: str
    content: str
    location: dict
    similarity: float


class VectorStore(ABC):
    @abstractmethod
    def search(self, query: list[float], kb_ids: list[str], model_id: str, *,
               top_k: int, min_similarity: float) -> list[Hit]: ...


class SqliteVectorStore(VectorStore):
    """Exact search. Fine for the thousands-to-tens-of-thousands of chunks a local demo holds."""

    def __init__(self, repo: Repository):
        self.repo = repo

    def search(self, query, kb_ids, model_id, *, top_k, min_similarity):
        rows, mat = self.repo.load_chunks(kb_ids, model_id)
        if not rows:
            return []
        q = np.asarray(query, dtype="float32")
        if mat.shape[1] != q.shape[0]:
            return []
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        norms = np.maximum(np.linalg.norm(mat, axis=1), 1e-12)
        sims = (mat @ q) / norms
        order = np.argsort(-sims)[: max(top_k, 0)]
        return [Hit(rows[i]["chunk_id"], rows[i]["document_id"], rows[i]["kb_id"], rows[i]["filename"],
                    rows[i]["content"], rows[i]["location"], float(sims[i]))
                for i in order if sims[i] >= min_similarity]
