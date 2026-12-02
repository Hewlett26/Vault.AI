"""Upload → Validate → Identify → Parse → Chunk → Embed → Store, all streaming so file size is not a limit."""
from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor, wait

from ..config import Settings
from ..db import Repository
from ..embeddings.base import EmbeddingError, EmbeddingProvider
from ..storage import FileStore
from .chunking import chunk_stream
from .detect import detect_source
from .parsers import iter_sections
from .source import Source
from .types import IngestionError, ParseError

log = logging.getLogger("vault.ingest")
BATCH = 32


def process_document(doc_id: str, repo: Repository, files: FileStore, embedder: EmbeddingProvider, settings: Settings) -> None:
    doc = repo.get_document(doc_id)
    if not doc:
        return
    repo.update_document(doc_id, status="processing", error=None, extraction_status="pending", embedding_status="pending", chunk_count=0)
    repo.delete_chunks(doc_id)
    try:
        path = files.path(doc_id)
        if path is None:
            raise IngestionError("The stored original is missing. Delete this entry and upload the file again.")
        src = Source.from_path(path)
        _, kind = detect_source(doc["filename"], src, settings.max_upload_bytes)
        repo.update_document(doc_id, detected_type=kind)
        model_id, total, batch = embedder.model_id, 0, []

        def flush() -> bool:
            """Embed + store one batch. Returns False if the document was deleted meanwhile."""
            nonlocal total, batch
            if not batch:
                return True
            vecs = embedder.embed_documents([c.text for c in batch])
            if len(vecs) != len(batch):
                raise EmbeddingError("The embedding model returned the wrong number of vectors.")
            repo.append_chunks(doc_id, doc["kb_id"], model_id, [(c.index, c.text, c.location, v) for c, v in zip(batch, vecs)])
            total += len(batch)
            batch = []
            if not repo.get_document(doc_id):
                return False
            repo.update_document(doc_id, chunk_count=total)       # live progress for the UI
            return True

        for chunk in chunk_stream(iter_sections(kind, src), settings.chunk_size, settings.chunk_overlap):
            batch.append(chunk)
            if len(batch) >= BATCH and not flush():
                return
        if not flush():
            return
        if total == 0:
            raise ParseError("No text could be extracted from the file.")
        repo.update_document(doc_id, status="ready", extraction_status="ok", embedding_status="ok", chunk_count=total, error=None)
    except Exception as e:
        if not repo.get_document(doc_id):          # deleted while processing: stop quietly
            return
        repo.delete_chunks(doc_id)                 # never leave half a document searchable
        if isinstance(e, IngestionError):
            parsed = e.stage in ("validate", "identify", "parse")
            repo.update_document(doc_id, status="failed", error=f"[{e.stage}] {e.user_message}",
                                 extraction_status="failed" if parsed else "pending", chunk_count=0)
        elif isinstance(e, EmbeddingError):
            repo.update_document(doc_id, status="failed", embedding_status="failed", error=f"[embed] {e}", chunk_count=0)
        else:
            log.error("Unexpected ingestion failure for %s: %s", doc_id, type(e).__name__)
            repo.update_document(doc_id, status="failed", error="[internal] Unexpected error while processing this file.", chunk_count=0)


class ProcessingQueue:
    """One worker thread: embedding is CPU-heavy, so documents are processed one at a time."""

    def __init__(self, repo, files, embedder, settings):
        self._args = (repo, files, embedder, settings)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        self._futures: set[Future] = set()

    def submit(self, doc_id: str) -> None:
        f = self._pool.submit(process_document, doc_id, *self._args)
        self._futures.add(f)
        f.add_done_callback(self._futures.discard)

    def recover(self) -> int:
        """After a crash/restart, anything left queued/processing is re-queued."""
        docs = self._args[0].unfinished_documents()
        for d in docs:
            self.submit(d["id"])
        return len(docs)

    def wait_all(self, timeout: float | None = None) -> None:
        wait(list(self._futures), timeout=timeout)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
