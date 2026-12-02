"""Original-file storage, kept separate from extracted text. Paths come from ids, never filenames."""
from __future__ import annotations

import os
import re
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

_ID = re.compile(r"^[0-9a-f]{32}$")


class FileStore(ABC):
    @abstractmethod
    def save(self, doc_id: str, data: bytes) -> None: ...
    @abstractmethod
    def read(self, doc_id: str) -> bytes | None: ...
    @abstractmethod
    def delete(self, doc_id: str) -> None: ...


class LocalFileStore(FileStore):
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, doc_id: str) -> Path:
        if not _ID.match(doc_id):
            raise ValueError("invalid document id")
        return self.root / doc_id

    def save(self, doc_id, data):
        self._path(doc_id).write_bytes(data)

    def read(self, doc_id):
        p = self._path(doc_id)
        return p.read_bytes() if p.is_file() else None

    def delete(self, doc_id):
        self._path(doc_id).unlink(missing_ok=True)

    def path(self, doc_id):
        p = self._path(doc_id)
        return p if p.is_file() else None

    def new_temp(self) -> Path:
        return self.root / f".upload-{uuid.uuid4().hex}"

    def adopt(self, tmp, doc_id) -> None:
        os.replace(tmp, self._path(doc_id))

    def discard(self, tmp) -> None:
        Path(tmp).unlink(missing_ok=True)
