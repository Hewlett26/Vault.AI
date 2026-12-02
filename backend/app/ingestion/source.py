from __future__ import annotations

import io
from pathlib import Path


class Source:
    """A file on disk (streamed) or in-memory bytes (tests/small inputs)."""
    def __init__(self, path: str | Path | None = None, data: bytes | None = None):
        self.path, self.data = (Path(path) if path else None), data

    @classmethod
    def from_path(cls, p): return cls(path=p)

    @classmethod
    def from_bytes(cls, b: bytes): return cls(data=b)

    @property
    def size(self) -> int:
        return self.path.stat().st_size if self.path else len(self.data or b"")

    def open(self):
        return open(self.path, "rb") if self.path else io.BytesIO(self.data or b"")

    def head(self, n: int = 65536) -> bytes:
        with self.open() as f:
            return f.read(n)
