from __future__ import annotations

import re
from typing import Iterable, Iterator

from .types import Chunk, Section

_BREAKS = ("\n\n", "\n", ". ", " ")


def _split(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            floor = start + size // 2
            for sep in _BREAKS:
                cut = text.rfind(sep, floor, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        nxt = end - overlap
        start = nxt if nxt > start else end  # always make progress
    return out


def _gen(sections: Iterable[Section], size: int, overlap: int) -> Iterator[Chunk]:
    index = 0
    for s in sections:
        for piece in _split(s.text, size, overlap):
            yield Chunk(index, piece, dict(s.location))
            index += 1


def chunk_stream(sections: Iterable[Section], size: int = 1000, overlap: int = 150) -> Iterator[Chunk]:
    """Lazy: chunks are produced as sections arrive, so memory stays flat for huge files."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("chunk size must be > 0 and 0 <= overlap < size")
    return _gen(sections, size, overlap)


def chunk_sections(sections: Iterable[Section], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    return list(chunk_stream(sections, size, overlap))
