"""Validate an upload and determine its REAL type (never trust the extension alone)."""
from __future__ import annotations

import codecs
import os
import re
import zipfile

from .source import Source
from .types import UnsupportedFormat, ValidationError

CODE_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp", ".go",
            ".rs", ".rb", ".php", ".cs", ".sh", ".sql", ".yaml", ".yml", ".toml", ".css"}
EXT_TYPE = {".txt": "text", ".md": "markdown", ".markdown": "markdown", ".pdf": "pdf",
            ".docx": "docx", ".pptx": "pptx", ".xlsx": "xlsx", ".csv": "csv", ".json": "json", ".html": "html", ".htm": "html",
            **{e: "code" for e in CODE_EXT}}
ZIP_MARKERS = {"docx": "word/document.xml", "pptx": "ppt/presentation.xml", "xlsx": "xl/workbook.xml"}
SUPPORTED_TYPES = sorted(set(EXT_TYPE.values()))


def safe_relpath(name: str) -> str:
    """Keep a folder-relative path ('notes/week1/a.md') but drop '..', '.', empty and control characters."""
    parts = [re.sub(r"[\x00-\x1f\x7f]", "", c).strip().lstrip(".") for c in (name or "").replace("\\", "/").split("/")]
    parts = [c for c in parts if c]
    if not parts:
        raise ValidationError("The file needs a name.")
    return "/".join(parts)[-250:]


def safe_filename(name: str) -> str:
    """Strip any directory components and control characters (path-traversal defence)."""
    base = os.path.basename((name or "").replace("\\", "/"))
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip().lstrip(".")
    if not base:
        raise ValidationError("The file needs a name.")
    return base[:200]


def check_text_head(head: bytes) -> None:
    utf16 = head[:2] in (b"\xff\xfe", b"\xfe\xff")
    if not utf16 and b"\x00" in head[:4096]:
        raise ValidationError("This file looks binary, not text.")
    try:
        codecs.getincrementaldecoder("utf-16" if utf16 else "utf-8-sig")().decode(head, final=False)  # tolerates a cut multibyte tail
    except UnicodeDecodeError:
        raise ValidationError("The file is not valid UTF-8 text.")


def decode_text(data: bytes) -> str:
    check_text_head(data[:65536])
    return data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")


def detect_source(filename: str, src: Source, max_bytes: int = 0) -> tuple[str, str]:
    """Return (safe_filename, detected_type). max_bytes <= 0 means no size limit."""
    name, size = safe_filename(filename), src.size
    if size == 0:
        raise ValidationError("The file is empty.")
    if max_bytes > 0 and size > max_bytes:
        raise ValidationError(f"The file is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    ext = os.path.splitext(name)[1].lower()
    kind = EXT_TYPE.get(ext)
    if kind is None:
        raise UnsupportedFormat(f"'{ext or name}' files are not supported yet. Supported: {', '.join(SUPPORTED_TYPES)}.")
    if kind == "pdf":
        if not src.head(5).startswith(b"%PDF-"):
            raise ValidationError("The file is named .pdf but is not a PDF.")
    elif kind in ZIP_MARKERS:
        bad = ValidationError(f"The file is named .{kind} but is not a real {kind.upper()} file.")
        try:
            with src.open() as f, zipfile.ZipFile(f) as z:
                if ZIP_MARKERS[kind] not in z.namelist():
                    raise bad
        except zipfile.BadZipFile:
            raise bad
    else:
        check_text_head(src.head())
    return name, kind


def detect_type(filename: str, data: bytes, max_bytes: int = 0) -> tuple[str, str]:
    return detect_source(filename, Source.from_bytes(data), max_bytes)
