"""Streaming format processors: each yields Sections lazily, so a huge file is read and embedded in parts.
Add a format by writing `iter_x(src) -> Iterator[Section]` and registering it in PARSERS."""
from __future__ import annotations

import csv
import io
import json
from typing import Iterator

from .source import Source
from .types import ParseError, Section

BLOCK_CHARS = 200_000          # text is processed in blocks of about this size
BIG_STRUCTURED = 50 * 1024 * 1024


def open_text(src: Source):
    enc = "utf-16" if src.head(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return io.TextIOWrapper(src.open(), encoding=enc, errors="replace", newline="")


def iter_text(src: Source) -> Iterator[Section]:
    with open_text(src) as f:
        buf, size, start, n = [], 0, 1, 0
        for line in f:
            n += 1; buf.append(line); size += len(line)
            if size >= BLOCK_CHARS:
                text = "".join(buf)
                if text.strip():
                    yield Section(text, {"lines": f"{start}-{n}"})
                buf, size, start = [], 0, n + 1
        text = "".join(buf)
        if text.strip():
            yield Section(text, {"lines": f"{start}-{n}"})


def iter_markdown(src: Source) -> Iterator[Section]:
    heading, buf, size = None, [], 0

    def make():
        text = "".join(buf).strip()
        return Section(text, {"section": heading} if heading else {}) if text else None

    with open_text(src) as f:
        for line in f:
            if line.startswith("#") and line.lstrip("#").startswith(" "):
                s = make()
                if s:
                    yield s
                heading, buf, size = line.lstrip("#").strip(), [line], len(line)
            else:
                buf.append(line); size += len(line)
                if size >= BLOCK_CHARS:
                    s = make()
                    if s:
                        yield s
                    buf, size = [], 0
    s = make()
    if s:
        yield s


def iter_csv(src: Source, rows_per: int = 25) -> Iterator[Section]:
    csv.field_size_limit(10_000_000)
    with open_text(src) as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ParseError("The CSV file has no rows.")
        batch, first, yielded = [], 2, False
        for i, row in enumerate(reader, start=2):
            if not batch:
                first = i
            batch.append(" | ".join(f"{h}: {v}" for h, v in zip(header, row)))
            if len(batch) >= rows_per:
                yield Section("\n".join(batch), {"rows": f"{first}-{i}"}); batch, yielded = [], True
        if batch:
            yield Section("\n".join(batch), {"rows": f"{first}-{first + len(batch) - 1}"}); yielded = True
        if not yielded:
            yield Section(" | ".join(header), {"rows": "header"})


def iter_json(src: Source) -> Iterator[Section]:
    if src.size > BIG_STRUCTURED:      # too big to load as one document: index the raw text instead
        yield from iter_text(src)
        return
    with open_text(src) as f:
        text = f.read()
    try:
        obj = json.loads(text)
    except ValueError as e:
        raise ParseError(f"Invalid JSON: {e}")
    yield Section(json.dumps(obj, indent=2, ensure_ascii=False))


def iter_html(src: Source) -> Iterator[Section]:
    from bs4 import BeautifulSoup
    if src.size > BIG_STRUCTURED:
        raise ParseError("This HTML file is too large to read (over 50 MB). Save it as plain text and upload that instead.")
    with open_text(src) as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()
    title = soup.title.get_text(strip=True) if soup.title else None
    if soup.title:
        soup.title.decompose()
    text = "\n".join(l.strip() for l in soup.get_text("\n").splitlines() if l.strip())
    if not text:
        raise ParseError("The HTML file contains no readable text.")
    yield Section(text, {"section": title} if title else {})


def iter_pdf(src: Source) -> Iterator[Section]:
    from pypdf import PdfReader
    try:
        with src.open() as f:
            reader = PdfReader(f)
            if reader.is_encrypted:
                raise ParseError("The PDF is password-protected.")
            any_text = False
            for n, page in enumerate(reader.pages, start=1):   # one page at a time
                text = (page.extract_text() or "").strip()
                if text:
                    any_text = True
                    yield Section(text, {"page": n})
            if not any_text:
                raise ParseError("No extractable text found. This may be a scanned PDF; OCR is not supported yet.")
    except ParseError:
        raise
    except Exception as e:
        raise ParseError(f"The PDF could not be read ({type(e).__name__}).")


def iter_docx(src: Source) -> Iterator[Section]:
    import docx
    try:
        with src.open() as f:
            d = docx.Document(f)
    except Exception as e:
        raise ParseError(f"The Word document could not be read ({type(e).__name__}).")
    heading, buf = None, []

    def make():
        text = "\n".join(buf).strip()
        return Section(text, {"section": heading} if heading else {}) if text else None

    for p in d.paragraphs:
        if p.style is not None and p.style.name.lower().startswith("heading") and p.text.strip():
            s = make()
            if s:
                yield s
            heading, buf = p.text.strip(), [p.text.strip()]
        elif p.text.strip():
            buf.append(p.text.strip())
    for t in d.tables:
        for row in t.rows:
            buf.append(" | ".join(c.text.strip() for c in row.cells))
    s = make()
    if s:
        yield s


def iter_pptx(src: Source) -> Iterator[Section]:
    from pptx import Presentation
    try:
        with src.open() as f:
            prs = Presentation(f)
    except Exception as e:
        raise ParseError(f"The presentation could not be read ({type(e).__name__}).")
    for n, slide in enumerate(prs.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                texts += [" | ".join(c.text for c in row.cells) for row in shape.table.rows]
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                texts.append("Speaker notes: " + notes)
        text = "\n".join(t.strip() for t in texts if t and t.strip())
        if text:
            yield Section(text, {"slide": n})


def iter_xlsx(src: Source, rows_per: int = 25, max_rows: int = 200_000) -> Iterator[Section]:
    from openpyxl import load_workbook
    try:
        with src.open() as f:
            wb = load_workbook(f, read_only=True, data_only=True)
            total = 0
            for ws in wb.worksheets:
                header, batch, first, last = None, [], 0, 0
                for i, row in enumerate(ws.iter_rows(values_only=True), start=1):
                    cells = ["" if c is None else str(c) for c in row]
                    if not any(c.strip() for c in cells):
                        continue
                    if header is None:
                        header = [c or f"col{j + 1}" for j, c in enumerate(cells)]
                        continue
                    total += 1
                    if total > max_rows:
                        break
                    if not batch:
                        first = i
                    last = i
                    batch.append(" | ".join(f"{h}: {v}" for h, v in zip(header, cells) if v.strip()))
                    if len(batch) >= rows_per:
                        yield Section("\n".join(batch), {"sheet": ws.title, "rows": f"{first}-{last}"}); batch = []
                if batch:
                    yield Section("\n".join(batch), {"sheet": ws.title, "rows": f"{first}-{last}"})
                if total > max_rows:
                    break
            wb.close()
    except ParseError:
        raise
    except Exception as e:
        raise ParseError(f"The spreadsheet could not be read ({type(e).__name__}).")


PARSERS = {"text": iter_text, "code": iter_text, "markdown": iter_markdown, "csv": iter_csv, "json": iter_json,
           "html": iter_html, "pdf": iter_pdf, "docx": iter_docx, "pptx": iter_pptx, "xlsx": iter_xlsx}


def iter_sections(kind: str, src: Source) -> Iterator[Section]:
    n = 0
    for s in PARSERS[kind](src):
        if s.text.strip():
            n += 1
            yield s
    if n == 0:
        raise ParseError("No text could be extracted from the file.")


def parse(kind: str, data: bytes) -> list[Section]:
    return list(iter_sections(kind, Source.from_bytes(data)))
