import pytest

from app.ingestion.detect import detect_type, safe_filename
from app.ingestion.parsers import parse
from app.ingestion.types import ParseError, UnsupportedFormat, ValidationError
from tests.helpers import make_docx, make_pdf

MB = 1024 * 1024


def kind(name, data, limit=MB):
    return detect_type(name, data, limit)[1]


def test_detects_real_types():
    assert kind("a.txt", b"hello") == "text"
    assert kind("a.md", b"# hi") == "markdown"
    assert kind("a.py", b"print(1)") == "code"
    assert kind("a.pdf", make_pdf(["hi"])) == "pdf"
    assert kind("a.docx", make_docx([("Normal", "hi")])) == "docx"


def test_extension_spoofing_rejected():
    with pytest.raises(ValidationError):
        kind("evil.pdf", b"MZ\x90\x00 not a pdf")
    with pytest.raises(ValidationError):
        kind("evil.docx", b"just text")
    with pytest.raises(ValidationError):
        kind("evil.txt", b"\x00\x01\x02binary")


def test_unsupported_empty_and_oversize():
    with pytest.raises(UnsupportedFormat):
        kind("a.exe", b"abc")
    with pytest.raises(ValidationError):
        kind("a.txt", b"")
    with pytest.raises(ValidationError):
        kind("a.txt", b"x" * 2000, limit=1000)


def test_path_traversal_filenames_neutralised():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("..\\..\\win\\notes.txt") == "notes.txt"
    assert safe_filename("a\x00b.txt") == "ab.txt"
    with pytest.raises(ValidationError):
        safe_filename("../")


def test_pdf_pages_are_tracked():
    secs = parse("pdf", make_pdf(["alpha content", "beta content"]))
    assert [s.location["page"] for s in secs] == [1, 2]
    assert "alpha" in secs[0].text and "beta" in secs[1].text


def test_docx_headings_tracked():
    secs = parse("docx", make_docx([("Heading 1", "Refunds"), ("Normal", "Refunds take 5 days."),
                                    ("Heading 1", "Shipping"), ("Normal", "Ships in 2 days.")]))
    assert [s.location["section"] for s in secs] == ["Refunds", "Shipping"]
    assert "5 days" in secs[0].text


def test_markdown_sections_csv_json_html():
    md = parse("markdown", b"# One\nfirst\n\n## Two\nsecond")
    assert [s.location["section"] for s in md] == ["One", "Two"]
    csv_secs = parse("csv", b"name,city\nAda,London\nLinus,Helsinki")
    assert "name: Ada | city: London" in csv_secs[0].text and csv_secs[0].location == {"rows": "2-3"}
    assert "\"a\": 1" in parse("json", b'{"a":1}')[0].text
    html = parse("html", b"<html><title>T</title><script>x()</script><body><p>Hello</p></body></html>")
    assert html[0].text == "Hello" and html[0].location == {"section": "T"}


def test_failures_are_explicit():
    with pytest.raises(ParseError, match="Invalid JSON"):
        parse("json", b"{not json")
    with pytest.raises(ParseError, match="scanned"):
        parse("pdf", make_pdf([""]))
    with pytest.raises(ParseError):
        parse("csv", b"")


def _pptx_bytes():
    import io
    from pptx import Presentation
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = "Photosynthesis"
    s.placeholders[1].text = "Plants convert light into chemical energy."
    s.notes_slide.notes_text_frame.text = "Mention chlorophyll."
    buf = io.BytesIO(); prs.save(buf); return buf.getvalue()


def _xlsx_bytes():
    import io
    from openpyxl import Workbook
    wb = Workbook(); ws = wb.active; ws.title = "Prices"
    ws.append(["item", "price"]); ws.append(["apple", 3]); ws.append(["pear", 4])
    buf = io.BytesIO(); wb.save(buf); return buf.getvalue()


def test_pptx_and_xlsx_are_parsed_with_locations():
    secs = parse("pptx", _pptx_bytes())
    assert secs[0].location == {"slide": 1} and "chemical energy" in secs[0].text and "chlorophyll" in secs[0].text
    sheet = parse("xlsx", _xlsx_bytes())
    assert sheet[0].location == {"sheet": "Prices", "rows": "2-3"} and "item: apple | price: 3" in sheet[0].text
    assert kind("a.pptx", _pptx_bytes()) == "pptx" and kind("a.xlsx", _xlsx_bytes()) == "xlsx"
    with pytest.raises(ValidationError):
        kind("fake.pptx", b"just text")
    with pytest.raises(ValidationError):
        kind("fake.xlsx", make_docx([("Normal", "a docx pretending")]))      # real zip, wrong kind
