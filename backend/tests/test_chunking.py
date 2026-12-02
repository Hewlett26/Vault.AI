import pytest

from app.ingestion.chunking import chunk_sections
from app.ingestion.types import Section


def test_size_overlap_and_location():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_sections([Section(text, {"page": 2})], size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c.text) <= 200 for c in chunks)
    assert all(c.location == {"page": 2} for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # overlap: each chunk shares some tail text with the start of the next
    assert any(chunks[i].text[-15:].strip() in chunks[i + 1].text for i in range(len(chunks) - 1))


def test_all_content_is_covered():
    words = [f"w{i}" for i in range(300)]
    chunks = chunk_sections([Section(" ".join(words))], size=120, overlap=20)
    joined = " ".join(c.text for c in chunks)
    assert all(w in joined.split() for w in words)


def test_unbroken_text_terminates():
    chunks = chunk_sections([Section("x" * 5000)], size=300, overlap=50)
    assert 15 <= len(chunks) <= 30


def test_empty_and_invalid():
    assert chunk_sections([Section("   \n  ")]) == []
    with pytest.raises(ValueError):
        chunk_sections([Section("a")], size=10, overlap=10)
