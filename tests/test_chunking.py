import pytest

from app.chunking import chunk_words
from app.retrieval import rrf, tokenize


def test_chunks_cover_all_words_with_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_words(text, "doc.md", size=40, overlap=10)
    assert [len(c.text.split()) for c in chunks] == [40, 40, 40]
    assert chunks[1].text.split()[0] == "w30"
    assert chunks[-1].text.split()[-1] == "w99"


def test_short_and_empty_text():
    assert chunk_words("", "a.md") == []
    assert len(chunk_words("one two three", "a.md", size=10, overlap=2)) == 1


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_words("a b c", "a.md", size=10, overlap=10)


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert fused[0] == 1
    assert set(fused) == {1, 2, 3, 4}


def test_tokenize():
    assert tokenize("Hello, FastAPI World!") == ["hello", "fastapi", "world"]
