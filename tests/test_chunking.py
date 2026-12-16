"""
tests/test_chunking.py
──────────────────────
Unit tests for rag.chunking.TextChunker.

Run with:
    pytest tests/test_chunking.py -v
"""

import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from rag.chunking import Chunk, TextChunker


# ── Helpers ──────────────────────────────────────────────────────────────────

class _FakePage:
    """Minimal stand-in for PageContent."""
    def __init__(self, page_number: int, text: str):
        self.page_number = page_number
        self.text = text


def make_pages(texts: list[str]) -> list[_FakePage]:
    return [_FakePage(i + 1, t) for i, t in enumerate(texts)]


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestTextChunkerInit:
    def test_valid_params(self):
        c = TextChunker(chunk_size=100, chunk_overlap=20)
        assert c.chunk_size == 100
        assert c.chunk_overlap == 20

    def test_overlap_must_be_less_than_size(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            TextChunker(chunk_size=50, chunk_overlap=50)

    def test_overlap_zero_is_valid(self):
        c = TextChunker(chunk_size=50, chunk_overlap=0)
        assert c.chunk_overlap == 0


class TestChunkText:
    def test_single_short_text_no_split(self):
        chunker = TextChunker(chunk_size=200, chunk_overlap=20, min_chunk_words=5)
        chunks = chunker.chunk_text("Hello world this is a test sentence.", page_number=1)
        assert len(chunks) == 1
        assert chunks[0].start_page == 1

    def test_long_text_splits_into_multiple_chunks(self):
        # 300 words
        text = " ".join(["word"] * 300)
        chunker = TextChunker(chunk_size=100, chunk_overlap=10, min_chunk_words=10)
        chunks = chunker.chunk_text(text, page_number=2)
        assert len(chunks) >= 3

    def test_chunk_ids_are_unique(self):
        text = " ".join(["token"] * 500)
        chunker = TextChunker(chunk_size=100, chunk_overlap=10, min_chunk_words=10)
        chunks = chunker.chunk_text(text, page_number=1)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_chunk_word_count_does_not_exceed_size(self):
        text = " ".join(["hello"] * 1000)
        chunker = TextChunker(chunk_size=50, chunk_overlap=5, min_chunk_words=5)
        chunks = chunker.chunk_text(text, page_number=1)
        for chunk in chunks:
            assert chunk.word_count <= 50

    def test_empty_text_returns_empty_list(self):
        chunker = TextChunker()
        chunks = chunker.chunk_text("", page_number=1)
        assert chunks == []

    def test_whitespace_only_text_returns_empty_list(self):
        chunker = TextChunker()
        chunks = chunker.chunk_text("   \n\t   ", page_number=1)
        assert chunks == []


class TestChunkPages:
    def test_multiple_pages(self):
        pages = make_pages([
            " ".join(["alpha"] * 300),
            " ".join(["beta"] * 300),
        ])
        chunker = TextChunker(chunk_size=100, chunk_overlap=10, min_chunk_words=10)
        chunks = chunker.chunk_pages(pages)
        assert len(chunks) >= 4   # at least 3 per page

    def test_empty_page_skipped(self):
        pages = make_pages(["", " ".join(["word"] * 150)])
        chunker = TextChunker(chunk_size=100, chunk_overlap=10, min_chunk_words=10)
        chunks = chunker.chunk_pages(pages)
        assert all(c.start_page == 2 for c in chunks)

    def test_chunk_to_dict(self):
        pages = make_pages([" ".join(["x"] * 60)])
        chunker = TextChunker(chunk_size=50, chunk_overlap=5, min_chunk_words=5)
        chunks = chunker.chunk_pages(pages)
        d = chunks[0].to_dict()
        assert "chunk_id" in d
        assert "text" in d
        assert "start_page" in d
        assert "word_count" in d


class TestChunkDataclass:
    def test_char_and_word_count_computed(self):
        chunk = Chunk(
            chunk_id="p1-c0",
            text="hello world foo bar",
            start_page=1,
            end_page=1,
        )
        assert chunk.word_count == 4
        assert chunk.char_count == 19
