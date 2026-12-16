"""
rag/chunking.py
───────────────
Module:  Text chunking for the traditional RAG pipeline.

Responsibilities
────────────────
1. Accept a list of PageContent objects (from PDFExtractor).
2. Split raw text into overlapping fixed-size chunks.
3. Preserve page-number metadata for citation purposes.
4. Return a list of Chunk dataclass objects ready for embedding.

Chunking strategy
─────────────────
Word-boundary splitting with a configurable `chunk_size` (in words)
and `chunk_overlap`. This avoids mid-sentence breaks better than
character-level splitting while remaining dependency-free.

Usage
─────
    from rag.chunking import TextChunker, Chunk
    from stair.pdf.extractor import PDFExtractor, PageContent

    with PDFExtractor("book.pdf") as ex:
        pages: list[PageContent] = ex.extract_pages()

    chunker = TextChunker(chunk_size=512, chunk_overlap=64)
    chunks: list[Chunk] = chunker.chunk_pages(pages)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Generator

from loguru import logger


# ---------------------------------------------------------------------------
# Data Class
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """A single text chunk with provenance metadata."""

    chunk_id: str           # unique identifier, e.g. "p3-c0"
    text: str               # chunk content
    start_page: int         # first page this chunk spans (1-indexed)
    end_page: int           # last page this chunk spans (1-indexed)
    word_count: int = field(init=False)
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.word_count = len(self.text.split())
        self.char_count = len(self.text)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "word_count": self.word_count,
            "char_count": self.char_count,
        }


# ---------------------------------------------------------------------------
# TextChunker
# ---------------------------------------------------------------------------


class TextChunker:
    """
    Splits page-level text into overlapping word-boundary chunks.

    Parameters
    ----------
    chunk_size : int
        Target number of words per chunk. Default: 512.
    chunk_overlap : int
        Number of words shared between adjacent chunks. Default: 64.
    min_chunk_words : int
        Discard chunks shorter than this threshold. Default: 20.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_words: int = 20,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})."
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_words = min_chunk_words
        logger.debug(
            f"TextChunker ready — size={chunk_size}, overlap={chunk_overlap}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_pages(self, pages: list) -> list[Chunk]:
        """
        Chunk a list of PageContent objects.

        Parameters
        ----------
        pages : list[PageContent]
            Ordered list returned by PDFExtractor.extract_pages().

        Returns
        -------
        list[Chunk]
            All chunks in document order.
        """
        all_chunks: list[Chunk] = []
        global_chunk_idx = 0

        for page in pages:
            if not page.text.strip():
                continue

            page_chunks = list(
                self._split_text(
                    text=page.text,
                    page_number=page.page_number,
                    chunk_index_start=global_chunk_idx,
                )
            )
            all_chunks.extend(page_chunks)
            global_chunk_idx += len(page_chunks)

        logger.info(
            f"Chunking complete — {len(all_chunks)} chunks from "
            f"{len(pages)} pages."
        )
        return all_chunks

    def chunk_text(self, text: str, page_number: int = 0) -> list[Chunk]:
        """
        Chunk a single string directly (useful for testing or section-level input).
        """
        return list(self._split_text(text, page_number))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split_text(
        self,
        text: str,
        page_number: int,
        chunk_index_start: int = 0,
    ) -> Generator[Chunk, None, None]:
        """Yield Chunk objects by sliding a window over the word list."""
        # Normalise whitespace
        text = re.sub(r"\s+", " ", text).strip()
        words = text.split()

        if not words:
            return

        step = self.chunk_size - self.chunk_overlap
        idx = 0
        chunk_idx = chunk_index_start

        while idx < len(words):
            window = words[idx : idx + self.chunk_size]
            if len(window) < self.min_chunk_words:
                break  # discard tiny trailing fragment

            chunk_text = " ".join(window)
            yield Chunk(
                chunk_id=f"p{page_number}-c{chunk_idx}",
                text=chunk_text,
                start_page=page_number,
                end_page=page_number,
                # end_page may span to next page; kept same for now
                # (multi-page span is resolved in a later milestone)
            )
            chunk_idx += 1
            idx += step
