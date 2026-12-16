"""
tests/test_extractor.py
───────────────────────
Unit tests for stair.pdf.extractor — focusing on logic that
does NOT require an actual PDF file (pure-Python behaviour).

Tests that require PyMuPDF are skipped automatically when fitz is absent.

Run with:
    pytest tests/test_extractor.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from stair.pdf.extractor import PDFExtractor, ToCEntry


# ── ToCEntry tests ────────────────────────────────────────────────────────────

class TestToCEntry:
    def test_to_dict_round_trip(self):
        entry = ToCEntry(level=1, title="Chapter 1", page_number=10)
        child = ToCEntry(level=2, title="Section 1.1", page_number=12)
        entry.children = [child]

        d = entry.to_dict()
        assert d["title"] == "Chapter 1"
        assert d["page_number"] == 10
        assert len(d["children"]) == 1
        assert d["children"][0]["title"] == "Section 1.1"

    def test_from_dict_round_trip(self):
        original = ToCEntry(level=2, title="Methods", page_number=55)
        original.children = [ToCEntry(level=3, title="Subsection", page_number=57)]

        d = original.to_dict()
        restored = ToCEntry.from_dict(d)

        assert restored.title == "Methods"
        assert restored.page_number == 55
        assert len(restored.children) == 1
        assert restored.children[0].title == "Subsection"

    def test_leaf_has_no_children(self):
        entry = ToCEntry(level=3, title="Conclusion", page_number=99)
        assert entry.children == []


# ── PDFExtractor unit tests (no real PDF) ────────────────────────────────────

class TestPDFExtractorInit:
    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PDFExtractor(tmp_path / "nonexistent.pdf")

    def test_accepts_path_object(self, tmp_path):
        fake_pdf = tmp_path / "fake.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")  # minimal content
        ex = PDFExtractor(fake_pdf)
        assert ex.pdf_path == fake_pdf

    def test_ensure_open_raises_before_open(self, tmp_path):
        fake_pdf = tmp_path / "fake.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")
        ex = PDFExtractor(fake_pdf)
        with pytest.raises(RuntimeError, match="not open"):
            ex._ensure_open()


class TestNativeToCParsing:
    """Tests for _parse_native_toc using synthetic PyMuPDF-style data."""

    def _make_extractor(self, tmp_path) -> PDFExtractor:
        fake_pdf = tmp_path / "fake.pdf"
        fake_pdf.write_bytes(b"%PDF-1.4 fake")
        return PDFExtractor(fake_pdf, toc_max_depth=3)

    def test_flat_toc(self, tmp_path):
        ex = self._make_extractor(tmp_path)
        raw = [
            [1, "Chapter 1", 1],
            [1, "Chapter 2", 20],
            [1, "Chapter 3", 40],
        ]
        result = ex._parse_native_toc(raw)
        assert len(result) == 3
        assert result[0].title == "Chapter 1"
        assert result[2].page_number == 40

    def test_nested_toc(self, tmp_path):
        ex = self._make_extractor(tmp_path)
        raw = [
            [1, "Chapter 1", 1],
            [2, "Section 1.1", 3],
            [2, "Section 1.2", 7],
            [1, "Chapter 2", 15],
        ]
        result = ex._parse_native_toc(raw)
        assert len(result) == 2             # 2 top-level chapters
        assert len(result[0].children) == 2 # Chapter 1 has 2 sections

    def test_exceeds_max_depth_filtered(self, tmp_path):
        ex = self._make_extractor(tmp_path)  # max_depth=3
        raw = [
            [1, "Chapter 1", 1],
            [4, "Deep Entry", 5],  # should be filtered
        ]
        result = ex._parse_native_toc(raw)
        assert result[0].children == []

    def test_empty_titles_skipped(self, tmp_path):
        ex = self._make_extractor(tmp_path)
        raw = [
            [1, "   ", 1],
            [1, "Real Chapter", 5],
        ]
        result = ex._parse_native_toc(raw)
        assert len(result) == 1
        assert result[0].title == "Real Chapter"


class TestCountEntries:
    def test_flat_count(self):
        entries = [ToCEntry(1, "A", 1), ToCEntry(1, "B", 5)]
        assert PDFExtractor._count_entries(entries) == 2

    def test_nested_count(self):
        parent = ToCEntry(1, "Parent", 1)
        parent.children = [
            ToCEntry(2, "Child 1", 2),
            ToCEntry(2, "Child 2", 3),
        ]
        parent.children[0].children = [ToCEntry(3, "Grandchild", 4)]
        assert PDFExtractor._count_entries([parent]) == 4
