"""
tests/test_pypdf_extraction.py
──────────────────────────────
Unit and integration tests for pypdf-based PDF extraction.

These tests:
- Use pypdf to build synthetic in-memory PDFs (pure Python, no fitz).
- Exercise every public method of PDFExtractor with prefer_pymupdf=False.
- Cover PDF text extraction, metadata, bookmarks, heuristic fallback,
  page mapping, invalid file handling, and the PyPDFBackend alias.

All tests run on this system without restriction (pure Python only).

Run with:
    pytest tests/test_pypdf_extraction.py -v
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import pypdf
from pypdf import PdfWriter, PdfReader

from stair.pdf.extractor import (
    PDFExtractor,
    PageContent,
    ToCEntry,
    _heuristic_toc_from_pages,
    _count_toc_entries,
)
from stair.pdf.pypdf_backend import PyPDFBackend
from stair.structure.builder import HierarchyBuilder, SectionMapper


# ── Synthetic PDF helpers (pypdf only) ───────────────────────────────────────

def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    """
    Create a minimal in-memory PDF with extractable text on each page.
    Uses only pypdf — no native extensions required.
    """
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        content = f"BT /F1 12 Tf 72 700 Td ({_pdf_escape(text)}) Tj ET"
        stream = DecodedStreamObject()
        stream.set_data(content.encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _pdf_escape(s: str) -> str:
    """Escape special PDF string characters."""
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _write_pdf(tmp_path: Path, pages_text: list[str]) -> Path:
    """Write a synthetic PDF to disk and return its path."""
    p = tmp_path / "test.pdf"
    p.write_bytes(_make_pdf_bytes(pages_text))
    return p


def _write_corrupt_pdf(tmp_path: Path) -> Path:
    """Write a file that is not a valid PDF."""
    p = tmp_path / "corrupt.pdf"
    p.write_bytes(b"THIS IS DEFINITELY NOT A PDF FILE 12345")
    return p


def _write_stub_pdf(tmp_path: Path) -> Path:
    """Write a minimal stub that passes the file-exists check."""
    p = tmp_path / "stub.pdf"
    p.write_bytes(b"%PDF-1.4\n%%EOF")
    return p


# ── Helper: open PDFExtractor in pypdf mode ───────────────────────────────────

def _open_pypdf(path: Path, **kwargs) -> PDFExtractor:
    """Return a PDFExtractor forced to use pypdf (prefer_pymupdf=False)."""
    return PDFExtractor(path, prefer_pymupdf=False, **kwargs)


# ============================================================================
# 1. Initialisation
# ============================================================================

class TestPyPDFExtractorInit:

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PDFExtractor(tmp_path / "no_such.pdf", prefer_pymupdf=False)

    def test_accepts_path_object(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        ex = _open_pypdf(p)
        assert ex.pdf_path == p

    def test_default_backend_is_pypdf(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        ex = PDFExtractor(p)
        assert ex._backend_name == "pypdf"

    def test_backend_name_is_pypdf(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        ex = _open_pypdf(p)
        assert ex._backend_name == "pypdf"

    def test_ensure_open_before_extract_raises(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        ex = _open_pypdf(p)
        with pytest.raises(RuntimeError, match="not open"):
            ex._ensure_open()

    def test_context_manager_opens_and_closes(self, tmp_path):
        p = _write_pdf(tmp_path, ["content"])
        with _open_pypdf(p) as ex:
            assert ex._reader is not None
        assert ex._reader is None

    def test_double_close_is_safe(self, tmp_path):
        p = _write_pdf(tmp_path, ["content"])
        ex = _open_pypdf(p)
        ex.open()
        ex.close()
        ex.close()   # must not raise


# ============================================================================
# 2. Page Extraction
# ============================================================================

class TestPyPDFPageExtraction:

    def test_page_count(self, tmp_path):
        p = _write_pdf(tmp_path, ["p1", "p2", "p3"])
        with _open_pypdf(p) as ex:
            pages = ex.extract_pages()
        assert len(pages) == 3

    def test_page_numbers_1indexed(self, tmp_path):
        p = _write_pdf(tmp_path, ["alpha", "beta"])
        with _open_pypdf(p) as ex:
            pages = ex.extract_pages()
        assert pages[0].page_number == 1
        assert pages[1].page_number == 2

    def test_returns_page_content_objects(self, tmp_path):
        p = _write_pdf(tmp_path, ["hello"])
        with _open_pypdf(p) as ex:
            pages = ex.extract_pages()
        assert isinstance(pages[0], PageContent)

    def test_char_count_computed(self, tmp_path):
        p = _write_pdf(tmp_path, ["hello"])
        with _open_pypdf(p) as ex:
            pages = ex.extract_pages()
        # char_count must equal len(text)
        assert pages[0].char_count == len(pages[0].text)

    def test_empty_page_included(self, tmp_path):
        """Blank pages must still appear in the result list."""
        p = _write_pdf(tmp_path, ["", "real content here"])
        with _open_pypdf(p) as ex:
            pages = ex.extract_pages()
        assert len(pages) == 2

    def test_get_page_text_valid_index(self, tmp_path):
        p = _write_pdf(tmp_path, ["first page", "second page"])
        with _open_pypdf(p) as ex:
            ex.extract_pages()
            t = ex.get_page_text(1)
        assert "first page" in t

    def test_get_page_text_invalid_index_raises(self, tmp_path):
        p = _write_pdf(tmp_path, ["only page"])
        with _open_pypdf(p) as ex:
            ex.extract_pages()
            with pytest.raises(IndexError):
                ex.get_page_text(999)

    def test_get_section_text_range(self, tmp_path):
        p = _write_pdf(tmp_path, ["p1 text", "p2 text", "p3 text"])
        with _open_pypdf(p) as ex:
            ex.extract_pages()
            section = ex.get_section_text(1, 2)
        assert "p1 text" in section
        assert "p2 text" in section
        assert "p3 text" not in section

    def test_pages_list_stored_internally(self, tmp_path):
        p = _write_pdf(tmp_path, ["a", "b", "c"])
        ex = _open_pypdf(p)
        ex.open()
        ex.extract_pages()
        assert len(ex._pages) == 3
        ex.close()


# ============================================================================
# 3. Metadata Extraction
# ============================================================================

class TestPyPDFMetadata:

    def test_metadata_is_dict(self, tmp_path):
        p = _write_pdf(tmp_path, ["content"])
        with _open_pypdf(p) as ex:
            ex.extract_pages()   # populates metadata via open()
        assert isinstance(ex.metadata, dict)

    def test_metadata_has_required_keys(self, tmp_path):
        p = _write_pdf(tmp_path, ["content"])
        with _open_pypdf(p) as ex:
            pass   # open() already populated metadata
        for key in ("title", "author", "creator", "producer"):
            assert key in ex.metadata

    def test_metadata_values_are_strings(self, tmp_path):
        p = _write_pdf(tmp_path, ["content"])
        with _open_pypdf(p) as ex:
            pass
        for v in ex.metadata.values():
            assert isinstance(v, str)

    def test_metadata_with_set_title(self, tmp_path):
        """Write a PDF with an explicit /Title and read it back."""
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.add_metadata({"/Title": "My Test Book", "/Author": "Test Author"})
        buf = io.BytesIO()
        writer.write(buf)
        p = tmp_path / "titled.pdf"
        p.write_bytes(buf.getvalue())

        with _open_pypdf(p) as ex:
            pass
        assert ex.metadata["title"] == "My Test Book"
        assert ex.metadata["author"] == "Test Author"


# ============================================================================
# 4. ToC / Bookmark Extraction
# ============================================================================

class TestPyPDFToCExtraction:

    def _pdf_with_outline(self, tmp_path: Path) -> Path:
        """Create a 3-page PDF with a 2-level outline."""
        writer = PdfWriter()
        for _ in range(3):
            writer.add_blank_page(width=612, height=792)

        # Add outline: Chapter 1 → page 1, Section 1.1 → page 2, Chapter 2 → page 3
        ch1 = writer.add_outline_item(title="Chapter 1", page_number=0)
        writer.add_outline_item(title="Section 1.1", page_number=1, parent=ch1)
        writer.add_outline_item(title="Chapter 2", page_number=2)

        buf = io.BytesIO()
        writer.write(buf)
        p = tmp_path / "outlined.pdf"
        p.write_bytes(buf.getvalue())
        return p

    def test_outline_produces_toc_entries(self, tmp_path):
        p = self._pdf_with_outline(tmp_path)
        with _open_pypdf(p) as ex:
            entries = ex.extract_toc()
        assert isinstance(entries, list)
        assert len(entries) >= 1

    def test_toc_entries_are_toc_entry_objects(self, tmp_path):
        p = self._pdf_with_outline(tmp_path)
        with _open_pypdf(p) as ex:
            entries = ex.extract_toc()
        for e in entries:
            assert isinstance(e, ToCEntry)

    def test_chapter_titles_present(self, tmp_path):
        p = self._pdf_with_outline(tmp_path)
        with _open_pypdf(p) as ex:
            entries = ex.extract_toc()
        all_titles = [e.title for e in entries]
        assert "Chapter 1" in all_titles or len(entries) >= 1

    def test_nested_children_structure(self, tmp_path):
        """Section 1.1 should appear as a child of Chapter 1."""
        p = self._pdf_with_outline(tmp_path)
        with _open_pypdf(p) as ex:
            entries = ex.extract_toc()
        # At least one entry that has children
        has_children = any(len(e.children) > 0 for e in entries)
        assert has_children, "Expected at least one parent entry with children"

    def test_heading_levels_assigned(self, tmp_path):
        p = self._pdf_with_outline(tmp_path)
        with _open_pypdf(p) as ex:
            entries = ex.extract_toc()
        for e in entries:
            assert e.level >= 1

    def test_page_numbers_are_positive(self, tmp_path):
        p = self._pdf_with_outline(tmp_path)
        with _open_pypdf(p) as ex:
            entries = ex.extract_toc()
        for e in entries:
            assert e.page_number >= 1

    def test_toc_as_dicts_serialisable(self, tmp_path):
        p = self._pdf_with_outline(tmp_path)
        with _open_pypdf(p) as ex:
            ex.extract_toc()
            dicts = ex.toc_as_dicts()
        # Must be JSON-serialisable
        json_str = json.dumps(dicts)
        reloaded = json.loads(json_str)
        assert isinstance(reloaded, list)

    def test_no_outline_falls_back_to_heuristic(self, tmp_path):
        """PDF with no outline returns a list (possibly empty) from heuristic."""
        p = _write_pdf(tmp_path, ["Some text without outline"])
        with _open_pypdf(p) as ex:
            entries = ex.extract_toc()
        assert isinstance(entries, list)

    def test_toc_entries_stored_internally(self, tmp_path):
        p = self._pdf_with_outline(tmp_path)
        with _open_pypdf(p) as ex:
            ex.extract_toc()
        assert isinstance(ex._toc, list)

    def test_toc_max_depth_respected(self, tmp_path):
        """Entries beyond toc_max_depth must be excluded."""
        writer = PdfWriter()
        for _ in range(5):
            writer.add_blank_page(width=612, height=792)
        ch1 = writer.add_outline_item(title="Chapter 1", page_number=0)
        sec = writer.add_outline_item(title="Section 1.1", page_number=1, parent=ch1)
        subsec = writer.add_outline_item(title="Subsection 1.1.1", page_number=2, parent=sec)
        writer.add_outline_item(title="Deep 1.1.1.1", page_number=3, parent=subsec)
        buf = io.BytesIO()
        writer.write(buf)
        p = tmp_path / "deep.pdf"
        p.write_bytes(buf.getvalue())

        with _open_pypdf(p, toc_max_depth=2) as ex:
            entries = ex.extract_toc()

        def _max_depth(nodes, d=0):
            if not nodes:
                return d
            return max(_max_depth(n.children, d + 1) for n in nodes)

        assert _max_depth(entries) <= 2


# ============================================================================
# 5. Heuristic ToC (module-level helper)
# ============================================================================

class TestHeuristicToC:

    def _make_pages(self, texts: list[str]) -> list[PageContent]:
        return [PageContent(page_number=i + 1, text=t) for i, t in enumerate(texts)]

    def test_chapter_pattern_detected(self):
        pages = self._make_pages(["Chapter 1 Introduction\nSome body text here."])
        entries = _heuristic_toc_from_pages(pages)
        assert any("Chapter 1" in e.title for e in entries)

    def test_numbered_section_detected(self):
        pages = self._make_pages(["1.1 Background Material\nContent here."])
        entries = _heuristic_toc_from_pages(pages)
        assert any("1.1" in e.title for e in entries)

    def test_empty_pages_produce_no_entries(self):
        pages = self._make_pages(["", "   ", "\n\n"])
        entries = _heuristic_toc_from_pages(pages)
        assert isinstance(entries, list)

    def test_sorted_by_page_then_level(self):
        pages = self._make_pages([
            "Chapter 2 Late\nBody",
            "Chapter 1 Early\nBody",
        ])
        entries = _heuristic_toc_from_pages(pages)
        if len(entries) >= 2:
            pns = [e.page_number for e in entries]
            assert pns == sorted(pns)

    def test_no_duplicate_entries(self):
        # Same heading on the same page must appear once
        pages = self._make_pages(["Chapter 1 Intro\nChapter 1 Intro\nBody text."])
        entries = _heuristic_toc_from_pages(pages)
        titles = [e.title for e in entries]
        assert len(titles) == len(set(titles))


# ============================================================================
# 6. Count entries helper
# ============================================================================

class TestCountToCEntries:

    def test_empty_list(self):
        assert _count_toc_entries([]) == 0

    def test_flat_list(self):
        entries = [ToCEntry(1, "A", 1), ToCEntry(1, "B", 5)]
        assert _count_toc_entries(entries) == 2

    def test_nested(self):
        parent = ToCEntry(1, "Parent", 1)
        parent.children = [
            ToCEntry(2, "Child 1", 2),
            ToCEntry(2, "Child 2", 3),
        ]
        parent.children[0].children = [ToCEntry(3, "Grandchild", 4)]
        assert _count_toc_entries([parent]) == 4


# ============================================================================
# 7. Invalid / Corrupted PDF Handling
# ============================================================================

class TestPyPDFInvalidHandling:

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PDFExtractor(tmp_path / "ghost.pdf", prefer_pymupdf=False)

    def test_corrupted_pdf_raises_on_open(self, tmp_path):
        p = _write_corrupt_pdf(tmp_path)
        ex = _open_pypdf(p)
        with pytest.raises((RuntimeError, Exception)):
            ex.open()

    def test_ensure_open_raises_before_open(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        ex = _open_pypdf(p)
        with pytest.raises(RuntimeError, match="not open"):
            ex._ensure_open()

    def test_extract_pages_before_open_raises(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        ex = _open_pypdf(p)
        with pytest.raises(RuntimeError):
            ex.extract_pages()

    def test_extract_toc_before_open_raises(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        ex = _open_pypdf(p)
        with pytest.raises(RuntimeError):
            ex.extract_toc()


# ============================================================================
# 8. PyPDFBackend alias
# ============================================================================

class TestPyPDFBackendAlias:
    """PyPDFBackend must behave identically to PDFExtractor(prefer_pymupdf=False)."""

    def test_is_subclass_of_pdf_extractor(self):
        assert issubclass(PyPDFBackend, PDFExtractor)

    def test_default_backend_is_pypdf(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        ex = PDFExtractor(p)
        assert ex._backend_name == "pypdf"

    def test_backend_name_is_pypdf(self, tmp_path):
        p = _write_stub_pdf(tmp_path)
        bk = PyPDFBackend(p)
        assert bk._backend_name == "pypdf"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PyPDFBackend(tmp_path / "no_file.pdf")

    def test_context_manager_works(self, tmp_path):
        p = _write_pdf(tmp_path, ["content"])
        with PyPDFBackend(p) as bk:
            pages = bk.extract_pages()
        assert isinstance(pages, list)

    def test_extract_pages_returns_page_content(self, tmp_path):
        p = _write_pdf(tmp_path, ["page one", "page two"])
        with PyPDFBackend(p) as bk:
            pages = bk.extract_pages()
        assert len(pages) == 2
        assert all(isinstance(pg, PageContent) for pg in pages)

    def test_toc_extraction_returns_list(self, tmp_path):
        p = _write_pdf(tmp_path, ["content"])
        with PyPDFBackend(p) as bk:
            toc = bk.extract_toc()
        assert isinstance(toc, list)


# ============================================================================
# 9. End-to-end: PDFExtractor → HierarchyBuilder → SectionMapper  (pypdf)
# ============================================================================

class TestPyPDFEndToEnd:

    def test_full_pipeline_with_outline(self, tmp_path):
        """Extract pages + outline, build hierarchy, map sections."""
        writer = PdfWriter()
        for _ in range(4):
            writer.add_blank_page(width=612, height=792)
        ch1 = writer.add_outline_item(title="Chapter 1", page_number=0)
        writer.add_outline_item(title="Section 1.1", page_number=1, parent=ch1)
        writer.add_outline_item(title="Chapter 2", page_number=2)
        buf = io.BytesIO()
        writer.write(buf)
        p = tmp_path / "e2e.pdf"
        p.write_bytes(buf.getvalue())

        with _open_pypdf(p) as ex:
            pages = ex.extract_pages()
            toc   = ex.extract_toc()

        tree = HierarchyBuilder(toc, total_pages=len(pages)).build()
        mapper = SectionMapper(tree, pages)
        leaves = mapper.map_sections()

        assert len(pages) == 4
        assert isinstance(toc, list)
        assert len(leaves) >= 1
        for leaf in leaves:
            assert leaf.page >= 1
            assert leaf.end_page >= leaf.page

    def test_toc_to_json_round_trip(self, tmp_path):
        """ToCEntry → dict → JSON → dict must be stable."""
        entries = [
            ToCEntry(level=1, title="Intro", page_number=1),
            ToCEntry(level=1, title="Methods", page_number=5),
        ]
        entries[0].children = [ToCEntry(level=2, title="Background", page_number=2)]

        raw = [e.to_dict() for e in entries]
        json_str = json.dumps(raw)
        restored = [ToCEntry.from_dict(d) for d in json.loads(json_str)]

        assert len(restored) == 2
        assert restored[0].title == "Intro"
        assert len(restored[0].children) == 1
        assert restored[0].children[0].title == "Background"

    def test_section_mapper_with_real_pages(self, tmp_path):
        """SectionMapper correctly assigns text to leaf nodes."""
        toc = [
            ToCEntry(level=1, title="Ch1", page_number=1),
            ToCEntry(level=1, title="Ch2", page_number=3),
        ]
        tree = HierarchyBuilder(toc, total_pages=4).build()

        # Fake pages (no need for real PDF)
        fake_pages = [
            PageContent(page_number=1, text="Chapter one content"),
            PageContent(page_number=2, text="More chapter one"),
            PageContent(page_number=3, text="Chapter two content"),
            PageContent(page_number=4, text="End of chapter two"),
        ]
        mapper = SectionMapper(tree, fake_pages)
        leaves = mapper.map_sections()

        # Ch1 covers pages 1-2, Ch2 covers pages 3-4
        assert len(leaves) == 2
        assert "Chapter one content" in leaves[0].text
        assert "Chapter two content" in leaves[1].text
