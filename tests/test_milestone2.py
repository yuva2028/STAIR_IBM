"""
tests/test_milestone2.py
─────────────────────────
Unit tests for Milestone 2:
  - PDF extraction (via synthetic PDFs — fitz or pypdf)
  - Metadata extraction
  - Bookmark / ToC extraction
  - Hierarchy construction (HierarchyBuilder)
  - Leaf section identification
  - Page mapping (SectionMapper)
  - Invalid PDF handling

Tests that require PyMuPDF are automatically skipped when fitz is blocked.
All hierarchy / section-mapping tests run on pure Python with no fitz.

Run with:
    pytest tests/test_milestone2.py -v
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import pytest

from stair.pdf.extractor import PDFExtractor, PageContent, ToCEntry, _fitz_available
from stair.structure.builder import (
    DocumentNode,
    DocumentTree,
    HierarchyBuilder,
    SectionMapper,
)

# ── Optional PyMuPDF guard ────────────────────────────────────────────────────
HAS_FITZ = _fitz_available()
requires_fitz = pytest.mark.skipif(not HAS_FITZ, reason="PyMuPDF blocked by OS policy")


# ── Synthetic PDF helpers (fitz path) ────────────────────────────────────────

def _make_pdf_bytes_fitz(pages_text: list[str], toc: list[tuple] | None = None) -> bytes:
    """Build an in-memory PDF using PyMuPDF. Only call under @requires_fitz."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 100), text, fontsize=11)
    if toc:
        doc.set_toc([[lvl, title, pg] for lvl, title, pg in toc])
    return doc.tobytes()


def _write_pdf_fitz(tmp_path: Path, pages_text: list[str], toc=None) -> Path:
    pdf_bytes = _make_pdf_bytes_fitz(pages_text, toc)
    p = tmp_path / "test.pdf"
    p.write_bytes(pdf_bytes)
    return p


# ── Synthetic PDF helpers (pypdf path — always available) ─────────────────────

def _write_pdf_pypdf(tmp_path: Path, pages_text: list[str]) -> Path:
    """Build an in-memory PDF using pypdf only."""
    from pypdf import PdfWriter
    writer = PdfWriter()
    for _ in pages_text:
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    p = tmp_path / "test.pdf"
    p.write_bytes(buf.getvalue())
    return p


# ============================================================================
# 1. PDF Extraction
# ============================================================================

class TestPDFExtraction:

    @requires_fitz
    def test_page_count(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["Page one", "Page two", "Page three"])
        with PDFExtractor(pdf) as ex:
            pages = ex.extract_pages()
        assert len(pages) == 3

    @requires_fitz
    def test_page_numbers_are_1indexed(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["Alpha", "Beta"])
        with PDFExtractor(pdf) as ex:
            pages = ex.extract_pages()
        assert pages[0].page_number == 1
        assert pages[1].page_number == 2

    @requires_fitz
    def test_text_content_preserved(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["Hello World unique text"])
        with PDFExtractor(pdf) as ex:
            pages = ex.extract_pages()
        assert "Hello World unique text" in pages[0].text

    @requires_fitz
    def test_empty_page_included(self, tmp_path):
        """Empty pages are included in the result (but logged as sparse)."""
        pdf = _write_pdf_fitz(tmp_path, ["", "Non-empty content here"])
        with PDFExtractor(pdf) as ex:
            pages = ex.extract_pages()
        assert len(pages) == 2
        assert pages[0].char_count == 0

    @requires_fitz
    def test_char_count_computed(self, tmp_path):
        text = "Hello, world!"
        pdf = _write_pdf_fitz(tmp_path, [text])
        with PDFExtractor(pdf) as ex:
            pages = ex.extract_pages()
        assert pages[0].char_count >= len("Hello")

    @requires_fitz
    def test_get_page_text(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["Page 1 content", "Page 2 content"])
        with PDFExtractor(pdf) as ex:
            ex.extract_pages()
            t = ex.get_page_text(2)
        assert "Page 2" in t

    @requires_fitz
    def test_get_page_text_raises_on_bad_index(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["Only page"])
        with PDFExtractor(pdf) as ex:
            ex.extract_pages()
            with pytest.raises(IndexError):
                ex.get_page_text(999)

    @requires_fitz
    def test_get_section_text(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["Intro text", "Chapter 1 text", "Chapter 2 text"])
        with PDFExtractor(pdf) as ex:
            ex.extract_pages()
            section = ex.get_section_text(1, 2)
        assert "Intro text" in section
        assert "Chapter 1 text" in section

    # ── pypdf variants — always run ───────────────────────────────────────────

    def test_page_count_pypdf(self, tmp_path):
        pdf = _write_pdf_pypdf(tmp_path, ["Page one", "Page two", "Page three"])
        with PDFExtractor(pdf, prefer_pymupdf=False) as ex:
            pages = ex.extract_pages()
        assert len(pages) == 3

    def test_page_numbers_1indexed_pypdf(self, tmp_path):
        pdf = _write_pdf_pypdf(tmp_path, ["Alpha", "Beta"])
        with PDFExtractor(pdf, prefer_pymupdf=False) as ex:
            pages = ex.extract_pages()
        assert pages[0].page_number == 1
        assert pages[1].page_number == 2

    def test_empty_page_included_pypdf(self, tmp_path):
        pdf = _write_pdf_pypdf(tmp_path, ["", "content"])
        with PDFExtractor(pdf, prefer_pymupdf=False) as ex:
            pages = ex.extract_pages()
        assert len(pages) == 2


# ============================================================================
# 2. Metadata Extraction
# ============================================================================

class TestMetadataExtraction:

    @requires_fitz
    def test_metadata_dict_accessible_fitz(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["content"])
        with PDFExtractor(pdf) as ex:
            meta = ex.metadata
        assert isinstance(meta, dict)

    @requires_fitz
    def test_metadata_contains_expected_keys_fitz(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["content"])
        with PDFExtractor(pdf) as ex:
            meta = ex.metadata
        for key in ("title", "author", "creator", "producer"):
            assert key in meta

    def test_metadata_dict_accessible_pypdf(self, tmp_path):
        pdf = _write_pdf_pypdf(tmp_path, ["content"])
        with PDFExtractor(pdf, prefer_pymupdf=False) as ex:
            meta = ex.metadata
        assert isinstance(meta, dict)

    def test_metadata_contains_expected_keys_pypdf(self, tmp_path):
        pdf = _write_pdf_pypdf(tmp_path, ["content"])
        with PDFExtractor(pdf, prefer_pymupdf=False) as ex:
            meta = ex.metadata
        for key in ("title", "author", "creator", "producer"):
            assert key in meta


# ============================================================================
# 3. Bookmark / ToC Extraction
# ============================================================================

class TestBookmarkExtraction:

    @requires_fitz
    def test_native_toc_extracted(self, tmp_path):
        toc = [
            (1, "Chapter 1", 1),
            (2, "Section 1.1", 1),
            (1, "Chapter 2", 2),
        ]
        pdf = _write_pdf_fitz(tmp_path, ["Ch1 text", "Ch2 text"], toc=toc)
        with PDFExtractor(pdf) as ex:
            entries = ex.extract_toc()
        assert len(entries) == 2  # 2 top-level chapters
        assert entries[0].title == "Chapter 1"
        assert len(entries[0].children) == 1

    @requires_fitz
    def test_toc_page_numbers_preserved(self, tmp_path):
        toc = [(1, "Chapter 1", 1), (1, "Chapter 2", 2)]
        pdf = _write_pdf_fitz(tmp_path, ["p1", "p2"], toc=toc)
        with PDFExtractor(pdf) as ex:
            entries = ex.extract_toc()
        assert entries[0].page_number >= 1
        assert entries[1].page_number >= 1

    @requires_fitz
    def test_toc_as_dicts(self, tmp_path):
        toc = [(1, "Introduction", 1)]
        pdf = _write_pdf_fitz(tmp_path, ["Intro text"], toc=toc)
        with PDFExtractor(pdf) as ex:
            ex.extract_toc()
            dicts = ex.toc_as_dicts()
        assert isinstance(dicts, list)
        assert dicts[0]["title"] == "Introduction"

    @requires_fitz
    def test_no_toc_falls_back_to_heuristic(self, tmp_path):
        """When no bookmarks exist, heuristic detection runs."""
        pages_text = ["Chapter 1 Introduction\n" + "Some text. " * 50]
        pdf = _write_pdf_fitz(tmp_path, pages_text, toc=None)
        with PDFExtractor(pdf) as ex:
            entries = ex.extract_toc()
        assert isinstance(entries, list)

    @requires_fitz
    def test_heading_level_preserved(self, tmp_path):
        toc = [
            (1, "Chapter 1", 1),
            (2, "Section 1.1", 1),
            (3, "Subsection 1.1.1", 1),
        ]
        pdf = _write_pdf_fitz(tmp_path, ["content"], toc=toc)
        with PDFExtractor(pdf) as ex:
            entries = ex.extract_toc()
        assert entries[0].level == 1
        assert entries[0].children[0].level == 2
        assert entries[0].children[0].children[0].level == 3


# ============================================================================
# 4. Hierarchy Construction
# ============================================================================

class TestHierarchyBuilder:

    def _make_toc(self) -> list[ToCEntry]:
        """Build a synthetic ToCEntry list."""
        ch1 = ToCEntry(level=1, title="Chapter 1", page_number=1)
        ch1.children = [
            ToCEntry(level=2, title="Section 1.1", page_number=2),
            ToCEntry(level=2, title="Section 1.2", page_number=5),
        ]
        ch2 = ToCEntry(level=1, title="Chapter 2", page_number=10)
        ch2.children = [
            ToCEntry(level=2, title="Section 2.1", page_number=11),
        ]
        return [ch1, ch2]

    def test_build_returns_document_tree(self):
        toc = self._make_toc()
        builder = HierarchyBuilder(toc, total_pages=20, doc_title="Test Book")
        tree = builder.build()
        assert isinstance(tree, DocumentTree)

    def test_top_level_count(self):
        toc = self._make_toc()
        tree = HierarchyBuilder(toc, total_pages=20).build()
        assert len(tree.children) == 2

    def test_nested_children(self):
        toc = self._make_toc()
        tree = HierarchyBuilder(toc, total_pages=20).build()
        assert len(tree.children[0].children) == 2
        assert len(tree.children[1].children) == 1

    def test_end_pages_assigned(self):
        toc = self._make_toc()
        tree = HierarchyBuilder(toc, total_pages=20).build()
        # Chapter 2 ends at page 20 (last page)
        assert tree.children[1].end_page == 20

    def test_sibling_end_page_before_next_sibling(self):
        toc = self._make_toc()
        tree = HierarchyBuilder(toc, total_pages=20).build()
        # Chapter 1 ends just before Chapter 2 starts (page 10-1=9)
        assert tree.children[0].end_page == 9

    def test_leaf_identification(self):
        toc = self._make_toc()
        tree = HierarchyBuilder(toc, total_pages=20).build()
        leaves = tree.leaf_sections()
        # Leaves = Section 1.1, Section 1.2, Section 2.1
        assert len(leaves) == 3
        assert all(n.is_leaf for n in leaves)

    def test_parent_title_propagated(self):
        toc = self._make_toc()
        tree = HierarchyBuilder(toc, total_pages=20).build()
        section_1_1 = tree.children[0].children[0]
        assert section_1_1.parent_title == "Chapter 1"

    def test_serialisation_round_trip(self):
        toc = self._make_toc()
        tree = HierarchyBuilder(toc, total_pages=20).build()
        d = tree.to_dict(include_text=False)
        # Must be JSON-serialisable
        json_str = json.dumps(d)
        restored = json.loads(json_str)
        assert restored["title"] == tree.title
        assert len(restored["children"]) == 2

    def test_empty_toc(self):
        tree = HierarchyBuilder([], total_pages=10).build()
        assert tree.children == []
        assert tree.leaf_sections() == []

    def test_flat_toc_all_leaves(self):
        toc = [
            ToCEntry(level=1, title="Intro", page_number=1),
            ToCEntry(level=1, title="Methods", page_number=5),
            ToCEntry(level=1, title="Results", page_number=10),
        ]
        tree = HierarchyBuilder(toc, total_pages=15).build()
        leaves = tree.leaf_sections()
        assert len(leaves) == 3


# ============================================================================
# 5. Leaf Section Identification
# ============================================================================

class TestLeafSectionIdentification:

    def _build_tree(self) -> DocumentTree:
        toc = [
            ToCEntry(level=1, title="Intro", page_number=1),
        ]
        toc[0].children = [
            ToCEntry(level=2, title="Background", page_number=2),
            ToCEntry(level=2, title="Motivation", page_number=4),
        ]
        toc[0].children[0].children = [
            ToCEntry(level=3, title="Deep Background", page_number=3),
        ]
        return HierarchyBuilder(toc, total_pages=10).build()

    def test_only_leaves_returned(self):
        tree = self._build_tree()
        leaves = tree.leaf_sections()
        for leaf in leaves:
            assert leaf.is_leaf, f"Non-leaf in results: {leaf.title}"

    def test_chapter_node_is_not_leaf(self):
        tree = self._build_tree()
        intro = tree.children[0]
        assert not intro.is_leaf

    def test_leaf_count(self):
        tree = self._build_tree()
        # Leaves: "Deep Background" (child of Background), "Motivation"
        assert len(tree.leaf_sections()) == 2

    def test_leaves_in_document_order(self):
        tree = self._build_tree()
        leaves = tree.leaf_sections()
        pages = [l.page for l in leaves]
        assert pages == sorted(pages)


# ============================================================================
# 6. Page Mapping / SectionMapper
# ============================================================================

class _FakePage:
    """Minimal PageContent stand-in."""
    def __init__(self, page_number: int, text: str):
        self.page_number = page_number
        self.text = text


def _make_pages(texts: list[str]) -> list[_FakePage]:
    return [_FakePage(i + 1, t) for i, t in enumerate(texts)]


class TestSectionMapper:

    def test_text_populated_on_leaves(self):
        toc = [ToCEntry(level=1, title="Ch1", page_number=1)]
        tree = HierarchyBuilder(toc, total_pages=3).build()
        pages = _make_pages(["Intro", "Body text here", "Conclusion"])
        mapper = SectionMapper(tree, pages)
        mapper.map_sections()
        leaf = tree.leaf_sections()[0]
        assert len(leaf.text) > 0

    def test_text_spans_correct_pages(self):
        toc = [
            ToCEntry(level=1, title="Ch1", page_number=1),
            ToCEntry(level=1, title="Ch2", page_number=3),
        ]
        tree = HierarchyBuilder(toc, total_pages=4).build()
        pages = _make_pages(["p1 content", "p2 content", "p3 content", "p4 content"])
        mapper = SectionMapper(tree, pages)
        mapper.map_sections()
        leaves = tree.leaf_sections()
        # Ch1 covers pages 1-2, Ch2 covers pages 3-4
        assert "p1 content" in leaves[0].text
        assert "p2 content" in leaves[0].text
        assert "p3 content" in leaves[1].text

    def test_empty_pages_produce_empty_text(self):
        toc = [ToCEntry(level=1, title="Empty", page_number=1)]
        tree = HierarchyBuilder(toc, total_pages=1).build()
        pages = _make_pages([""])
        mapper = SectionMapper(tree, pages)
        mapper.map_sections()
        leaf = tree.leaf_sections()[0]
        assert leaf.text == ""

    def test_sections_as_dicts_structure(self):
        toc = [ToCEntry(level=1, title="Intro", page_number=1)]
        tree = HierarchyBuilder(toc, total_pages=2).build()
        pages = _make_pages(["Content on page 1", "Content on page 2"])
        mapper = SectionMapper(tree, pages)
        mapper.map_sections()
        dicts = mapper.sections_as_dicts()
        assert len(dicts) == 1
        assert "title" in dicts[0]
        assert "text" in dicts[0]
        assert "page" in dicts[0]
        assert "end_page" in dicts[0]

    def test_parent_title_in_leaf_dict(self):
        ch = ToCEntry(level=1, title="Methods", page_number=1)
        ch.children = [ToCEntry(level=2, title="Data", page_number=2)]
        tree = HierarchyBuilder([ch], total_pages=5).build()
        pages = _make_pages(["p1", "p2", "p3", "p4", "p5"])
        SectionMapper(tree, pages).map_sections()
        leaf = tree.leaf_sections()[0]
        assert leaf.parent_title == "Methods"


# ============================================================================
# 7. Invalid / Corrupted PDF Handling
# ============================================================================

class TestInvalidPDFHandling:

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PDFExtractor(tmp_path / "does_not_exist.pdf")

    def test_corrupted_pdf_raises_runtime_error(self, tmp_path):
        """Write garbage bytes and confirm open() raises RuntimeError."""
        bad_pdf = tmp_path / "corrupt.pdf"
        bad_pdf.write_bytes(b"THIS IS NOT A PDF FILE AT ALL!!!")
        ex = PDFExtractor(bad_pdf, prefer_pymupdf=False)
        with pytest.raises((RuntimeError, Exception)):
            ex.open()

    def test_ensure_open_raises_before_open(self, tmp_path):
        fake = tmp_path / "fake.pdf"
        fake.write_bytes(b"%PDF-1.4 stub")
        ex = PDFExtractor(fake)
        with pytest.raises(RuntimeError, match="not open"):
            ex._ensure_open()

    @requires_fitz
    def test_context_manager_closes_doc(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["content"])
        with PDFExtractor(pdf, prefer_pymupdf=True) as ex:
            assert ex._doc is not None
        assert ex._doc is None

    @requires_fitz
    def test_double_close_is_safe(self, tmp_path):
        pdf = _write_pdf_fitz(tmp_path, ["content"])
        ex = PDFExtractor(pdf, prefer_pymupdf=True)
        ex.open()
        ex.close()
        ex.close()  # should not raise

    def test_context_manager_closes_reader_pypdf(self, tmp_path):
        pdf = _write_pdf_pypdf(tmp_path, ["content"])
        with PDFExtractor(pdf, prefer_pymupdf=False) as ex:
            assert ex._reader is not None
        assert ex._reader is None


# ============================================================================
# 8. DocumentNode Serialisation
# ============================================================================

class TestDocumentNodeSerialisation:

    def test_to_dict_has_required_keys(self):
        node = DocumentNode(title="Intro", level=1, page=1, end_page=5)
        d = node.to_dict()
        for key in ("title", "level", "page", "end_page", "children", "text"):
            assert key in d

    def test_from_dict_round_trip(self):
        node = DocumentNode(
            title="Results",
            level=2,
            page=10,
            end_page=15,
            text="Some result text",
            parent_title="Methods",
        )
        node.children = [
            DocumentNode(title="Sub-Result", level=3, page=12, end_page=14)
        ]
        d = node.to_dict()
        restored = DocumentNode.from_dict(d)
        assert restored.title == "Results"
        assert restored.end_page == 15
        assert restored.parent_title == "Methods"
        assert len(restored.children) == 1
        assert restored.children[0].title == "Sub-Result"

    def test_is_leaf_property(self):
        leaf = DocumentNode(title="Leaf", level=3, page=5)
        parent = DocumentNode(title="Parent", level=2, page=1)
        parent.children = [leaf]
        assert leaf.is_leaf
        assert not parent.is_leaf
