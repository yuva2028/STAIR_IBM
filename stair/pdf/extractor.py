"""
stair/pdf/extractor.py
─────────────────────
Module:  PDF text extraction and Table-of-Contents (ToC) parsing.

Primary backend : pypdf  (pure Python, no native extensions — works on all
                           systems regardless of Application Control policies)
Optional backend: PyMuPDF / fitz  (higher quality text extraction when the
                           native extension is permitted by the OS)

Responsibilities
────────────────
1. Load a PDF file safely (pypdf by default, fitz if available).
2. Extract full page-by-page text with metadata (page numbers).
3. Parse the embedded PDF outline (bookmarks) into a structured ToC list.
4. Fall back to heuristic heading detection when no outline is embedded.

All public functions return plain Python dicts/lists so they are easily
serialisable to JSON for caching between pipeline runs.

Usage
─────
    from stair.pdf.extractor import PDFExtractor

    extractor = PDFExtractor("path/to/textbook.pdf")
    pages     = extractor.extract_pages()
    toc       = extractor.extract_toc()
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

# ---------------------------------------------------------------------------
# Backend availability probe  (import-time, no DLL load)
# ---------------------------------------------------------------------------

def _fitz_available() -> bool:
    """
    Return True only if PyMuPDF can be fully imported (DLL not blocked).
    This is intentionally a runtime probe, not a module-level import, so that
    systems with Application Control policies do not error at import time.
    """
    try:
        try:
            import pymupdf as fitz  # noqa: F401
        except ImportError:
            import fitz  # noqa: F401
        # Probe the C extension to catch DLL-load failures
        _ = fitz.version
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Data Classes  (shared by both backends)
# ---------------------------------------------------------------------------


@dataclass
class PageContent:
    """Text content of a single PDF page."""

    page_number: int          # 1-indexed
    text: str                 # raw extracted text
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.char_count = len(self.text)


@dataclass
class ToCEntry:
    """A single entry in the Table of Contents."""

    level: int          # 1 = chapter, 2 = section, 3 = subsection, …
    title: str
    page_number: int    # 1-indexed page where this section starts
    children: list["ToCEntry"] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Recursively serialise to a plain dict."""
        return {
            "level": self.level,
            "title": self.title,
            "page_number": self.page_number,
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ToCEntry":
        """Reconstruct from a plain dict (e.g. loaded from JSON)."""
        entry = cls(
            level=d["level"],
            title=d["title"],
            page_number=d["page_number"],
        )
        entry.children = [cls.from_dict(c) for c in d.get("children", [])]
        return entry


# ---------------------------------------------------------------------------
# Shared heuristic helpers (used by both backends)
# ---------------------------------------------------------------------------

_HEURISTIC_PATTERNS = [
    (re.compile(r"^(Chapter|CHAPTER|UNIT|Unit)\s+\d+", re.MULTILINE), 1),
    (re.compile(r"^\d+\.\d+\.\d+\s+[A-Z]", re.MULTILINE), 3),
    (re.compile(r"^\d+\.\d+\s+[A-Z]", re.MULTILINE), 2),
    (re.compile(r"^\d+\s+[A-Z][A-Za-z ]{3,}", re.MULTILINE), 1),
]


def _heuristic_toc_from_pages(pages: list[PageContent]) -> list[ToCEntry]:
    """
    Detect section headings by pattern-matching page text.
    Used when no native PDF outline is available.
    """
    flat: list[ToCEntry] = []
    seen: set[str] = set()

    for page in pages:
        for pattern, level in _HEURISTIC_PATTERNS:
            for match in pattern.finditer(page.text):
                title = match.group().strip()
                key = f"{title}|{page.page_number}"
                if key not in seen:
                    seen.add(key)
                    flat.append(
                        ToCEntry(level=level, title=title, page_number=page.page_number)
                    )

    flat.sort(key=lambda e: (e.page_number, e.level))
    return flat


def _count_toc_entries(entries: list[ToCEntry]) -> int:
    """Recursively count all ToC entries including nested children."""
    count = 0
    for e in entries:
        count += 1 + _count_toc_entries(e.children)
    return count


# ---------------------------------------------------------------------------
# PDFExtractor  — unified public API
# ---------------------------------------------------------------------------


class PDFExtractor:
    """
    Extracts text and structure from a PDF file.

    Backend selection (automatic)
    ─────────────────────────────
    1. **pypdf** is the primary backend (`prefer_pymupdf=False` by default).
       It is a pure-Python library with no native extensions, so it works
       regardless of OS Application Control policies (e.g. Windows Smart App
       Control / WDAC).
    2. **PyMuPDF (fitz)** is an optional backend. When `prefer_pymupdf=True`
       is passed *and* PyMuPDF is fully importable without OS blocks, PyMuPDF
       is used; otherwise it silently falls back to pypdf.

    Parameters
    ----------
    pdf_path : str | Path
        Absolute or relative path to the PDF file.
    min_section_chars : int
        Minimum character count for a page to be considered non-empty.
    toc_max_depth : int
        Maximum ToC depth level to include (1 = chapters only).
    prefer_pymupdf : bool
        When False (default), use pypdf as the primary backend.
        Set True to use PyMuPDF if available (falls back to pypdf if blocked).

    Raises
    ------
    FileNotFoundError
        If `pdf_path` does not exist.
    RuntimeError
        If the chosen backend fails to open the file.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        min_section_chars: int = 100,
        toc_max_depth: int = 4,
        prefer_pymupdf: bool = False,
        # Legacy parameter — kept for backward compatibility, ignored
        page_margin_top: float = 0.05,
        page_margin_bottom: float = 0.05,
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self.min_section_chars = min_section_chars
        self.toc_max_depth = toc_max_depth
        self.page_margin_top = page_margin_top
        self.page_margin_bottom = page_margin_bottom

        self._pages: list[PageContent] = []
        self._toc: list[ToCEntry] = []
        self.metadata: dict[str, str] = {}

        # Internal handles — only one will be non-None after open()
        self._doc: Optional[object] = None      # fitz.Document
        self._reader: Optional[object] = None   # pypdf.PdfReader

        # Decide which backend to use
        self._use_fitz = prefer_pymupdf and _fitz_available()
        self._backend_name = "PyMuPDF (fitz)" if self._use_fitz else "pypdf"

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")

        logger.info(
            f"PDFExtractor initialised for: {self.pdf_path.name} "
            f"[backend: {self._backend_name}]"
        )

    # ------------------------------------------------------------------
    # Context-manager / lifecycle
    # ------------------------------------------------------------------

    def open(self) -> "PDFExtractor":
        """Open the PDF document. Returns self for use as a context manager."""
        if self._use_fitz:
            self._open_fitz()
        else:
            self._open_pypdf()
        return self

    def close(self) -> None:
        """Release all document handles."""
        if self._doc is not None:
            try:
                self._doc.close()
            except Exception:
                pass
            self._doc = None
            logger.debug("PyMuPDF document closed.")
        if self._reader is not None:
            self._reader = None
            logger.debug("pypdf reader released.")

    def __enter__(self) -> "PDFExtractor":
        return self.open()

    def __exit__(self, *_) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Public API — text extraction
    # ------------------------------------------------------------------

    def extract_pages(self) -> list[PageContent]:
        """
        Extract text from every page.

        Returns
        -------
        list[PageContent]
            One entry per page (1-indexed). Sparse pages are logged.
        """
        self._ensure_open()
        if self._use_fitz and self._doc is not None:
            pages = self._extract_pages_fitz()
        else:
            pages = self._extract_pages_pypdf()

        self._pages = pages
        logger.info(
            f"Extracted text from {len(pages)} pages "
            f"[{self._backend_name}]."
        )
        return pages

    # ------------------------------------------------------------------
    # Public API — ToC extraction
    # ------------------------------------------------------------------

    def extract_toc(self) -> list[ToCEntry]:
        """
        Extract the Table of Contents from the PDF outline.

        Strategy
        ────────
        1. Read the native PDF bookmark outline (via fitz or pypdf).
        2. If the outline is empty, fall back to heuristic heading detection.

        Returns
        -------
        list[ToCEntry]
            Top-level ToC entries; each may have nested `children`.
        """
        self._ensure_open()

        if self._use_fitz and self._doc is not None:
            entries = self._extract_toc_fitz()
        else:
            entries = self._extract_toc_pypdf()

        self._toc = entries
        return entries

    # ------------------------------------------------------------------
    # Public API — convenience
    # ------------------------------------------------------------------

    def get_page_text(self, page_number: int) -> str:
        """Return the extracted text for a 1-indexed page number."""
        if not self._pages:
            self.extract_pages()
        for p in self._pages:
            if p.page_number == page_number:
                return p.text
        raise IndexError(
            f"Page {page_number} not found (doc has {len(self._pages)} pages)."
        )

    def get_section_text(self, start_page: int, end_page: int) -> str:
        """Return concatenated text for a range of pages (inclusive)."""
        if not self._pages:
            self.extract_pages()
        texts = [
            p.text
            for p in self._pages
            if start_page <= p.page_number <= end_page
        ]
        return "\n\n".join(texts)

    def toc_as_dicts(self) -> list[dict]:
        """Return the ToC as a list of plain dicts (JSON-serialisable)."""
        return [e.to_dict() for e in self._toc]

    # ------------------------------------------------------------------
    # Internal — open helpers
    # ------------------------------------------------------------------

    def _open_fitz(self) -> None:
        try:
            try:
                import pymupdf as fitz
            except ImportError:
                import fitz
            self._doc = fitz.open(str(self.pdf_path))
            page_count = self._doc.page_count
            raw_meta = self._doc.metadata or {}
            self.metadata = {
                "title":    str(raw_meta.get("title", "") or ""),
                "author":   str(raw_meta.get("author", "") or ""),
                "creator":  str(raw_meta.get("creator", "") or ""),
                "producer": str(raw_meta.get("producer", "") or ""),
                "subject":  str(raw_meta.get("subject", "") or ""),
            }
            logger.info(f"PyMuPDF opened: {self.pdf_path.name} ({page_count} pages)")
        except Exception as exc:
            raise RuntimeError(
                f"PyMuPDF failed to open '{self.pdf_path}': {exc}"
            ) from exc

    def _open_pypdf(self) -> None:
        try:
            import pypdf
            self._reader = pypdf.PdfReader(str(self.pdf_path))
            page_count = len(self._reader.pages)
            info = self._reader.metadata or {}
            self.metadata = {
                "title":    str(info.get("/Title", "") or ""),
                "author":   str(info.get("/Author", "") or ""),
                "creator":  str(info.get("/Creator", "") or ""),
                "producer": str(info.get("/Producer", "") or ""),
                "subject":  str(info.get("/Subject", "") or ""),
            }
            logger.info(f"pypdf opened: {self.pdf_path.name} ({page_count} pages)")
        except ImportError as exc:
            raise ImportError(
                "pypdf is not installed. Run: pip install pypdf"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"pypdf failed to open '{self.pdf_path}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Internal — text extraction
    # ------------------------------------------------------------------

    def _extract_pages_fitz(self) -> list[PageContent]:
        pages: list[PageContent] = []
        for page_idx in range(self._doc.page_count):
            page = self._doc[page_idx]
            page_number = page_idx + 1
            rect = page.rect
            clip = rect + (
                0,
                rect.height * self.page_margin_top,
                0,
                -rect.height * self.page_margin_bottom,
            )
            text = page.get_text("text", clip=clip).strip()
            pc = PageContent(page_number=page_number, text=text)
            if pc.char_count < self.min_section_chars:
                logger.debug(f"Page {page_number}: sparse ({pc.char_count} chars)")
            pages.append(pc)
        return pages

    def _extract_pages_pypdf(self) -> list[PageContent]:
        pages: list[PageContent] = []
        for idx, page in enumerate(self._reader.pages):
            page_number = idx + 1
            try:
                text = (page.extract_text() or "").strip()
            except Exception as exc:
                logger.warning(f"Page {page_number}: text extraction failed — {exc}")
                text = ""
            pc = PageContent(page_number=page_number, text=text)
            if pc.char_count < self.min_section_chars:
                logger.debug(f"Page {page_number}: sparse ({pc.char_count} chars)")
            pages.append(pc)
        return pages

    # ------------------------------------------------------------------
    # Internal — ToC extraction
    # ------------------------------------------------------------------

    def _extract_toc_fitz(self) -> list[ToCEntry]:
        raw_toc = self._doc.get_toc(simple=False)
        if raw_toc:
            entries = self._parse_native_toc(raw_toc)
            logger.info(
                f"PyMuPDF: extracted {_count_toc_entries(entries)} ToC entries "
                f"from native outline."
            )
        else:
            logger.warning("PyMuPDF: no native outline. Falling back to heuristic.")
            if not self._pages:
                self._pages = self._extract_pages_fitz()
            entries = _heuristic_toc_from_pages(self._pages)
            logger.info(
                f"PyMuPDF heuristic: {_count_toc_entries(entries)} entries."
            )
        return entries

    def _extract_toc_pypdf(self) -> list[ToCEntry]:
        try:
            outline = self._reader.outline
        except Exception:
            outline = []

        if outline:
            entries = self._parse_pypdf_outline(outline, level=1)
            logger.info(
                f"pypdf: extracted {_count_toc_entries(entries)} ToC entries "
                f"from native outline."
            )
        else:
            logger.warning("pypdf: no native outline. Falling back to heuristic.")
            if not self._pages:
                self._pages = self._extract_pages_pypdf()
            entries = _heuristic_toc_from_pages(self._pages)
            logger.info(
                f"pypdf heuristic: {_count_toc_entries(entries)} entries."
            )
        return entries

    # ------------------------------------------------------------------
    # Internal — ToC parsing helpers
    # ------------------------------------------------------------------

    def _parse_native_toc(self, raw_toc: list) -> list[ToCEntry]:
        """
        Convert PyMuPDF's flat get_toc() output into a nested tree.
        PyMuPDF returns: [[level, title, page, ...], ...]
        """
        entries: list[ToCEntry] = []
        stack: list[ToCEntry] = []

        for item in raw_toc:
            level, title, page = item[0], item[1], item[2]
            if level > self.toc_max_depth:
                continue
            title = title.strip()
            if not title:
                continue
            entry = ToCEntry(level=level, title=title, page_number=max(1, page))
            while stack and stack[-1].level >= level:
                stack.pop()
            if stack:
                stack[-1].children.append(entry)
            else:
                entries.append(entry)
            stack.append(entry)

        return entries

    def _parse_pypdf_outline(self, outline: list, level: int) -> list[ToCEntry]:
        """
        Recursively parse a pypdf outline into ToCEntry objects.

        pypdf outlines are heterogeneous: each item is either a
        Destination (a leaf bookmark) or a list (sub-outline).
        """
        if level > self.toc_max_depth:
            return []

        entries: list[ToCEntry] = []
        i = 0
        while i < len(outline):
            item = outline[i]

            if isinstance(item, list):
                # Sub-level for the previous bookmark
                if entries:
                    entries[-1].children = self._parse_pypdf_outline(
                        item, level + 1
                    )
                i += 1
                continue

            title = (getattr(item, "title", "") or "").strip()
            if not title:
                i += 1
                continue

            page_number = self._pypdf_resolve_page(item)
            entry = ToCEntry(level=level, title=title, page_number=page_number)
            entries.append(entry)
            i += 1

        return entries

    def _pypdf_resolve_page(self, dest) -> int:
        """
        Resolve a pypdf bookmark destination to a 1-indexed page number.

        pypdf ≥ 3.x exposes `dest.page` as an IndirectObject. The most
        reliable resolution is via `get_page_number()` on the reader.
        """
        try:
            # pypdf ≥ 3.x: reader.get_destination_page_number(dest)
            if hasattr(self._reader, "get_destination_page_number"):
                n = self._reader.get_destination_page_number(dest)
                if n is not None:
                    return int(n) + 1  # 0-indexed → 1-indexed

            # Fallback: walk pages to find the matching indirect ref
            dest_ref = getattr(dest, "page", None)
            if dest_ref is not None:
                dest_ref_idnum = getattr(dest_ref, "idnum", None)
                for idx, p in enumerate(self._reader.pages):
                    ref = getattr(p, "indirect_reference", None)
                    if ref is not None and getattr(ref, "idnum", None) == dest_ref_idnum:
                        return idx + 1
        except Exception:
            pass
        return 1  # safe default

    # ------------------------------------------------------------------
    # Internal — guards
    # ------------------------------------------------------------------

    def _ensure_open(self) -> None:
        """Raise if the document has not been opened yet."""
        if self._doc is None and self._reader is None:
            raise RuntimeError(
                "PDF document is not open. "
                "Call .open() or use the context manager."
            )

    # ------------------------------------------------------------------
    # Static helpers (used by pipeline and tests)
    # ------------------------------------------------------------------

    @staticmethod
    def _count_entries(entries: list[ToCEntry]) -> int:
        """Recursively count all ToC entries. Delegates to module-level helper."""
        return _count_toc_entries(entries)
