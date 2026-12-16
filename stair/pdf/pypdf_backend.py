"""
stair/pdf/pypdf_backend.py
──────────────────────────
Thin alias kept for backward compatibility.

The pypdf extraction logic now lives directly in PDFExtractor
(stair/pdf/extractor.py) with `prefer_pymupdf=False`.

This module re-exports PyPDFBackend as a convenience wrapper so that
any code that imported it directly continues to work unchanged.
"""

from __future__ import annotations

from pathlib import Path
from stair.pdf.extractor import PDFExtractor, PageContent, ToCEntry


class PyPDFBackend(PDFExtractor):
    """
    Backward-compatible alias for PDFExtractor with prefer_pymupdf=False.

    Forces pypdf backend regardless of PyMuPDF availability.
    All other behaviour is identical to PDFExtractor.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        min_section_chars: int = 100,
        toc_max_depth: int = 4,
    ) -> None:
        super().__init__(
            pdf_path=pdf_path,
            min_section_chars=min_section_chars,
            toc_max_depth=toc_max_depth,
            prefer_pymupdf=False,   # always use pypdf
        )


__all__ = ["PyPDFBackend", "PageContent", "ToCEntry"]
