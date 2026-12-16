"""
stair/pdf/pipeline.py
─────────────────────
Milestone 2 — End-to-end PDF processing pipeline.

Runs extraction, TOC parsing, hierarchy building, section mapping,
and saves all outputs under data/processed/ and data/structures/.

PDF backend
───────────
pypdf is used by default (pure Python, no native extensions).
PyMuPDF is used automatically when available and not blocked by OS policy.

Usage (CLI)
───────────
    python -m stair.pdf.pipeline                           # uses default PDF
    python -m stair.pdf.pipeline path/to/custom.pdf        # custom PDF
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from loguru import logger

# Allow running as `python stair/pdf/pipeline.py` from project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from stair.pdf.extractor import PDFExtractor
from stair.structure.builder import HierarchyBuilder, SectionMapper


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PDF = _PROJECT_ROOT / "data" / "raw" / "dive_into_deep_learning.pdf"
DIR_PROCESSED = _PROJECT_ROOT / "data" / "processed"
DIR_STRUCTURES = _PROJECT_ROOT / "data" / "structures"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(pdf_path: Path | None = None) -> dict:
    """
    Full Milestone 2 processing pipeline.

    Parameters
    ----------
    pdf_path : Path | None
        Path to the PDF. Defaults to data/raw/dive_into_deep_learning.pdf.

    Returns
    -------
    dict
        Summary statistics.
    """
    pdf_path = Path(pdf_path) if pdf_path else DEFAULT_PDF

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    DIR_PROCESSED.mkdir(parents=True, exist_ok=True)
    DIR_STRUCTURES.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("STAIR Milestone 2 — PDF Processing Pipeline")
    logger.info(f"Input: {pdf_path}")
    logger.info("=" * 60)

    # ── Step 1: Open & extract ────────────────────────────────────────
    # PDFExtractor selects the best available backend automatically.
    # On systems where PyMuPDF's native extension is blocked (e.g. Windows
    # Smart App Control), it transparently falls back to pypdf.
    with PDFExtractor(pdf_path) as ex:
        pages = ex.extract_pages()
        toc_entries = ex.extract_toc()
        raw_meta = ex.metadata      # populated by whichever backend opened

    total_pages = len(pages)
    n_bookmarks = PDFExtractor._count_entries(toc_entries)

    doc_title = (
        (raw_meta.get("title") or "").strip()
        or pdf_path.stem.replace("_", " ").title()
    )
    metadata = {
        "title":       doc_title,
        "author":      raw_meta.get("author", ""),
        "creator":     raw_meta.get("creator", ""),
        "producer":    raw_meta.get("producer", ""),
        "subject":     raw_meta.get("subject", ""),
        "source_file": str(pdf_path.name),
        "total_pages": total_pages,
        "n_bookmarks": n_bookmarks,
        "backend":     ex._backend_name,
    }

    # ── Step 2: Build hierarchy ───────────────────────────────────────
    builder = HierarchyBuilder(
        toc_entries=toc_entries,
        total_pages=total_pages,
        doc_title=doc_title,
        metadata=metadata,
    )
    tree = builder.build()

    # ── Step 3: Map sections ──────────────────────────────────────────
    mapper = SectionMapper(tree, pages)
    mapper.map_sections()

    leaves = tree.leaf_sections()
    n_chapters = len(tree.children)
    n_leaves = len(leaves)

    # ── Step 4: Save outputs ──────────────────────────────────────────

    # 4a. document.json  — full tree with text
    document_json_path = DIR_STRUCTURES / "document.json"
    with document_json_path.open("w", encoding="utf-8") as f:
        json.dump(tree.to_dict(include_text=True), f, ensure_ascii=False, indent=2)
    logger.info(f"Saved document.json  → {document_json_path}")

    # 4b. toc.json — tree WITHOUT text (lightweight)
    toc_json_path = DIR_PROCESSED / "toc.json"
    with toc_json_path.open("w", encoding="utf-8") as f:
        json.dump(tree.to_dict(include_text=False), f, ensure_ascii=False, indent=2)
    logger.info(f"Saved toc.json       → {toc_json_path}")

    # 4c. sections.json — flat list of leaf sections with text
    sections_list = [
        {
            "title":        leaf.title,
            "level":        leaf.level,
            "page":         leaf.page,
            "end_page":     leaf.end_page,
            "parent_title": leaf.parent_title,
            "source":       leaf.source,
            "text":         leaf.text,
            "char_count":   len(leaf.text),
        }
        for leaf in leaves
    ]
    sections_json_path = DIR_PROCESSED / "sections.json"
    with sections_json_path.open("w", encoding="utf-8") as f:
        json.dump(sections_list, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved sections.json  → {sections_json_path}")

    # ── Step 5: Print summary ─────────────────────────────────────────
    summary = {
        "pdf_title":      doc_title,
        "total_pages":    total_pages,
        "n_bookmarks":    n_bookmarks,
        "n_chapters":     n_chapters,
        "n_leaf_sections": n_leaves,
        "backend":        ex._backend_name,
        "status":         "SUCCESS",
        "outputs": {
            "document_json": str(document_json_path),
            "toc_json":      str(toc_json_path),
            "sections_json": str(sections_json_path),
        },
    }

    print("\n" + "=" * 60)
    print("  STAIR Milestone 2 — Extraction Complete")
    print("=" * 60)
    print(f"  PDF Title        : {doc_title}")
    print(f"  Total Pages      : {total_pages}")
    print(f"  Bookmarks Found  : {n_bookmarks}")
    print(f"  Top-Level Chpts  : {n_chapters}")
    print(f"  Leaf Sections    : {n_leaves}")
    print(f"  Backend          : {ex._backend_name}")
    print(f"  Status           : SUCCESS ✓")
    print("=" * 60)
    print(f"  → {document_json_path}")
    print(f"  → {toc_json_path}")
    print(f"  → {sections_json_path}")
    print("=" * 60 + "\n")

    return summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    run_pipeline(_pdf)
