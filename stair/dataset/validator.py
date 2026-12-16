"""
stair/dataset/validator.py
──────────────────────────
Milestone 3 (Task 1) — Extracted Textbook Corpus Validator.

Responsibilities
────────────────
1. Inspect the actual extracted files (`document.json`, `toc.json`, `sections.json`).
2. Verify chapter count, leaf section count, section IDs, parent-child
   relationships, page ranges, empty sections, and duplicate sections.
3. Deterministically assign canonical `section_id`s when absent from raw
   Milestone 2 outputs while preserving full source traceability.
4. Surface 5 representative sections and any corpus quality issues.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _slugify(text: str, max_len: int = 36) -> str:
    """Convert a section title into a clean ASCII slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("_")
    return slug or "section"


def make_section_id(index: int, title: str) -> str:
    """
    Create a deterministic, guaranteed-unique leaf section ID.

    Format: ``sec_<4-digit 1-based index>_<slug>``
    Example: ``sec_0001_preface``
    """
    return f"sec_{index + 1:04d}_{_slugify(title)}"


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class SectionRecord:
    """Validated leaf section with canonical ID and full hierarchy context."""

    section_id: str
    index: int
    title: str
    level: int
    page: int
    end_page: int
    parent_title: Optional[str]
    chapter_title: str
    hierarchy_path: list[str]
    source: str
    text: str
    char_count: int

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "section_id": self.section_id,
            "index": self.index,
            "title": self.title,
            "level": self.level,
            "page": self.page,
            "end_page": self.end_page,
            "parent_title": self.parent_title,
            "chapter_title": self.chapter_title,
            "hierarchy_path": self.hierarchy_path,
            "source": self.source,
            "char_count": self.char_count,
        }
        if include_text:
            d["text"] = self.text
        return d


@dataclass
class ValidationReport:
    """Structured report produced by Task 1 corpus validation."""

    doc_title: str
    total_pages: int
    n_chapters: int
    n_toc_nodes: int
    n_leaf_sections: int
    raw_section_ids_present: int
    assigned_section_ids: int
    parent_child_issues: list[str] = field(default_factory=list)
    invalid_page_ranges: list[dict[str, Any]] = field(default_factory=list)
    empty_sections: list[dict[str, Any]] = field(default_factory=list)
    sparse_sections: list[dict[str, Any]] = field(default_factory=list)
    duplicate_titles: dict[str, int] = field(default_factory=dict)
    shared_page_spans_count: int = 0
    identical_text_sections_count: int = 0
    spacing_artifact_sections_count: int = 0
    representative_sections: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True if structural integrity checks pass (no corrupt pages/tree/empty)."""
        return (
            self.n_chapters > 0
            and self.n_leaf_sections > 0
            and len(self.parent_child_issues) == 0
            and len(self.invalid_page_ranges) == 0
            and len(self.empty_sections) == 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_title": self.doc_title,
            "total_pages": self.total_pages,
            "n_chapters": self.n_chapters,
            "n_toc_nodes": self.n_toc_nodes,
            "n_leaf_sections": self.n_leaf_sections,
            "raw_section_ids_present": self.raw_section_ids_present,
            "assigned_section_ids": self.assigned_section_ids,
            "parent_child_issues": self.parent_child_issues,
            "invalid_page_ranges": self.invalid_page_ranges,
            "empty_sections": self.empty_sections,
            "sparse_sections_count": len(self.sparse_sections),
            "duplicate_titles_count": len(self.duplicate_titles),
            "duplicate_titles_sample": dict(list(self.duplicate_titles.items())[:10]),
            "shared_page_spans_count": self.shared_page_spans_count,
            "identical_text_sections_count": self.identical_text_sections_count,
            "spacing_artifact_sections_count": self.spacing_artifact_sections_count,
            "representative_sections": self.representative_sections,
            "notes": self.notes,
            "is_valid": self.is_valid,
        }


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


def _resolve_document_path(
    document_path: Optional[Path],
    project_root: Path,
) -> tuple[Path, list[str]]:
    """Locate document.json, noting if it sits in data/structures/ vs data/processed/."""
    notes: list[str] = []
    if document_path is not None:
        if not document_path.exists():
            raise FileNotFoundError(f"document.json not found at: {document_path}")
        return document_path, notes

    processed_doc = project_root / "data" / "processed" / "document.json"
    structures_doc = project_root / "data" / "structures" / "document.json"
    if processed_doc.exists():
        return processed_doc, notes
    if structures_doc.exists():
        notes.append(
            "data/processed/document.json does not exist; loaded actual file at data/structures/document.json."
        )
        return structures_doc, notes
    raise FileNotFoundError(
        "Could not find document.json in data/processed/ or data/structures/."
    )


def load_and_validate_corpus(
    project_root: Path | str | None = None,
    document_path: Path | str | None = None,
    toc_path: Path | str | None = None,
    sections_path: Path | str | None = None,
    min_section_chars: int = 100,
) -> tuple[list[SectionRecord], ValidationReport]:
    """
    Load and validate `document.json`, `toc.json`, and `sections.json`.

    Returns
    -------
    tuple[list[SectionRecord], ValidationReport]
        Validated leaf section records (with deterministic `section_id`s)
        and a structured `ValidationReport`.
    """
    root = (
        Path(project_root)
        if project_root
        else Path(__file__).resolve().parent.parent.parent
    )

    doc_file, notes = _resolve_document_path(
        Path(document_path) if document_path else None, root
    )
    toc_file = Path(toc_path) if toc_path else root / "data" / "processed" / "toc.json"
    sec_file = (
        Path(sections_path)
        if sections_path
        else root / "data" / "processed" / "sections.json"
    )

    for req_file in (toc_file, sec_file):
        if not req_file.exists():
            raise FileNotFoundError(f"Required extracted file not found: {req_file}")

    doc_data = json.loads(doc_file.read_text(encoding="utf-8"))
    toc_data = json.loads(toc_file.read_text(encoding="utf-8"))
    raw_sections = json.loads(sec_file.read_text(encoding="utf-8"))

    doc_title = doc_data.get("title", "Document")
    total_pages = int(doc_data.get("total_pages", 0))
    doc_chapters = doc_data.get("children", [])
    toc_chapters = toc_data.get("children", [])

    parent_child_issues: list[str] = []
    if len(doc_chapters) != len(toc_chapters):
        parent_child_issues.append(
            f"Chapter count mismatch: document.json has {len(doc_chapters)}, "
            f"toc.json has {len(toc_chapters)}."
        )

    # Walk document.json to verify parent-child integrity and collect DFS leaves
    tree_leaves: list[dict[str, Any]] = []
    n_toc_nodes = 0

    def _walk(
        nodes: list[dict[str, Any]],
        expected_parent: Optional[str],
        chapter_title: Optional[str],
        ancestors: list[str],
    ) -> None:
        nonlocal n_toc_nodes
        for node in nodes:
            n_toc_nodes += 1
            title = node.get("title", "")
            level = int(node.get("level", 1))
            ch_title = title if level == 1 or chapter_title is None else chapter_title
            path = [*ancestors, title]

            if node.get("parent_title") != expected_parent:
                parent_child_issues.append(
                    f"Node '{title}' has parent_title={node.get('parent_title')!r}, "
                    f"expected {expected_parent!r}."
                )

            children = node.get("children", [])
            if not children:
                tree_leaves.append(
                    {
                        "title": title,
                        "level": level,
                        "page": int(node.get("page", 0)),
                        "end_page": int(node.get("end_page", 0)),
                        "parent_title": node.get("parent_title"),
                        "chapter_title": ch_title,
                        "hierarchy_path": path,
                    }
                )
            else:
                _walk(children, title, ch_title, path)

    _walk(doc_chapters, expected_parent=None, chapter_title=None, ancestors=[])

    if len(tree_leaves) != len(raw_sections):
        parent_child_issues.append(
            f"Leaf count mismatch: document.json has {len(tree_leaves)} leaves, "
            f"sections.json has {len(raw_sections)} entries."
        )

    # Inspect raw section_ids, page ranges, empty/sparse/duplicate sections
    raw_section_ids_present = sum(1 for s in raw_sections if s.get("section_id"))
    if raw_section_ids_present == 0:
        notes.append(
            "sections.json does not contain a 'section_id' field; "
            "assigned canonical deterministic IDs (sec_0001_...) during validation."
        )

    invalid_page_ranges: list[dict[str, Any]] = []
    empty_sections: list[dict[str, Any]] = []
    sparse_sections: list[dict[str, Any]] = []
    records: list[SectionRecord] = []

    for idx, sec in enumerate(raw_sections):
        title = sec.get("title", "")
        page = int(sec.get("page", 0))
        end_page = int(sec.get("end_page", 0))
        text = sec.get("text", "") or ""
        char_count = int(sec.get("char_count", len(text)))

        # Cross-check against document.json DFS leaf if aligned
        if idx < len(tree_leaves):
            tl = tree_leaves[idx]
            if tl["title"] != title or tl["page"] != page or tl["end_page"] != end_page:
                parent_child_issues.append(
                    f"Index {idx} mismatch between document.json ({tl['title']!r} "
                    f"p.{tl['page']}-{tl['end_page']}) and sections.json ({title!r} p.{page}-{end_page})."
                )
            chapter_title = tl["chapter_title"]
            hierarchy_path = tl["hierarchy_path"]
        else:
            chapter_title = sec.get("parent_title") or title
            hierarchy_path = [chapter_title, title]

        sec_id = str(sec.get("section_id") or make_section_id(idx, title))

        if page < 1 or end_page < page or (total_pages > 0 and end_page > total_pages):
            invalid_page_ranges.append(
                {
                    "section_id": sec_id,
                    "title": title,
                    "page": page,
                    "end_page": end_page,
                }
            )

        if not text.strip():
            empty_sections.append({"section_id": sec_id, "title": title, "page": page})
        elif len(text.strip()) < min_section_chars:
            sparse_sections.append(
                {
                    "section_id": sec_id,
                    "title": title,
                    "page": page,
                    "char_count": char_count,
                }
            )

        records.append(
            SectionRecord(
                section_id=sec_id,
                index=idx,
                title=title,
                level=int(sec.get("level", 1)),
                page=page,
                end_page=end_page,
                parent_title=sec.get("parent_title"),
                chapter_title=chapter_title,
                hierarchy_path=hierarchy_path,
                source=str(sec.get("source", "native")),
                text=text,
                char_count=char_count,
            )
        )

    # Check ID uniqueness
    id_counts = Counter(r.section_id for r in records)
    dup_ids = [sid for sid, cnt in id_counts.items() if cnt > 1]
    if dup_ids:
        parent_child_issues.append(f"Duplicate section_ids detected: {dup_ids[:5]}")

    # Check duplicate titles, shared page spans, identical text, spacing artifacts
    title_counts = Counter(r.title for r in records)
    duplicate_titles = {t: c for t, c in title_counts.items() if c > 1}
    if duplicate_titles:
        notes.append(
            f"{len(duplicate_titles)} section titles repeat across chapters "
            f"(e.g., 'Training' appears {duplicate_titles.get('Training', 0)} times); "
            "unique section_ids are required to disambiguate them."
        )

    span_counts = Counter((r.page, r.end_page) for r in records)
    shared_spans = sum(1 for c in span_counts.values() if c > 1)
    identical_text_count = len(records) - len({r.text for r in records})
    if shared_spans > 0:
        notes.append(
            f"{shared_spans} (page, end_page) spans are shared by multiple leaf sections, "
            f"causing {identical_text_count} sections to share identical page-level text."
        )

    spacing_artifacts = sum(
        1 for r in records if re.search(r"[A-Za-z]{20,}", r.text)
    )
    if spacing_artifacts > 0:
        notes.append(
            f"{spacing_artifacts}/{len(records)} sections contain XeTeX/pypdf "
            "missing-space token artifacts (e.g., glued words on tightly-kerned lines); "
            "strict sentence filtering is applied during question generation."
        )

    # Select 5 representative sections evenly across the textbook
    rep_indices = sorted(
        {
            0,
            min(50, len(records) - 1),
            min(200, len(records) - 1),
            min(400, len(records) - 1),
            min(600, len(records) - 1),
        }
    )
    representative_sections = [
        {
            "section_id": records[i].section_id,
            "title": records[i].title,
            "chapter_title": records[i].chapter_title,
            "parent_title": records[i].parent_title,
            "page": records[i].page,
            "end_page": records[i].end_page,
            "char_count": records[i].char_count,
        }
        for i in rep_indices
        if 0 <= i < len(records)
    ]

    report = ValidationReport(
        doc_title=doc_title,
        total_pages=total_pages,
        n_chapters=len(doc_chapters),
        n_toc_nodes=n_toc_nodes,
        n_leaf_sections=len(records),
        raw_section_ids_present=raw_section_ids_present,
        assigned_section_ids=len(records),
        parent_child_issues=parent_child_issues,
        invalid_page_ranges=invalid_page_ranges,
        empty_sections=empty_sections,
        sparse_sections=sparse_sections,
        duplicate_titles=duplicate_titles,
        shared_page_spans_count=shared_spans,
        identical_text_sections_count=identical_text_count,
        spacing_artifact_sections_count=spacing_artifacts,
        representative_sections=representative_sections,
        notes=notes,
    )

    logger.info(
        f"Validation complete — chapters={report.n_chapters}, "
        f"leaves={report.n_leaf_sections}, valid={report.is_valid}"
    )
    return records, report
