"""
src/stair/section_fetcher.py
────────────────────────────
STAIR Section Fetcher: Fetches section text, page metadata, chapter context,
and formatted citations for predicted leaf sections.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from loguru import logger


# ---------------------------------------------------------------------------
# Fetched Section Data Class
# ---------------------------------------------------------------------------


@dataclass
class FetchedSection:
    """Represents a retrieved section with complete content and metadata."""

    section_id: str
    section_title: str
    chapter_title: str
    page: int
    end_page: int
    pages: list[int]
    text: str
    char_count: int
    word_count: int
    hierarchy_path: list[str] = field(default_factory=list)
    citation: str = ""
    source: str = "native"

    def to_dict(self) -> dict[str, Any]:
        """Convert fetched section to dictionary."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Section Fetcher Engine
# ---------------------------------------------------------------------------


class SectionFetcher:
    """
    Fetches corresponding section text, page metadata, and citations
    for leaf sections identified by the STAIR retriever.
    """

    def __init__(
        self,
        sections_path: str = "data/processed/sections.json",
        registry_path: str = "data/datasets/section_registry.json",
        document_path: str = "data/processed/document.json",
    ) -> None:
        self.sections_path = Path(sections_path)
        self.registry_path = Path(registry_path)
        self.document_path = Path(document_path)

        self._doc_title = "Dive into Deep Learning"
        self._doc_author = "Aston Zhang, Zachary C. Lipton, Mu Li, and Alexander J. Smola"

        self._sections: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}
        self._by_title: dict[str, list[dict[str, Any]]] = {}

        self._load_document_metadata()
        self._load_data()

    def _load_document_metadata(self) -> None:
        """Load textbook metadata if document.json is available."""
        if self.document_path.exists():
            try:
                doc = json.loads(self.document_path.read_text(encoding="utf-8"))
                meta = doc.get("metadata", {})
                self._doc_title = meta.get("title") or doc.get("title") or self._doc_title
                self._doc_author = meta.get("author") or self._doc_author
            except Exception as e:
                logger.debug(f"Could not read document metadata: {e}")

    def _load_data(self) -> None:
        """Load sections, registry mappings, and text content."""
        raw_sections: list[dict[str, Any]] = []
        if self.sections_path.exists():
            raw_sections = json.loads(self.sections_path.read_text(encoding="utf-8"))

        registry_map: dict[str, dict[str, Any]] = {}
        registry_by_idx: dict[int, dict[str, Any]] = {}
        registry_by_key: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
        if self.registry_path.exists():
            reg_list = json.loads(self.registry_path.read_text(encoding="utf-8"))
            for r in reg_list:
                sec_id = r.get("section_id")
                if sec_id:
                    registry_map[sec_id] = r
                if "index" in r:
                    registry_by_idx[int(r["index"])] = r
                registry_by_key[(r.get("title"), r.get("page"), r.get("end_page"))] = r

        for idx, s in enumerate(raw_sections):
            clean = re.sub(r"[^\w\s-]", "", s.get("title", "").lower())
            slug = re.sub(r"[-\s]+", "_", clean)[:30].strip("_")
            default_id = f"sec_{idx + 1:04d}_{slug}"

            reg_hit = (
                registry_map.get(s.get("section_id", ""))
                or registry_by_idx.get(idx)
                or registry_by_key.get((s.get("title"), s.get("page"), s.get("end_page")))
            )
            sec_id = s.get("section_id") or (reg_hit.get("section_id") if reg_hit else None) or default_id

            reg_info = registry_map.get(sec_id) or reg_hit or {}
            chapter_title = (
                reg_info.get("chapter_title")
                or s.get("parent_title")
                or s.get("chapter_title")
                or s.get("title", "")
            )
            hierarchy_path = reg_info.get("hierarchy_path", [chapter_title, s.get("title", "")])

            page_start = s.get("page", 1)
            page_end = s.get("end_page", page_start)
            pages_list = list(range(page_start, page_end + 1)) if page_end >= page_start else [page_start]

            text = s.get("text", "")
            char_count = len(text)
            word_count = len(text.split())

            entry = {
                "section_id": sec_id,
                "title": s.get("title", ""),
                "chapter_title": chapter_title,
                "page": page_start,
                "end_page": page_end,
                "pages": pages_list,
                "text": text,
                "char_count": char_count,
                "word_count": word_count,
                "hierarchy_path": hierarchy_path,
                "source": s.get("source", "native"),
            }
            entry["citation"] = self.format_citation(entry)

            self._sections.append(entry)
            self._by_id[sec_id] = entry
            if default_id != sec_id and default_id not in self._by_id:
                self._by_id[default_id] = entry

            title_norm = s.get("title", "").strip().lower()
            if title_norm not in self._by_title:
                self._by_title[title_norm] = []
            self._by_title[title_norm].append(entry)

        logger.info(f"SectionFetcher indexed {len(self._sections)} sections.")

    def format_citation(self, entry: dict[str, Any]) -> str:
        """
        Generate a standardized academic citation string.
        Example:
        'Dive into Deep Learning (Zhang et al.), Chapter: Linear Neural Networks,
         Section: Linear Regression, pp. 85-92'
        """
        ch = entry.get("chapter_title") or "Chapter"
        sec = entry.get("title") or "Section"
        p_start = entry.get("page", 1)
        p_end = entry.get("end_page", p_start)

        if p_end and p_end > p_start:
            pages_str = f"pp. {p_start}-{p_end}"
        else:
            pages_str = f"p. {p_start}"

        return f"{self._doc_title}, Chapter: {ch}, Section: {sec}, {pages_str}"

    def fetch_section(self, section_id_or_result: Any) -> FetchedSection:
        """
        Retrieve complete section content and metadata.
        Accepts either a section ID string or a PredictionResult object.
        """
        if hasattr(section_id_or_result, "section_id"):
            sec_id = getattr(section_id_or_result, "section_id")
        else:
            sec_id = str(section_id_or_result)

        if sec_id not in self._by_id:
            raise KeyError(
                f"Section ID '{sec_id}' not found in indexed sections. "
                f"Available IDs: {len(self._by_id)}"
            )

        data = self._by_id[sec_id]
        return FetchedSection(
            section_id=data["section_id"],
            section_title=data["title"],
            chapter_title=data["chapter_title"],
            page=data["page"],
            end_page=data["end_page"],
            pages=data["pages"],
            text=data["text"],
            char_count=data["char_count"],
            word_count=data["word_count"],
            hierarchy_path=data["hierarchy_path"],
            citation=data["citation"],
            source=data["source"],
        )

    def fetch_by_title(
        self, title: str, chapter_title: Optional[str] = None
    ) -> Optional[FetchedSection]:
        """Fetch section by exact or normalized title."""
        title_norm = title.strip().lower()
        candidates = self._by_title.get(title_norm, [])

        if not candidates:
            return None

        if chapter_title and len(candidates) > 1:
            ch_norm = chapter_title.strip().lower()
            for c in candidates:
                if c.get("chapter_title", "").strip().lower() == ch_norm:
                    return self.fetch_section(c["section_id"])

        return self.fetch_section(candidates[0]["section_id"])

    def search(self, query: str, top_k: int = 5) -> list[FetchedSection]:
        """
        Search sections by lexical token overlap in title and text.
        """
        tokens = set(re.findall(r"\w+", query.lower()))
        scores: list[tuple[float, str]] = []

        for s in self._sections:
            title_tokens = set(re.findall(r"\w+", s["title"].lower()))
            ch_tokens = set(re.findall(r"\w+", s["chapter_title"].lower()))
            text_tokens = set(re.findall(r"\w+", s["text"][:1000].lower()))

            score = (
                len(tokens & title_tokens) * 3.0
                + len(tokens & ch_tokens) * 2.0
                + len(tokens & text_tokens) * 0.5
            )
            if score > 0:
                scores.append((score, s["section_id"]))

        scores.sort(key=lambda x: x[0], reverse=True)
        return [self.fetch_section(sec_id) for _, sec_id in scores[:top_k]]

    def list_sections(self) -> list[dict[str, Any]]:
        """Return shallow summary of all indexed sections."""
        return [
            {
                "section_id": s["section_id"],
                "title": s["title"],
                "chapter_title": s["chapter_title"],
                "page": s["page"],
                "end_page": s["end_page"],
                "char_count": s["char_count"],
            }
            for s in self._sections
        ]

    def __len__(self) -> int:
        return len(self._sections)

    def __getitem__(self, section_id: str) -> FetchedSection:
        return self.fetch_section(section_id)
