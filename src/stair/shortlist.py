"""
src/stair/shortlist.py
──────────────────────
Fast BM25 + Hybrid RRF Structural Shortlist Retrievers for STAIR V4 / V5.

Narrows 777 leaf sections down to Top-K candidates (default 20), reducing
Qwen2.5 prompt length from ~10,000 tokens (full ToC) to ~700-1,500 tokens,
and supports rank-aware + parent-disambiguated V5 prompting.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from src.stair.train import SYSTEM_PROMPT
from stair.retrieval.hybrid import HybridCandidate, HybridSectionRetriever


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class ShortlistCandidate:
    section_id: str
    alias: str
    title: str
    chapter_title: str
    hierarchy_path: list[str]
    page: int
    end_page: int
    bm25_score: float
    snippet: str
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rank: int = 0
    parent_title: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BM25Shortlister:
    """Indexes leaf textbook sections with BM25Okapi for fast Top-K candidate selection."""

    def __init__(
        self,
        reconstructed_path: str | Path = "data/processed/sections_reconstructed_v4.json",
        fallback_sections_path: str | Path = "data/processed/sections.json",
        registry_path: str | Path = "data/datasets/section_registry.json",
        alias_map_path: str | Path = "data/datasets/section_alias_map.json",
    ) -> None:
        self.sections: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.id_to_alias: dict[str, str] = {}
        self._bm25 = None

        self._load(
            Path(reconstructed_path),
            Path(fallback_sections_path),
            Path(registry_path),
            Path(alias_map_path),
        )

    def _load(
        self,
        recon_p: Path,
        fallback_p: Path,
        reg_p: Path,
        alias_p: Path,
    ) -> None:
        if alias_p.exists():
            alias_data = json.loads(alias_p.read_text(encoding="utf-8"))
            self.id_to_alias = alias_data.get("id_to_alias") or {
                v: k for k, v in alias_data.get("alias_to_id", {}).items()
            }

        if recon_p.exists():
            raw_list = json.loads(recon_p.read_text(encoding="utf-8"))
            for rec in raw_list:
                sid = rec["section_id"]
                text = rec.get("normalized_text") or rec.get("reconstructed_text") or ""
                entry = {
                    "section_id": sid,
                    "alias": self.id_to_alias.get(sid, ""),
                    "title": rec.get("title", ""),
                    "parent_title": rec.get("parent_title"),
                    "chapter_title": rec.get("chapter_title", ""),
                    "hierarchy_path": rec.get("hierarchy_path", []),
                    "page": int(rec.get("page", 1)),
                    "end_page": int(rec.get("end_page", rec.get("page", 1))),
                    "text": text,
                }
                self.sections.append(entry)
                self.by_id[sid] = entry
        elif fallback_p.exists():
            raw_list = json.loads(fallback_p.read_text(encoding="utf-8"))
            reg_list = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else []
            reg_by_idx = {r.get("index", i): r for i, r in enumerate(reg_list)}
            for idx, rec in enumerate(raw_list):
                reg = reg_by_idx.get(idx, {})
                sid = reg.get("section_id") or rec.get("section_id") or f"sec_{idx + 1:04d}"
                entry = {
                    "section_id": sid,
                    "alias": self.id_to_alias.get(sid, ""),
                    "title": rec.get("title", ""),
                    "parent_title": rec.get("parent_title"),
                    "chapter_title": reg.get("chapter_title") or rec.get("parent_title") or "",
                    "hierarchy_path": reg.get("hierarchy_path", []),
                    "page": int(rec.get("page", 1)),
                    "end_page": int(rec.get("end_page", rec.get("page", 1))),
                    "text": rec.get("text", ""),
                }
                self.sections.append(entry)
                self.by_id[sid] = entry

        if self.sections:
            from rank_bm25 import BM25Okapi

            corpus_tokens = []
            for s in self.sections:
                weighted_doc = " ".join([
                    s["title"], s["title"], s["title"],
                    s.get("parent_title") or "",
                    s["chapter_title"], s["chapter_title"],
                    " ".join(s["hierarchy_path"]),
                    s["text"][:1600],
                ])
                corpus_tokens.append(_tokenize(weighted_doc))
            self._bm25 = BM25Okapi(corpus_tokens)

    def shortlist(
        self,
        question: str,
        top_k: int = 20,
        ensure_section_id: Optional[str] = None,
    ) -> list[ShortlistCandidate]:
        """Return Top-K candidate leaf sections ranked by BM25 score."""
        if not self.sections or self._bm25 is None:
            return []

        q_tokens = _tokenize(question)
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(
            range(len(self.sections)), key=lambda i: float(scores[i]), reverse=True
        )

        selected = ranked_indices[:top_k]
        if ensure_section_id and ensure_section_id in self.by_id:
            gold_idx = next(
                (i for i, s in enumerate(self.sections) if s["section_id"] == ensure_section_id),
                None,
            )
            if gold_idx is not None and gold_idx not in selected:
                selected = selected[: max(0, top_k - 1)] + [gold_idx]

        candidates: list[ShortlistCandidate] = []
        for rank_num, idx in enumerate(selected, start=1):
            s = self.sections[idx]
            clean_snip = re.sub(r"\s+", " ", s["text"][:180]).strip()
            candidates.append(
                ShortlistCandidate(
                    section_id=s["section_id"],
                    alias=s["alias"],
                    title=s["title"],
                    parent_title=s.get("parent_title"),
                    chapter_title=s["chapter_title"],
                    hierarchy_path=s["hierarchy_path"],
                    page=s["page"],
                    end_page=s["end_page"],
                    bm25_score=round(float(scores[idx]), 4),
                    rank=rank_num,
                    snippet=clean_snip,
                )
            )
        return candidates

    @staticmethod
    def format_shortlist_prompt(
        question: str,
        candidates: list[ShortlistCandidate],
        target_alias: Optional[str] = None,
        include_rank_scores: bool = False,
    ) -> str:
        """
        Format compact Top-K structural shortlist into Qwen2.5 ChatML prompt.
        When `include_rank_scores=True` (V5), exposes candidate rank and retrieval
        scores so the reranker knows #1 priors and parent hierarchy.
        """
        lines = []
        for idx, c in enumerate(candidates, start=1):
            path_str = " > ".join(c.hierarchy_path) if c.hierarchy_path else c.chapter_title
            page_str = f"p.{c.page}" if c.page == c.end_page else f"pp.{c.page}-{c.end_page}"
            rank_num = c.rank if c.rank > 0 else idx
            if include_rank_scores:
                score_info = (
                    f"rank:#{rank_num} rrf:{c.rrf_score:.4f} bm25:{c.bm25_score:.1f}"
                    if c.rrf_score > 0
                    else f"rank:#{rank_num} bm25:{c.bm25_score:.1f}"
                )
                lines.append(
                    f"#{rank_num} [{c.alias}] {c.title} ({path_str}, {page_str} | {score_info}) — {c.snippet}"
                )
            else:
                lines.append(
                    f"[{c.alias}] {c.title} ({path_str}, {page_str}) — {c.snippet}"
                )
        candidate_block = "\n".join(lines)

        user_content = (
            f"Candidate Textbook Sections:\n{candidate_block}\n\n"
            f"User Question: {question}\n\n"
            f"Select the best matching candidate section and return ONLY its compact section alias.\n"
            f"Format your response as:\nTarget Section Alias: <alias>"
        )
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        if target_alias:
            prompt += f"Target Section Alias: {target_alias}<|im_end|>"
        return prompt


class HybridShortlister:
    """Rank-aware BM25 + Dense Reciprocal Rank Fusion (RRF) shortlister for STAIR V5."""

    def __init__(
        self,
        reconstructed_path: str | Path = "data/processed/sections_reconstructed_v4.json",
        fallback_sections_path: str | Path = "data/processed/sections.json",
        registry_path: str | Path = "data/datasets/section_registry.json",
        alias_map_path: str | Path = "data/datasets/section_alias_map.json",
        retriever: Optional[HybridSectionRetriever] = None,
    ) -> None:
        self.retriever = retriever or HybridSectionRetriever(
            reconstructed_path=reconstructed_path,
            fallback_sections_path=fallback_sections_path,
            registry_path=registry_path,
            alias_map_path=alias_map_path,
        )
        self.by_id = self.retriever.by_id
        self.id_to_alias = self.retriever.id_to_alias

    def shortlist(
        self,
        question: str,
        top_k: int = 20,
        ensure_section_id: Optional[str] = None,
    ) -> list[ShortlistCandidate]:
        hits: list[HybridCandidate] = self.retriever.search(
            question, top_k=top_k, ensure_section_id=ensure_section_id
        )
        return [
            ShortlistCandidate(
                section_id=h.section_id,
                alias=h.alias,
                title=h.title,
                parent_title=h.parent_title,
                chapter_title=h.chapter_title,
                hierarchy_path=h.hierarchy_path,
                page=h.page,
                end_page=h.end_page,
                bm25_score=h.bm25_score,
                dense_score=h.dense_score,
                rrf_score=h.rrf_score,
                rank=h.rank,
                snippet=h.snippet,
            )
            for h in hits
        ]

    @staticmethod
    def format_shortlist_prompt(
        question: str,
        candidates: list[ShortlistCandidate],
        target_alias: Optional[str] = None,
    ) -> str:
        return BM25Shortlister.format_shortlist_prompt(
            question=question,
            candidates=candidates,
            target_alias=target_alias,
            include_rank_scores=True,
        )
