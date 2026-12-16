"""
stair/retrieval/hybrid.py
─────────────────────────
BM25 + Dense Hybrid Section Retriever using Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from rag.embeddings import EmbeddingEngine


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class HybridCandidate:
    section_id: str
    alias: str
    title: str
    parent_title: Optional[str]
    chapter_title: str
    hierarchy_path: list[str]
    page: int
    end_page: int
    bm25_score: float
    dense_score: float
    rrf_score: float
    rank: int
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HybridSectionRetriever:
    """Combines lexical BM25Okapi and dense cosine similarity via Reciprocal Rank Fusion."""

    def __init__(
        self,
        sections: Optional[list[dict[str, Any]]] = None,
        reconstructed_path: str | Path = "data/processed/sections_reconstructed_v4.json",
        fallback_sections_path: str | Path = "data/processed/sections.json",
        registry_path: str | Path = "data/datasets/section_registry.json",
        alias_map_path: str | Path = "data/datasets/section_alias_map.json",
        embedder: Optional[EmbeddingEngine] = None,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        rrf_k: int = 60,
    ) -> None:
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rrf_k = rrf_k
        self.embedder = embedder or EmbeddingEngine()

        self.sections: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.id_to_alias: dict[str, str] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._dense_matrix: np.ndarray = np.zeros((0, self.embedder.dim), dtype=np.float32)

        if sections is not None:
            self._index_records(sections)
        else:
            self._load_and_index(
                Path(reconstructed_path),
                Path(fallback_sections_path),
                Path(registry_path),
                Path(alias_map_path),
            )

    def _load_and_index(
        self,
        recon_p: Path,
        fallback_p: Path,
        reg_p: Path,
        alias_p: Path,
    ) -> None:
        if alias_p.exists():
            amap = json.loads(alias_p.read_text(encoding="utf-8"))
            self.id_to_alias = amap.get("id_to_alias") or {
                v: k for k, v in amap.get("alias_to_id", {}).items()
            }

        records: list[dict[str, Any]] = []
        if recon_p.exists():
            for rec in json.loads(recon_p.read_text(encoding="utf-8")):
                sid = rec["section_id"]
                records.append({
                    "section_id": sid,
                    "alias": self.id_to_alias.get(sid, ""),
                    "title": rec.get("title", ""),
                    "parent_title": rec.get("parent_title"),
                    "chapter_title": rec.get("chapter_title", ""),
                    "hierarchy_path": rec.get("hierarchy_path", []),
                    "page": int(rec.get("page", 1)),
                    "end_page": int(rec.get("end_page", rec.get("page", 1))),
                    "text": rec.get("normalized_text") or rec.get("reconstructed_text") or "",
                })
        elif fallback_p.exists():
            raw_list = json.loads(fallback_p.read_text(encoding="utf-8"))
            reg_list = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else []
            reg_by_idx = {r.get("index", i): r for i, r in enumerate(reg_list)}
            for idx, rec in enumerate(raw_list):
                reg = reg_by_idx.get(idx, {})
                sid = reg.get("section_id") or rec.get("section_id") or f"sec_{idx + 1:04d}"
                records.append({
                    "section_id": sid,
                    "alias": self.id_to_alias.get(sid, ""),
                    "title": rec.get("title", ""),
                    "parent_title": rec.get("parent_title"),
                    "chapter_title": reg.get("chapter_title") or rec.get("parent_title") or "",
                    "hierarchy_path": reg.get("hierarchy_path", []),
                    "page": int(rec.get("page", 1)),
                    "end_page": int(rec.get("end_page", rec.get("page", 1))),
                    "text": rec.get("text", ""),
                })

        self._index_records(records)

    def _index_records(self, records: list[dict[str, Any]]) -> None:
        self.sections = list(records)
        self.by_id = {s["section_id"]: s for s in self.sections}
        if not self.sections:
            return

        docs_tokens: list[list[str]] = []
        dense_docs: list[str] = []
        for s in self.sections:
            path_str = " > ".join(s.get("hierarchy_path") or [s.get("chapter_title", ""), s.get("title", "")])
            weighted = " ".join([
                s["title"], s["title"], s["title"],
                s.get("parent_title") or "",
                s.get("chapter_title", ""), s.get("chapter_title", ""),
                path_str,
                s.get("text", "")[:1600],
            ])
            docs_tokens.append(_tok(weighted))
            dense_docs.append(f"{s['title']} ({path_str}): {s.get('text', '')[:900]}")

        self._bm25 = BM25Okapi(docs_tokens)
        self._dense_matrix = self.embedder.encode(dense_docs)

    def search(
        self,
        query: str,
        top_k: int = 20,
        ensure_section_id: Optional[str] = None,
    ) -> list[HybridCandidate]:
        if not self.sections or self._bm25 is None:
            return []

        n = len(self.sections)
        bm25_scores = self._bm25.get_scores(_tok(query))
        q_vec = self.embedder.encode_query(query)
        dense_scores = (self._dense_matrix @ q_vec).astype(float)

        bm25_order = sorted(range(n), key=lambda i: float(bm25_scores[i]), reverse=True)
        dense_order = sorted(range(n), key=lambda i: float(dense_scores[i]), reverse=True)

        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}
        dense_rank = {idx: r + 1 for r, idx in enumerate(dense_order)}

        rrf_scores = [
            (self.bm25_weight / (self.rrf_k + bm25_rank[i]))
            + (self.dense_weight / (self.rrf_k + dense_rank[i]))
            for i in range(n)
        ]

        selected = sorted(range(n), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        if ensure_section_id and ensure_section_id in self.by_id:
            gold_idx = next(
                (i for i, s in enumerate(self.sections) if s["section_id"] == ensure_section_id),
                None,
            )
            if gold_idx is not None and gold_idx not in selected:
                selected = selected[: max(0, top_k - 1)] + [gold_idx]

        out: list[HybridCandidate] = []
        for rank_num, idx in enumerate(selected, start=1):
            s = self.sections[idx]
            snip = re.sub(r"\s+", " ", s.get("text", "")[:180]).strip()
            out.append(
                HybridCandidate(
                    section_id=s["section_id"],
                    alias=s.get("alias", ""),
                    title=s.get("title", ""),
                    parent_title=s.get("parent_title"),
                    chapter_title=s.get("chapter_title", ""),
                    hierarchy_path=s.get("hierarchy_path", []),
                    page=int(s.get("page", 1)),
                    end_page=int(s.get("end_page", s.get("page", 1))),
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    dense_score=round(float(dense_scores[idx]), 4),
                    rrf_score=round(float(rrf_scores[idx]), 6),
                    rank=rank_num,
                    snippet=snip,
                )
            )
        return out
