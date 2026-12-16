"""
scripts/benchmark_retrieval_baselines.py
──────────────────────────────────────
Reproducible local ablation comparing:
1. Flat 512-word Chunking (rag.chunking.TextChunker + BM25) — Page Hit@1 / Hit@5
2. V3 Uncleaned Sections (data/processed/sections.json + BM25) — Section Top-1 / Top-20
3. V4 Reconstructed Sections (data/processed/sections_reconstructed_v4.json + BM25Shortlister) — Section Top-1 / Top-20

Saves verified metrics to `results/local_ablation_v4.json`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pypdf
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.chunking import TextChunker  # noqa: E402
from src.stair.shortlist import BM25Shortlister  # noqa: E402
from stair.pdf.extractor import PageContent  # noqa: E402


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def eval_flat_chunk_bm25(
    questions: list[dict[str, Any]],
    pdf_path: str | Path = "data/raw/dive_into_deep_learning.pdf",
) -> dict[str, Any]:
    reader = pypdf.PdfReader(str(pdf_path))
    pages = [
        PageContent(page_number=i + 1, text=(p.extract_text() or "").strip())
        for i, p in enumerate(reader.pages)
    ]
    chunker = TextChunker(chunk_size=512, chunk_overlap=64, min_chunk_words=20)
    chunks = chunker.chunk_pages(pages)
    bm25 = BM25Okapi([_tok(c.text) for c in chunks])

    page_hit_1 = 0
    page_hit_5 = 0
    page_hit_20 = 0
    multi_section_ambiguous = 0

    reg = json.loads((ROOT / "data/datasets/section_registry.json").read_text(encoding="utf-8"))
    pages_with_multiple_sections = set()
    page_counts: dict[int, int] = {}
    for r in reg:
        for p in range(r["page"], r["end_page"] + 1):
            page_counts[p] = page_counts.get(p, 0) + 1
    for p, cnt in page_counts.items():
        if cnt > 1:
            pages_with_multiple_sections.add(p)

    for q in questions:
        gold_pages = set(q.get("source_pages", []))
        scores = bm25.get_scores(_tok(q["question"]))
        top_idx = sorted(range(len(chunks)), key=lambda i: float(scores[i]), reverse=True)[:20]

        def _overlaps(idx: int) -> bool:
            c = chunks[idx]
            return bool(gold_pages & set(range(c.start_page, c.end_page + 1)))

        if top_idx and _overlaps(top_idx[0]):
            page_hit_1 += 1
            c0 = chunks[top_idx[0]]
            if set(range(c0.start_page, c0.end_page + 1)) & pages_with_multiple_sections:
                multi_section_ambiguous += 1
        if any(_overlaps(i) for i in top_idx[:5]):
            page_hit_5 += 1
        if any(_overlaps(i) for i in top_idx[:20]):
            page_hit_20 += 1

    n = max(1, len(questions))
    return {
        "total_chunks": len(chunks),
        "page_hit_at_1_pct": round(page_hit_1 / n * 100, 2),
        "page_hit_at_5_pct": round(page_hit_5 / n * 100, 2),
        "page_hit_at_20_pct": round(page_hit_20 / n * 100, 2),
        "top1_hits_on_multi_section_pages": multi_section_ambiguous,
    }


def eval_section_shortlist(
    questions: list[dict[str, Any]],
    shortlister: BM25Shortlister,
) -> dict[str, Any]:
    top1 = 0
    top5 = 0
    top20 = 0
    for q in questions:
        gold = q["gold_section_id"]
        ids = [c.section_id for c in shortlister.shortlist(q["question"], top_k=20)]
        if ids and ids[0] == gold:
            top1 += 1
        if gold in ids[:5]:
            top5 += 1
        if gold in ids[:20]:
            top20 += 1
    n = max(1, len(questions))
    return {
        "section_top1_pct": round(top1 / n * 100, 2),
        "section_top5_pct": round(top5 / n * 100, 2),
        "section_top20_pct": round(top20 / n * 100, 2),
        "top1_count": top1,
        "top20_count": top20,
        "total_questions": len(questions),
    }


def main() -> None:
    v3_test = json.loads((ROOT / "data/datasets/stair_test.json").read_text(encoding="utf-8"))
    v4_test = json.loads((ROOT / "data/datasets/v4/stair_v4_test.json").read_text(encoding="utf-8"))

    # Raw V3 sections BM25 (force fallback_sections_path only by pointing recon_path to nonexistent)
    raw_bm25 = BM25Shortlister(reconstructed_path="data/processed/_nonexistent.json")
    # V4 Reconstructed sections BM25
    v4_bm25 = BM25Shortlister()

    report = {
        "v3_test_111": {
            "flat_chunk_512w": eval_flat_chunk_bm25(v3_test),
            "v3_raw_sections_bm25": eval_section_shortlist(v3_test, raw_bm25),
            "v4_reconstructed_bm25": eval_section_shortlist(v3_test, v4_bm25),
        },
        "v4_test_496": {
            "flat_chunk_512w": eval_flat_chunk_bm25(v4_test),
            "v3_raw_sections_bm25": eval_section_shortlist(v4_test, raw_bm25),
            "v4_reconstructed_bm25": eval_section_shortlist(v4_test, v4_bm25),
        },
    }

    out_p = ROOT / "results/local_ablation_v4.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
