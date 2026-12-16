"""
evaluation/runner.py
────────────────────
Reproducible evaluation runner comparing Traditional Flat-Chunk RAG (`FAISSChunkIndex`)
against STAIR Hybrid Structural Retrieval (`HybridSectionRetriever`) + Grounded Answer
faithfulness proxies.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pypdf

from rag.chunking import TextChunker
from rag.embeddings import EmbeddingEngine
from rag.indexing import FAISSChunkIndex
from stair.generation.answer import GroundedAnswerGenerator
from stair.pdf.extractor import PageContent
from stair.retrieval.hybrid import HybridSectionRetriever


def evaluate_stair_vs_flat_rag(
    questions_path: str | Path = "data/datasets/v5/stair_v5_test.json",
    pdf_path: str | Path = "data/raw/dive_into_deep_learning.pdf",
    output_path: str | Path = "results/stair_vs_rag_eval.json",
    max_questions: int | None = None,
) -> dict[str, Any]:
    questions = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    if max_questions is not None:
        questions = questions[:max_questions]

    embedder = EmbeddingEngine(allow_download=False)
    hybrid = HybridSectionRetriever(embedder=embedder)
    generator = GroundedAnswerGenerator(use_ollama=False)

    reader = pypdf.PdfReader(str(pdf_path))
    pages = [
        PageContent(page_number=i + 1, text=(p.extract_text() or "").strip())
        for i, p in enumerate(reader.pages)
    ]
    chunks = TextChunker(chunk_size=512, chunk_overlap=64, min_chunk_words=20).chunk_pages(pages)
    flat_index = FAISSChunkIndex(embedder=embedder)
    flat_index.build(chunks)

    rag_page_hit_1 = 0
    rag_page_hit_5 = 0
    rag_faith_scores: list[float] = []
    rag_latencies_ms: list[float] = []

    stair_sec_hit_1 = 0
    stair_sec_hit_5 = 0
    stair_sec_hit_20 = 0
    stair_page_hit_1 = 0
    stair_faith_scores: list[float] = []
    stair_latencies_ms: list[float] = []

    for q in questions:
        query = q["question"]
        gold_sid = q["gold_section_id"]
        gold_pages = set(q.get("source_pages", []))

        # 1. Flat-Chunk RAG
        t0 = time.perf_counter()
        rag_hits = flat_index.search(query, top_k=5)
        rag_latencies_ms.append((time.perf_counter() - t0) * 1000)

        if rag_hits:
            p0 = set(range(rag_hits[0].start_page, rag_hits[0].end_page + 1))
            if gold_pages & p0:
                rag_page_hit_1 += 1
            if any(gold_pages & set(range(h.start_page, h.end_page + 1)) for h in rag_hits):
                rag_page_hit_5 += 1
            ans_rag = generator.generate(
                question=query,
                context=rag_hits[0].text,
                section_title=f"Chunk {rag_hits[0].chunk_id}",
                page=rag_hits[0].start_page,
                end_page=rag_hits[0].end_page,
            )
            rag_faith_scores.append(ans_rag.faithfulness_proxy)

        # 2. STAIR Hybrid Structural Retriever
        t1 = time.perf_counter()
        stair_hits = hybrid.search(query, top_k=20)
        stair_latencies_ms.append((time.perf_counter() - t1) * 1000)

        ids = [h.section_id for h in stair_hits]
        if ids and ids[0] == gold_sid:
            stair_sec_hit_1 += 1
        if gold_sid in ids[:5]:
            stair_sec_hit_5 += 1
        if gold_sid in ids[:20]:
            stair_sec_hit_20 += 1

        if stair_hits:
            top = stair_hits[0]
            if gold_pages & set(range(top.page, top.end_page + 1)):
                stair_page_hit_1 += 1
            sec_text = hybrid.by_id[top.section_id]["text"]
            ans_stair = generator.generate(
                question=query,
                context=sec_text,
                section_title=top.title,
                chapter_title=top.chapter_title,
                page=top.page,
                end_page=top.end_page,
                section_id=top.section_id,
            )
            stair_faith_scores.append(ans_stair.faithfulness_proxy)

    n = max(1, len(questions))
    report = {
        "total_questions": len(questions),
        "embedding_backend": embedder.backend_name,
        "vector_index_backend": flat_index.backend_name,
        "flat_rag": {
            "total_chunks": len(chunks),
            "page_hit_at_1_pct": round(rag_page_hit_1 / n * 100, 2),
            "page_hit_at_5_pct": round(rag_page_hit_5 / n * 100, 2),
            "mean_faithfulness_proxy": round(sum(rag_faith_scores) / max(1, len(rag_faith_scores)), 4),
            "mean_latency_ms": round(sum(rag_latencies_ms) / n, 2),
        },
        "stair_hybrid": {
            "section_top1_pct": round(stair_sec_hit_1 / n * 100, 2),
            "section_top5_pct": round(stair_sec_hit_5 / n * 100, 2),
            "section_top20_pct": round(stair_sec_hit_20 / n * 100, 2),
            "page_hit_at_1_pct": round(stair_page_hit_1 / n * 100, 2),
            "mean_faithfulness_proxy": round(sum(stair_faith_scores) / max(1, len(stair_faith_scores)), 4),
            "mean_latency_ms": round(sum(stair_latencies_ms) / n, 2),
        },
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_stair_vs_flat_rag(), indent=2))
