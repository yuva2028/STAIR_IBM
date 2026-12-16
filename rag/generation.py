"""
rag/generation.py
─────────────────
Grounded answer generation for Traditional Flat-Chunk RAG.

Wraps `stair.generation.answer.GroundedAnswerGenerator` so callers using
either `rag.generation` or `stair.generation.answer` share a single Ollama +
extractive grounding implementation with page citations.
"""

from __future__ import annotations

from stair.generation.answer import (
    GroundedAnswer,
    GroundedAnswerGenerator,
    compute_faithfulness_proxy,
)


class RAGAnswerGenerator(GroundedAnswerGenerator):
    """Traditional chunk-RAG answer generator backed by GroundedAnswerGenerator."""

    def answer_from_hits(self, question: str, hits: list) -> GroundedAnswer:
        if not hits:
            return GroundedAnswer(
                question=question,
                answer="No supporting chunks were retrieved from the vector index.",
                citation="No source chunk retrieved",
                source_section_id=None,
                source_title="None",
                generation_mode="empty",
                faithfulness_proxy=0.0,
            )
        top = hits[0]
        context = "\n\n".join(getattr(h, "text", "") for h in hits[:2] if getattr(h, "text", ""))
        start_pg = int(getattr(top, "start_page", 1) or 1)
        end_pg = int(getattr(top, "end_page", start_pg) or start_pg)
        return self.generate(
            question=question,
            context=context,
            section_title=f"Retrieved Chunk (pp. {start_pg}–{end_pg})"
            if end_pg > start_pg
            else f"Retrieved Chunk (p. {start_pg})",
            chapter_title="Flat 512w Vector Index",
            page=start_pg,
            end_page=end_pg,
            section_id=getattr(top, "chunk_id", None),
        )


__all__ = [
    "GroundedAnswer",
    "GroundedAnswerGenerator",
    "RAGAnswerGenerator",
    "compute_faithfulness_proxy",
]
