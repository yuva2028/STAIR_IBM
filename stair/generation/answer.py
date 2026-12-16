"""
stair/generation/answer.py
──────────────────────────
Grounded answer synthesis with explicit section & page citations.

Supports local Ollama inference when explicitly enabled and running, and
provides deterministic extractive grounding strictly from retrieved context
so answers never fabricate unsupported textbook claims.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass
class GroundedAnswer:
    question: str
    answer: str
    citation: str
    source_section_id: Optional[str]
    source_title: str
    generation_mode: str
    faithfulness_proxy: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_faithfulness_proxy(answer: str, context: str) -> float:
    """
    Compute fraction of content tokens (>=4 chars) in `answer` that appear
    verbatim in the retrieved `context` (1.0 = fully grounded).
    """
    ans_toks = [t for t in re.findall(r"[a-z0-9]+", answer.lower()) if len(t) >= 4]
    if not ans_toks:
        return 0.0
    ctx_set = set(re.findall(r"[a-z0-9]+", context.lower()))
    supported = sum(1 for t in ans_toks if t in ctx_set)
    return round(supported / len(ans_toks), 4)


class GroundedAnswerGenerator:
    """Synthesizes answers strictly constrained to retrieved textbook text."""

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model_name: str = "qwen2.5:0.5b",
        use_ollama: bool = False,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.model_name = model_name
        self.use_ollama = use_ollama

    def generate(
        self,
        question: str,
        context: str,
        section_title: str,
        chapter_title: str = "",
        page: int = 1,
        end_page: int = 1,
        section_id: Optional[str] = None,
    ) -> GroundedAnswer:
        page_label = f"pp. {page}–{end_page}" if end_page > page else f"p. {page}"
        citation = (
            f"{chapter_title} › {section_title} ({page_label})"
            if chapter_title and chapter_title != section_title
            else f"{section_title} ({page_label})"
        )

        if self.use_ollama and context.strip():
            ollama_ans = self._try_ollama(question, context, citation)
            if ollama_ans:
                return GroundedAnswer(
                    question=question,
                    answer=ollama_ans,
                    citation=citation,
                    source_section_id=section_id,
                    source_title=section_title,
                    generation_mode=f"ollama:{self.model_name}",
                    faithfulness_proxy=compute_faithfulness_proxy(ollama_ans, context),
                )

        extracted = self._extractive_grounded_summary(question, context)
        return GroundedAnswer(
            question=question,
            answer=extracted,
            citation=citation,
            source_section_id=section_id,
            source_title=section_title,
            generation_mode="extractive-grounded",
            faithfulness_proxy=compute_faithfulness_proxy(extracted, context),
        )

    def _try_ollama(self, question: str, context: str, citation: str) -> Optional[str]:
        prompt = (
            "Answer the question strictly using ONLY the textbook context below. "
            "Do not add outside facts.\n\n"
            f"Context ({citation}):\n{context[:2500]}\n\n"
            f"Question: {question}\nAnswer:"
        )
        body = json.dumps({
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = str(data.get("response", "")).strip()
                return txt or None
        except Exception:
            return None

    @staticmethod
    def _extractive_grounded_summary(question: str, context: str) -> str:
        clean = re.sub(r"\s+", " ", context).strip()
        if not clean:
            return "No supporting textbook content was found for this section."

        q_toks = {
            t for t in re.findall(r"[a-z0-9]+", question.lower())
            if len(t) >= 3 and t not in {"what", "how", "why", "the", "and", "for", "with"}
        }
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.split()) >= 5]
        if not sents:
            return clean[:360]

        scored: list[tuple[int, int, str]] = []
        for idx, sent in enumerate(sents):
            s_toks = set(re.findall(r"[a-z0-9]+", sent.lower()))
            overlap = len(q_toks & s_toks)
            scored.append((overlap, -idx, sent))

        scored.sort(reverse=True)
        top_sents = [s for _, _, s in scored[:2]]
        return " ".join(top_sents)
