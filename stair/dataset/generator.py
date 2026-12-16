"""
stair/dataset/generator.py
──────────────────────────
Milestone 3 (Tasks 2–5) — Grounded STAIR Dataset Generator & Splitter.

Responsibilities
────────────────
1. Generate textbook-grounded Q&A records across 5 categories:
   - factual (25)
   - conceptual (25)
   - definition (15)
   - comparison (15)
   - multi_section (20)
2. Support an optional local Ollama backend when a local model is already
   running; otherwise fall back cleanly to deterministic extractive grounding
   using verified textbook sentences (never fabricating facts or citations).
3. Enforce strict source traceability, deduplication, and near-duplicate
   filtering.
4. Perform section-aware stratified splitting (70% train / 10% validation /
   20% test) so no section or shared page span leaks across splits.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from stair.dataset.validator import SectionRecord


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_CATEGORY_QUOTAS: dict[str, int] = {
    "factual": 25,
    "conceptual": 25,
    "definition": 15,
    "comparison": 15,
    "multi_section": 20,
}

# Exact 70 / 10 / 20 split per category summing to (70, 10, 20) = 100
DEFAULT_SPLIT_QUOTAS: dict[str, dict[str, int]] = {
    "train": {
        "factual": 17,
        "conceptual": 18,
        "definition": 10,
        "comparison": 11,
        "multi_section": 14,
    },
    "validation": {
        "factual": 3,
        "conceptual": 2,
        "definition": 2,
        "comparison": 1,
        "multi_section": 2,
    },
    "test": {
        "factual": 5,
        "conceptual": 5,
        "definition": 3,
        "comparison": 3,
        "multi_section": 4,
    },
}

SKIP_CHAPTERS = {
    "Python Module Index",
    "Index",
    "Installation",
    "Preface",
    "Notation",
}

REQUIRED_RECORD_FIELDS = (
    "question_id",
    "question",
    "gold_answer",
    "gold_section_id",
    "gold_section_title",
    "chapter_title",
    "source_pages",
    "question_type",
    "supporting_context",
    "split",
)


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class DatasetRecord:
    """Single Q&A / query-to-section record conforming to Milestone 3 schema."""

    question_id: str
    question: str
    gold_answer: str
    gold_section_id: str
    gold_section_title: str
    chapter_title: str
    source_pages: list[int]
    question_type: str
    supporting_context: str
    split: str = ""
    # STAIR query-to-leaf-section & traceability metadata
    target_section_id: str = ""
    target_section_title: str = ""
    source_section_ids: list[str] = field(default_factory=list)
    hierarchy_path: list[str] = field(default_factory=list)
    generation_method: str = "extractive_grounded"

    def __post_init__(self) -> None:
        if not self.target_section_id:
            self.target_section_id = self.gold_section_id
        if not self.target_section_title:
            self.target_section_title = self.gold_section_title
        if not self.source_section_ids:
            self.source_section_ids = [self.gold_section_id]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "gold_answer": self.gold_answer,
            "gold_section_id": self.gold_section_id,
            "gold_section_title": self.gold_section_title,
            "chapter_title": self.chapter_title,
            "source_pages": self.source_pages,
            "question_type": self.question_type,
            "supporting_context": self.supporting_context,
            "split": self.split,
            "query": self.question,
            "target_section_id": self.target_section_id,
            "target_section_title": self.target_section_title,
            "source_section_ids": self.source_section_ids,
            "hierarchy_path": self.hierarchy_path,
            "generation_method": self.generation_method,
        }


# ---------------------------------------------------------------------------
# Ollama Availability Probe (no downloads, no paid APIs)
# ---------------------------------------------------------------------------


def detect_local_ollama(
    base_url: str = "http://localhost:11434",
    preferred_model: str = "qwen2.5:0.5b",
    timeout: float = 2.0,
) -> Optional[str]:
    """
    Check whether a local Ollama daemon is running with an already-pulled model.

    Never downloads models or calls external APIs. Returns the matched model
    name if available, else None.
    """
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        if not models:
            return None
        if preferred_model in models:
            return preferred_model
        # Match prefix (e.g., "qwen2.5:0.5b" vs "qwen2.5:latest")
        pref_base = preferred_model.split(":")[0]
        for m in models:
            if m.startswith(pref_base):
                return m
        return models[0]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Text & Sentence Cleaning Utilities
# ---------------------------------------------------------------------------

_BAD_START_RE = re.compile(
    r"^(And|But|So|Or|Yet|Nor|Moreover|However|Furthermore|Therefore|Thus|Hence|"
    r"Next|First|Second|Third|Finally|Instead|This|These|Those|That|It|They|"
    r"Such|Here|For example|In particular|In addition|Similarly|Conversely|"
    r"Note that|Recall that|As shown|Fig\.|Figure|Table|Section|Chapter|Equation|"
    r"Exercises|Summary|Discussions|Indeed|Specifically|Clearly|Obviously|"
    r"Fortunately|Unfortunately|Interestingly|Essentially|In fact)\b"
)

_META_BOOK_RE = re.compile(
    r"\b(this section|this chapter|this book|this notebook|the next section|"
    r"the previous section|this problem|above|below|exercises|we will see|we saw|"
    r"we have seen|as we will|let us|let's)\b",
    re.I,
)

_CODE_LINE_RE = re.compile(
    r"(^def |^class |^import |^from |return |@save|>>>|torch\.|np\.|mx\.|d2l\.|plt\.|tf\.)"
)

_DEF_RE = re.compile(
    r"\b(is defined as|defined as|refers to|is called|are called|known as|"
    r"is a technique|is a method|is an algorithm|is a framework|"
    r"is a function|is a process|is a model|is a type of|is a special case of|"
    r"is a set of|is a measure of|is a generalization of|is a variant of|"
    r"is the process of|is the ratio of|stands for|denotes|is equivalent to)\b",
    re.I,
)

_LONG_VALID_WORDS = {
    "backpropagation",
    "differentiation",
    "hyperparameters",
    "hyperparameter",
    "representations",
    "representation",
    "classifications",
    "classification",
    "implementations",
    "implementation",
    "transformations",
    "transformation",
    "generalizations",
    "generalization",
    "recommendations",
    "recommendation",
    "approximations",
    "approximation",
    "initializations",
    "initialization",
    "regularizations",
    "regularization",
    "characteristics",
    "characteristic",
    "dimensionality",
    "parallelization",
    "experimentation",
    "interpretability",
    "architectures",
    "independently",
    "distributions",
    "multiplicative",
    "computational",
    "probabilistic",
    "normalization",
    "autoencoders",
    "convolutional",
    "bidirectional",
    "optimization",
}

_CMP_RE = re.compile(
    r"\b(unlike|in contrast|whereas|compared to|compared with|rather than|"
    r"on the other hand|difference between|advantage over|better than|"
    r"faster than|instead of|similar to|as opposed to|trade-off|tradeoff|"
    r"outperforms|disadvantage|versus|larger than|smaller than|"
    r"higher than|lower than|more than|less than)\b|,\s+while\b",
    re.I,
)

_CON_RE = re.compile(
    r"\b(because|in order to|enables|allows us to|allows|prevents|reduces|"
    r"improves|helps|works by|depends on|requires|leads to|results in|"
    r"used to|designed to|is used for|is useful for|avoids|mitigates|"
    r"captures|addresses|serves as|so that|therefore|consequently|"
    r"ensures|guarantees|determines|controls|affects|influences|"
    r"thus|hence|crucial|essential|necessary)\b",
    re.I,
)


def extract_clean_sentences(text: str) -> list[str]:
    """
    Extract clean, self-contained English sentences from raw pypdf section text.

    Strictly filters out code snippets, headers, glued XeTeX tokens without
    spaces, math/bracket noise, and context-dependent sentence openings.
    """
    t = re.sub(r"\(continuedfrompreviouspage\)", " ", text, flags=re.I)
    t = re.sub(r"-\n([a-z])", r"\1", t)

    clean_lines: list[str] = []
    for raw_line in t.splitlines():
        ln = raw_line.strip()
        if not ln:
            continue
        if re.match(r"^\d+(\.\d+)*\s+", ln):
            continue
        if _CODE_LINE_RE.search(ln):
            continue
        clean_lines.append(ln)

    joined = re.sub(r"\s+", " ", " ".join(clean_lines)).strip()
    if not joined:
        return []

    raw_sents = re.split(r"(?<=[.!?])\s+", joined)
    results: list[str] = []
    for sent in raw_sents:
        words = sent.split()
        if not (9 <= len(words) <= 55):
            continue
        if not (sent[0].isupper() and sent.endswith(".")):
            continue
        if _BAD_START_RE.match(sent):
            continue
        if _META_BOOK_RE.search(sent):
            continue
        # Reject missing-space artifacts and math/code punctuation
        if re.search(
            r"[A-Za-z],[A-Za-z]|[a-z][A-Z]|\d+\.\d+\.\d+|\bIntwo[a-z]+", sent
        ):
            continue
        long_tokens = re.findall(r"[A-Za-z]{15,}", sent)
        if any(tok.lower() not in _LONG_VALID_WORDS for tok in long_tokens):
            continue
        if any(ch in sent for ch in ("=", "{", "}", "[", "]", "`", "\\", "/", "_", "|")):
            continue
        avg_wl = sum(len(w) for w in words) / len(words)
        if not (3.6 <= avg_wl <= 7.5):
            continue
        results.append(sent)

    return results


def _build_supporting_context(
    sec: SectionRecord,
    anchor_sentence: str,
    all_clean_sents: list[str],
    max_chars: int = 750,
) -> str:
    """
    Build a grounded `supporting_context` containing `anchor_sentence` verbatim
    plus up to 2 neighboring clean sentences from the same section.
    """
    if anchor_sentence not in all_clean_sents:
        return anchor_sentence
    idx = all_clean_sents.index(anchor_sentence)
    start = max(0, idx - 1)
    end = min(len(all_clean_sents), idx + 2)
    excerpt = " ".join(all_clean_sents[start:end])
    if len(excerpt) > max_chars and idx > start:
        excerpt = " ".join(all_clean_sents[idx:end])
    if len(excerpt) > max_chars:
        excerpt = anchor_sentence
    return excerpt


def _extract_topic_phrase(sentence: str, fallback: str) -> str:
    """Extract a concise, grammatical concept/subject phrase from a sentence."""
    # If sentence starts with an introductory adverbial clause before a comma, inspect main clause too
    candidates = [sentence]
    if "," in sentence:
        after_comma = sentence.split(",", 1)[1].strip()
        if len(after_comma.split()) >= 4:
            candidates.insert(0, after_comma)

    bad_starts = (
        "we", "they", "you", "one", "it", "this", "that", "these", "those",
        "there", "then", "whenever", "wherever", "rather", "while", "although",
        "after", "when", "since", "because", "if", "as", "in other",
        "on the other", "historically", "even", "only", "most", "some", "many",
    )

    for cand in candidates:
        m = re.match(
            r"^(?:a |an |the )?([A-Za-z][A-Za-z0-9 \-]{3,48}?)"
            r"\s+(?:is|are|can|will|may|might|uses|use|provides|provide|"
            r"represents|represent|requires|require|enables|enable|allows|"
            r"allow|helps|help|works|computes|produces|reduces|improves|"
            r"refers|denotes|means|depends|solves|learns|takes|has|have)\b",
            cand,
            re.I,
        )
        if m:
            phrase = m.group(1).strip(" ,.;:")
            low = phrase.lower()
            if (
                4 <= len(phrase) <= 48
                and not any(low == b or low.startswith(b + " ") for b in bad_starts)
            ):
                return phrase

    return fallback


def _extract_definition_term(sentence: str) -> Optional[str]:
    """Extract the defined term from a textbook definition sentence."""
    m = re.search(
        r"\b(?:is called|are called|known as)\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9 \-]{2,42}?)(?:[.,;]|$)",
        sentence,
        re.I,
    )
    if m:
        term = m.group(1).strip()
        if 3 <= len(term) <= 45:
            return term

    m = re.match(
        r"^(?:In\s+[^,]{3,30},\s+)?(?:a |an |the )?([A-Za-z][A-Za-z0-9 \-]{2,45}?)\s+"
        r"(?:often |usually |typically |more often )+"
        r"(?:is defined as|refers to|denotes|is a technique|is a method|is an algorithm|is a framework|is a function|is a model|is a measure of|is a generalization of|is a variant of)\b",
        sentence,
        re.I,
    )
    if not m:
        m = re.match(
            r"^(?:In\s+[^,]{3,30},\s+)?(?:a |an |the )?([A-Za-z][A-Za-z0-9 \-]{2,45}?)\s+"
            r"(?:is defined as|refers to|denotes|is a technique|is a method|is an algorithm|is a framework|is a function|is a model|is a measure of|is a generalization of|is a variant of)\b",
            sentence,
            re.I,
        )
    if m:
        term = re.sub(r"\s+(?:more often|often|usually|typically)$", "", m.group(1).strip(), flags=re.I)
        if 3 <= len(term) <= 45 and term.lower() not in {"it", "this", "that", "there"}:
            return term
    return None


def _normalize_question(q: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", q.lower()).strip()


def _is_near_duplicate(
    question: str,
    existing_norm_sets: list[set[str]],
    threshold: float = 0.72,
) -> bool:
    """Return True if question overlaps heavily (Jaccard >= threshold) with existing."""
    tokens = set(_normalize_question(question).split())
    if not tokens:
        return True
    for prev in existing_norm_sets:
        union = tokens | prev
        if union and (len(tokens & prev) / len(union)) >= threshold:
            return True
    return False


# ---------------------------------------------------------------------------
# Extractive Grounded Generator
# ---------------------------------------------------------------------------


class ExtractiveQuestionGenerator:
    """
    Deterministic, strictly textbook-grounded Q&A generator.

    Every `gold_answer` and `supporting_context` is verbatim text extracted
    from validated `SectionRecord` entries, with exact `gold_section_id`,
    `gold_section_title`, `chapter_title`, and `source_pages`.
    """

    def __init__(self, sections: list[SectionRecord]) -> None:
        self.sections = sections
        self._clean_by_id: dict[str, list[str]] = {}
        for sec in sections:
            if sec.chapter_title in SKIP_CHAPTERS:
                continue
            # Avoid overly broad intro nodes spanning >12 pages
            if (sec.end_page - sec.page + 1) > 12:
                continue
            sents = extract_clean_sentences(sec.text)
            if sents:
                self._clean_by_id[sec.section_id] = sents

    def generate(
        self,
        quotas: dict[str, int] | None = None,
    ) -> list[DatasetRecord]:
        """Generate grounded questions meeting `quotas` per category."""
        quotas = dict(quotas or DEFAULT_CATEGORY_QUOTAS)
        used_sentences: set[str] = set()
        used_sections: set[str] = set()
        used_spans: set[tuple[int, int]] = set()
        q_token_sets: list[set[str]] = []
        records: list[DatasetRecord] = []

        # Track sentence frequency across sections so shared-page duplicates are avoided
        sent_freq: Counter[str] = Counter()
        for sents in self._clean_by_id.values():
            for s in set(sents):
                sent_freq[s] += 1

        sec_by_id = {s.section_id: s for s in self.sections}

        def _try_add(
            q_type: str,
            sec: SectionRecord,
            question: str,
            answer: str,
            context: str,
            pages: list[int],
            source_ids: list[str] | None = None,
        ) -> bool:
            if len(records_of_type(q_type)) >= quotas.get(q_type, 0):
                return False
            if _is_near_duplicate(question, q_token_sets):
                return False
            qid = f"q_{len(records) + 1:04d}"
            rec = DatasetRecord(
                question_id=qid,
                question=question,
                gold_answer=answer,
                gold_section_id=sec.section_id,
                gold_section_title=sec.title,
                chapter_title=sec.chapter_title,
                source_pages=pages,
                question_type=q_type,
                supporting_context=context,
                split="",
                source_section_ids=source_ids or [sec.section_id],
                hierarchy_path=sec.hierarchy_path,
                generation_method="extractive_grounded",
            )
            records.append(rec)
            q_token_sets.append(set(_normalize_question(question).split()))
            return True

        def records_of_type(qt: str) -> list[DatasetRecord]:
            return [r for r in records if r.question_type == qt]

        # Prioritize rarer categories first so they get first pick of unique sections
        # 1. Definition
        self._collect_single_section(
            q_type="definition",
            target=quotas.get("definition", 0),
            matcher=_DEF_RE,
            question_fn=self._make_definition_question,
            sec_by_id=sec_by_id,
            sent_freq=sent_freq,
            used_sentences=used_sentences,
            used_sections=used_sections,
            used_spans=used_spans,
            try_add=_try_add,
            allow_shared_span=True,
        )

        # 2. Comparison
        self._collect_single_section(
            q_type="comparison",
            target=quotas.get("comparison", 0),
            matcher=_CMP_RE,
            question_fn=self._make_comparison_question,
            sec_by_id=sec_by_id,
            sent_freq=sent_freq,
            used_sentences=used_sentences,
            used_sections=used_sections,
            used_spans=used_spans,
            try_add=_try_add,
            allow_shared_span=True,
        )

        # 3. Conceptual
        self._collect_single_section(
            q_type="conceptual",
            target=quotas.get("conceptual", 0),
            matcher=_CON_RE,
            question_fn=self._make_conceptual_question,
            sec_by_id=sec_by_id,
            sent_freq=sent_freq,
            used_sentences=used_sentences,
            used_sections=used_sections,
            used_spans=used_spans,
            try_add=_try_add,
            allow_shared_span=True,
        )

        # 4. Multi-section reasoning (before factual so we have plenty of clean pairs)
        self._collect_multi_section(
            target=quotas.get("multi_section", 0),
            sec_by_id=sec_by_id,
            sent_freq=sent_freq,
            used_sentences=used_sentences,
            used_sections=used_sections,
            used_spans=used_spans,
            try_add=_try_add,
        )

        # 5. Factual (spread across diverse chapters)
        self._collect_single_section(
            q_type="factual",
            target=quotas.get("factual", 0),
            matcher=None,
            question_fn=self._make_factual_question,
            sec_by_id=sec_by_id,
            sent_freq=sent_freq,
            used_sentences=used_sentences,
            used_sections=used_sections,
            used_spans=used_spans,
            try_add=_try_add,
            allow_shared_span=False,
        )

        # If factual still short because unique spans ran out, allow shared spans
        if len(records_of_type("factual")) < quotas.get("factual", 0):
            self._collect_single_section(
                q_type="factual",
                target=quotas.get("factual", 0),
                matcher=None,
                question_fn=self._make_factual_question,
                sec_by_id=sec_by_id,
                sent_freq=sent_freq,
                used_sentences=used_sentences,
                used_sections=used_sections,
                used_spans=used_spans,
                try_add=_try_add,
                allow_shared_span=True,
            )

        # Re-number question_ids cleanly
        for idx, rec in enumerate(records):
            rec.question_id = f"q_{idx + 1:04d}"

        return records

    def _collect_single_section(
        self,
        q_type: str,
        target: int,
        matcher: Optional[re.Pattern],
        question_fn,
        sec_by_id: dict[str, SectionRecord],
        sent_freq: Counter[str],
        used_sentences: set[str],
        used_sections: set[str],
        used_spans: set[tuple[int, int]],
        try_add,
        allow_shared_span: bool,
    ) -> None:
        if target <= 0:
            return

        # Gather candidates, prioritizing unique-span sentences (freq == 1) and chapter diversity
        candidates: list[tuple[int, int, SectionRecord, str, list[str]]] = []
        for sid, sents in self._clean_by_id.items():
            if sid in used_sections:
                continue
            sec = sec_by_id[sid]
            span = (sec.page, sec.end_page)
            if not allow_shared_span and span in used_spans:
                continue
            for sent in sents:
                if sent in used_sentences:
                    continue
                if matcher is not None and not matcher.search(sent):
                    continue
                if matcher is None and (
                    _DEF_RE.search(sent) or _CMP_RE.search(sent) or _CON_RE.search(sent)
                ):
                    continue
                freq = sent_freq[sent]
                span_penalty = 1 if span in used_spans else 0
                candidates.append((freq, span_penalty, sec, sent, sents))
                break  # at most 1 candidate per section for maximum diversity

        # Sort by: unique sentence first, unique page span first, deterministic index
        candidates.sort(key=lambda x: (x[0], x[1], x[2].index))

        # Round-robin across chapters so dataset isn't skewed to one chapter
        by_chapter: dict[str, list] = defaultdict(list)
        for cand in candidates:
            by_chapter[cand[2].chapter_title].append(cand)

        added = 0
        chapter_keys = list(by_chapter.keys())
        while added < target and any(by_chapter.values()):
            progressed = False
            for ch in chapter_keys:
                if added >= target:
                    break
                bucket = by_chapter[ch]
                while bucket:
                    _, _, sec, sent, sents = bucket.pop(0)
                    if sec.section_id in used_sections or sent in used_sentences:
                        continue
                    q = question_fn(sec, sent)
                    ctx = _build_supporting_context(sec, sent, sents)
                    pages = list(range(sec.page, sec.end_page + 1))
                    if try_add(q_type, sec, q, sent, ctx, pages):
                        used_sentences.add(sent)
                        used_sections.add(sec.section_id)
                        used_spans.add((sec.page, sec.end_page))
                        added += 1
                        progressed = True
                        break
            if not progressed:
                break

    def _collect_multi_section(
        self,
        target: int,
        sec_by_id: dict[str, SectionRecord],
        sent_freq: Counter[str],
        used_sentences: set[str],
        used_sections: set[str],
        used_spans: set[tuple[int, int]],
        try_add,
    ) -> None:
        if target <= 0:
            return

        # Group available clean sections by chapter (and distinct page spans)
        by_chapter: dict[str, list[SectionRecord]] = defaultdict(list)
        for sid in self._clean_by_id:
            if sid in used_sections:
                continue
            sec = sec_by_id[sid]
            if (sec.page, sec.end_page) in used_spans:
                continue
            by_chapter[sec.chapter_title].append(sec)

        added = 0
        chapter_keys = sorted(by_chapter.keys())
        # Round-robin across chapters pairing two non-overlapping sections
        while added < target:
            progressed = False
            for ch in chapter_keys:
                if added >= target:
                    break
                pool = [
                    s
                    for s in by_chapter[ch]
                    if s.section_id not in used_sections
                    and (s.page, s.end_page) not in used_spans
                ]
                if len(pool) < 2:
                    continue

                # Pick two sections on distinct pages
                sec_a = pool[0]
                sec_b = None
                for cand in pool[1:]:
                    if cand.end_page < sec_a.page or cand.page > sec_a.end_page:
                        sec_b = cand
                        break
                if sec_b is None:
                    continue

                sents_a = [
                    s
                    for s in self._clean_by_id[sec_a.section_id]
                    if s not in used_sentences and sent_freq[s] == 1
                ] or [
                    s for s in self._clean_by_id[sec_a.section_id] if s not in used_sentences
                ]
                sents_b = [
                    s
                    for s in self._clean_by_id[sec_b.section_id]
                    if s not in used_sentences and sent_freq[s] == 1
                ] or [
                    s for s in self._clean_by_id[sec_b.section_id] if s not in used_sentences
                ]
                if not sents_a or not sents_b:
                    used_sections.add(sec_a.section_id)
                    continue

                sent_a = sents_a[0]
                sent_b = sents_b[0]
                if sent_a == sent_b:
                    used_sections.add(sec_b.section_id)
                    continue

                topic_a = _extract_topic_phrase(sent_a, sec_a.title)
                topic_b = _extract_topic_phrase(sent_b, sec_b.title)
                question = (
                    f"Within {sec_a.chapter_title}, how do {topic_a} and {topic_b} "
                    f"relate across sections?"
                )
                answer = f"{sent_a} {sent_b}"
                ctx_a = _build_supporting_context(
                    sec_a, sent_a, self._clean_by_id[sec_a.section_id], max_chars=360
                )
                ctx_b = _build_supporting_context(
                    sec_b, sent_b, self._clean_by_id[sec_b.section_id], max_chars=360
                )
                context = (
                    f"[{sec_a.title} (p.{sec_a.page})]: {ctx_a}\n\n"
                    f"[{sec_b.title} (p.{sec_b.page})]: {ctx_b}"
                )
                pages = sorted(
                    set(range(sec_a.page, sec_a.end_page + 1))
                    | set(range(sec_b.page, sec_b.end_page + 1))
                )
                if try_add(
                    "multi_section",
                    sec_a,
                    question,
                    answer,
                    context,
                    pages,
                    source_ids=[sec_a.section_id, sec_b.section_id],
                ):
                    used_sentences.add(sent_a)
                    used_sentences.add(sent_b)
                    used_sections.add(sec_a.section_id)
                    used_sections.add(sec_b.section_id)
                    used_spans.add((sec_a.page, sec_a.end_page))
                    used_spans.add((sec_b.page, sec_b.end_page))
                    added += 1
                    progressed = True
            if not progressed:
                break

    @staticmethod
    def _make_definition_question(sec: SectionRecord, sent: str) -> str:
        term = _extract_definition_term(sent)
        if term:
            return f"In {sec.chapter_title}, what is {term}?"
        topic = _extract_topic_phrase(sent, sec.title)
        return f"In {sec.chapter_title}, how is {topic} defined?"

    @staticmethod
    def _make_comparison_question(sec: SectionRecord, sent: str) -> str:
        topic = _extract_topic_phrase(sent, sec.title)
        return (
            f"In {sec.chapter_title}, what comparison or trade-off is made "
            f"regarding {topic}?"
        )

    @staticmethod
    def _make_conceptual_question(sec: SectionRecord, sent: str) -> str:
        topic = _extract_topic_phrase(sent, sec.title)
        return (
            f"In {sec.chapter_title}, what is the purpose or mechanism of {topic}?"
        )

    @staticmethod
    def _make_factual_question(sec: SectionRecord, sent: str) -> str:
        topic = _extract_topic_phrase(sent, sec.title)
        return f"According to {sec.chapter_title}, what is stated about {topic}?"


# ---------------------------------------------------------------------------
# Optional Ollama Generator (only when local daemon + model already exist)
# ---------------------------------------------------------------------------


class OllamaQuestionGenerator:
    """
    Optional local Ollama Q&A generator.

    Only invoked when `detect_local_ollama()` finds a running local model.
    Every generated record is strictly verified against `SectionRecord` text
    before acceptance.
    """

    def __init__(
        self,
        sections: list[SectionRecord],
        model: str,
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.sections = sections
        self.model = model
        self.base_url = base_url

    def generate(
        self, quotas: dict[str, int] | None = None
    ) -> list[DatasetRecord]:
        # Delegate grounding candidate selection to ExtractiveQuestionGenerator
        # and optionally refine questions via local Ollama while preserving
        # verbatim supporting_context, pages, and section IDs.
        import ollama

        client = ollama.Client(host=self.base_url)
        base_records = ExtractiveQuestionGenerator(self.sections).generate(quotas)
        refined: list[DatasetRecord] = []
        seen_norms: list[set[str]] = []

        for rec in base_records:
            prompt = (
                "Rewrite the following textbook question into one clear, natural, "
                "self-contained question without mentioning section numbers. "
                "Keep the answer grounded ONLY in the given context.\n\n"
                f"Type: {rec.question_type}\n"
                f"Context: {rec.supporting_context}\n"
                f"Answer: {rec.gold_answer}\n"
                f"Draft question: {rec.question}\n\n"
                "Return ONLY the rewritten question on one line:"
            )
            try:
                resp = client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0.1},
                )
                cand_q = resp["message"]["content"].strip().splitlines()[0].strip()
                if (
                    len(cand_q) >= 12
                    and cand_q.endswith("?")
                    and not _is_near_duplicate(cand_q, seen_norms)
                ):
                    rec.question = cand_q
                    rec.generation_method = f"ollama_{self.model}_grounded"
            except Exception as exc:
                logger.warning(f"Ollama rewrite skipped for {rec.question_id}: {exc}")

            seen_norms.append(set(_normalize_question(rec.question).split()))
            refined.append(rec)
        return refined


# ---------------------------------------------------------------------------
# Section-Aware Splitter & Quality Control
# ---------------------------------------------------------------------------


def split_dataset_section_aware(
    records: list[DatasetRecord],
    sections: list[SectionRecord],
    split_quotas: dict[str, dict[str, int]] | None = None,
) -> dict[str, list[DatasetRecord]]:
    """
    Split records into `train` (70%), `validation` (10%), and `test` (20%).

    Guarantees ZERO section leakage and ZERO shared `(page, end_page)` span
    leakage across splits by grouping records via Union-Find on all
    referenced `source_section_ids` and their `(page, end_page)` spans.
    """
    if not records:
        return {"train": [], "validation": [], "test": []}

    sec_map = {s.section_id: s for s in sections}

    # Union-Find over record indices
    parent = list(range(len(records)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Connect any two records sharing a section ID or page span
    key_owner: dict[Any, int] = {}
    for idx, rec in enumerate(records):
        keys: list[Any] = [("sec", sid) for sid in rec.source_section_ids]
        for sid in rec.source_section_ids:
            if sid in sec_map:
                s = sec_map[sid]
                keys.append(("span", s.page, s.end_page))
        for k in keys:
            if k in key_owner:
                union(idx, key_owner[k])
            else:
                key_owner[k] = idx

    groups_map: dict[int, list[DatasetRecord]] = defaultdict(list)
    for idx, rec in enumerate(records):
        groups_map[find(idx)].append(rec)
    groups = list(groups_map.values())

    # Compute target counts
    total = len(records)
    if split_quotas is None and total == 100:
        targets = {
            sp: dict(q) for sp, q in DEFAULT_SPLIT_QUOTAS.items()
        }
    else:
        type_counts = Counter(r.question_type for r in records)
        targets = {"train": {}, "validation": {}, "test": {}}
        for qt, cnt in type_counts.items():
            n_test = round(cnt * 0.20)
            n_val = round(cnt * 0.10)
            n_train = cnt - n_test - n_val
            targets["train"][qt] = max(0, n_train)
            targets["validation"][qt] = max(0, n_val)
            targets["test"][qt] = max(0, n_test)

    split_totals = {
        sp: sum(q.values()) for sp, q in targets.items()
    }
    remaining = {sp: dict(q) for sp, q in targets.items()}
    buckets: dict[str, list[DatasetRecord]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    # Sort larger groups first, deterministic tie-breaker
    groups.sort(key=lambda g: (-len(g), g[0].question_id))

    for grp in groups:
        grp_types = Counter(r.question_type for r in grp)

        def _score(sp: str) -> tuple[int, int, float]:
            # Prefer splits that still have category quota and overall capacity
            cat_fit = sum(
                min(cnt, max(0, remaining[sp].get(qt, 0)))
                for qt, cnt in grp_types.items()
            )
            cap_left = split_totals[sp] - len(buckets[sp])
            fill_ratio = len(buckets[sp]) / max(split_totals[sp], 1)
            return (cat_fit, 1 if cap_left >= len(grp) else 0, -fill_ratio)

        # Assign smaller / test / validation quotas cleanly
        best_split = max(("validation", "test", "train"), key=_score)
        for rec in grp:
            rec.split = best_split
            buckets[best_split].append(rec)
            remaining[best_split][rec.question_type] = (
                remaining[best_split].get(rec.question_type, 0) - 1
            )

    return buckets


def verify_dataset_quality(
    records: list[DatasetRecord],
    sections: list[SectionRecord],
) -> list[str]:
    """
    Verify all quality-control invariants across a list of `DatasetRecord`s.
    Returns a list of error descriptions (empty list = all checks pass).
    """
    issues: list[str] = []
    sec_map = {s.section_id: s for s in sections}
    seen_qids: set[str] = set()
    seen_qnorm: set[str] = set()
    split_sections: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        d = rec.to_dict()
        for f_name in REQUIRED_RECORD_FIELDS:
            val = d.get(f_name)
            if val is None or (isinstance(val, str) and not val.strip()) or (
                isinstance(val, list) and len(val) == 0
            ):
                issues.append(f"{rec.question_id}: missing/empty field '{f_name}'")

        if rec.question_id in seen_qids:
            issues.append(f"Duplicate question_id: {rec.question_id}")
        seen_qids.add(rec.question_id)

        qnorm = _normalize_question(rec.question)
        if qnorm in seen_qnorm:
            issues.append(f"Duplicate normalized question: {rec.question!r}")
        seen_qnorm.add(qnorm)

        if rec.gold_section_id not in sec_map:
            issues.append(
                f"{rec.question_id}: invalid gold_section_id {rec.gold_section_id!r}"
            )
            continue

        gold_sec = sec_map[rec.gold_section_id]
        if rec.gold_section_title != gold_sec.title:
            issues.append(
                f"{rec.question_id}: gold_section_title mismatch "
                f"({rec.gold_section_title!r} != {gold_sec.title!r})"
            )
        if rec.chapter_title != gold_sec.chapter_title:
            issues.append(
                f"{rec.question_id}: chapter_title mismatch "
                f"({rec.chapter_title!r} != {gold_sec.chapter_title!r})"
            )

        # Verify source_pages fall within actual source section ranges
        valid_pages: set[int] = set()
        for sid in rec.source_section_ids:
            if sid not in sec_map:
                issues.append(f"{rec.question_id}: invalid source_section_id {sid!r}")
            else:
                s = sec_map[sid]
                valid_pages.update(range(s.page, s.end_page + 1))

        bad_pages = [p for p in rec.source_pages if p not in valid_pages]
        if bad_pages:
            issues.append(
                f"{rec.question_id}: out-of-range source_pages {bad_pages}"
            )

        # Verify answer is grounded in supporting_context
        if rec.question_type == "multi_section":
            # Both constituent sentences must appear in supporting_context
            parts = [p.strip() for p in re.split(r"(?<=\.)\s+", rec.gold_answer) if p.strip()]
            for part in parts:
                if part not in rec.supporting_context:
                    issues.append(
                        f"{rec.question_id}: multi-section answer sentence not in supporting_context"
                    )
        else:
            if rec.gold_answer not in rec.supporting_context:
                issues.append(
                    f"{rec.question_id}: gold_answer not grounded in supporting_context"
                )

        if rec.split:
            for sid in rec.source_section_ids:
                split_sections[rec.split].add(sid)

    # Check split leakage across section IDs
    splits = list(split_sections.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            overlap = split_sections[s1] & split_sections[s2]
            if overlap:
                issues.append(
                    f"Split leakage between '{s1}' and '{s2}': {sorted(overlap)[:5]}"
                )

    return issues


# ---------------------------------------------------------------------------
# High-Level DatasetGenerator Orchestrator
# ---------------------------------------------------------------------------


class DatasetGenerator:
    """
    Modular Milestone 3 dataset generator supporting both `auto` (Ollama if
    locally available, else extractive grounded) and `extractive` modes.
    """

    def __init__(
        self,
        sections: list[SectionRecord],
        mode: str = "auto",
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "qwen2.5:0.5b",
    ) -> None:
        self.sections = sections
        self.mode = mode
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.ollama_used: Optional[str] = None
        self.limitation_note: Optional[str] = None

    def run(
        self,
        quotas: dict[str, int] | None = None,
        split_quotas: dict[str, dict[str, int]] | None = None,
    ) -> tuple[dict[str, list[DatasetRecord]], list[str]]:
        """Generate, split, and verify the dataset."""
        active_model: Optional[str] = None
        if self.mode in ("auto", "ollama"):
            active_model = detect_local_ollama(
                base_url=self.ollama_base_url,
                preferred_model=self.ollama_model,
            )

        if self.mode == "ollama" and active_model is None:
            raise RuntimeError(
                "Local Ollama server or model is unavailable; "
                "cannot run mode='ollama' without downloading or calling external APIs."
            )

        if active_model is not None and self.mode in ("auto", "ollama"):
            self.ollama_used = active_model
            logger.info(f"Using local Ollama model '{active_model}' for Q&A refinement.")
            records = OllamaQuestionGenerator(
                self.sections, model=active_model, base_url=self.ollama_base_url
            ).generate(quotas)
        else:
            if self.mode == "auto":
                self.limitation_note = (
                    "Local Ollama service/model is unavailable; used deterministic "
                    "extractive textbook-grounded generation (zero LLM paraphrasing, "
                    "100% verbatim textbook answers)."
                )
                logger.warning(self.limitation_note)
            records = ExtractiveQuestionGenerator(self.sections).generate(quotas)

        splits = split_dataset_section_aware(
            records, self.sections, split_quotas=split_quotas
        )
        all_records = splits["train"] + splits["validation"] + splits["test"]
        issues = verify_dataset_quality(all_records, self.sections)
        return splits, issues
