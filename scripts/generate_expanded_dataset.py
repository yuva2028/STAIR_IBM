"""
scripts/generate_expanded_dataset.py
───────────────────────────────────
Generates expanded, grounded STAIR question-to-leaf-section dataset.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Sentence Extraction & Cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Clean textbook text by normalizing line breaks and removing code listings."""
    t = re.sub(r"\(continuedfrompreviouspage\)", " ", text, flags=re.I)
    t = re.sub(r"(\w+)-\n(\w+)", r"\1\2", t)
    t = re.sub(r"\b\d+(\.\d+)+\s*[A-Za-z]+", " ", t)
    lines = []
    for ln in t.splitlines():
        ln_s = ln.strip()
        if not ln_s:
            continue
        ln_s = re.sub(r"^[•\*\-\d\.]+\s*", "", ln_s)
        if not ln_s:
            continue
        if any(ln_s.startswith(p) for p in ["def ", "class ", "import ", "from ", ">>>", "@save", "return ", "self."]):
            continue
        if re.match(r"^[\[\(\{\d\s\.,\-\+e]+$", ln_s):
            continue
        lines.append(ln_s)
    joined = " ".join(lines)
    return re.sub(r"\s+", " ", joined).strip()


def extract_sentences(text: str) -> list[str]:
    """Extract clean, self-contained sentences from section text."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    raw = re.split(r"(?<=[.!?])\s+", cleaned)
    valid = []
    for s in raw:
        s = s.strip()
        words = s.split()
        if len(words) < 5 or len(words) > 65:
            continue
        if not s[0].isupper():
            continue
        if not s.endswith((".", "!", "?")):
            continue
        if s.count("=") > 2 or s.count("{") > 1 or s.count("}") > 1:
            continue
        valid.append(s)
    return valid


# ---------------------------------------------------------------------------
# Linguistic Patterns for Categorization
# ---------------------------------------------------------------------------

DEF_RE = re.compile(
    r"\b(is defined as|defined as|refers to|is called|are called|known as|denotes|stands for|"
    r"is a technique|is a method|is an algorithm|is a model|is a function|is a process|"
    r"is a framework|is an architecture|is a type of|represents|is characterized by)\b",
    re.I,
)

CMP_RE = re.compile(
    r"\b(unlike|in contrast|whereas|compared to|rather than|on the other hand|difference between|"
    r"advantage over|instead of|similar to|trade-off|outperforms|faster than|more than|less than|"
    r"as opposed to|differs from|alternative to)\b",
    re.I,
)

REA_RE = re.compile(
    r"\b(because|therefore|in order to|leads to|results in|prevents|allows us to|so that|"
    r"determines|causes|depends on|requires|hence|thus|consequently|ensures)\b",
    re.I,
)

CON_RE = re.compile(
    r"\b(works by|designed to|concept|purpose|objective|principle|fundamental|intuitively|"
    r"enables|helps|essential|crucial|underlying|general idea|intuition)\b",
    re.I,
)


def extract_term(sent: str, fallback: str) -> str:
    m = re.search(
        r"\b(?:is called|are called|known as)\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9 \-]{2,40}?)(?:[.,;]|$)",
        sent,
        re.I,
    )
    if m:
        t = m.group(1).strip()
        if len(t) >= 3 and t.lower() not in {"it", "this", "that"}:
            return t
    m = re.match(
        r"^(?:In\s+[^,]{3,30},\s+)?(?:A |An |The )?([A-Za-z][A-Za-z0-9 \-]{2,40}?)\s+"
        r"(?:is defined as|refers to|denotes|is a method|is an algorithm|is a technique)\b",
        sent,
        re.I,
    )
    if m:
        t = m.group(1).strip()
        if len(t) >= 3 and t.lower() not in {"it", "this", "that"}:
            return t
    return fallback


def extract_topic(sent: str, fallback: str) -> str:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", sent)
    cands = [
        w for w in words
        if len(w) > 4
        and w.lower() not in {
            "which", "because", "their", "there", "these", "those", "where",
            "would", "could", "should", "about", "after", "before", "section",
            "chapter", "figure", "table", "example", "following"
        }
    ]
    if cands:
        return " ".join(cands[:2])
    return fallback


def normalize_q(q: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", q.lower()).strip()


def is_near_duplicate(q_tokens: set[str], existing_token_sets: list[set[str]], threshold: float = 0.80) -> bool:
    if not q_tokens:
        return True
    for prev in existing_token_sets:
        union = q_tokens | prev
        if union and (len(q_tokens & prev) / len(union)) >= threshold:
            return True
    return False


# ---------------------------------------------------------------------------
# Main Generation Function
# ---------------------------------------------------------------------------

def generate_expanded_dataset(
    sections_path: str = "data/processed/sections.json",
    registry_path: str = "data/datasets/section_registry.json",
    target_per_section: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sections = json.loads(Path(sections_path).read_text(encoding="utf-8"))
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    reg_map = {idx: r for idx, r in enumerate(registry)}

    examples: list[dict[str, Any]] = []
    seen_q_norms: set[str] = set()
    token_sets: list[set[str]] = []
    skipped_sections: list[dict[str, Any]] = []
    eligible_sections: list[str] = []

    for idx, s in enumerate(sections):
        reg_info = reg_map.get(idx, {})
        sid = reg_info.get("section_id") or s.get("section_id")
        title = s.get("title", "")
        ch_title = reg_info.get("chapter_title") or s.get("chapter_title") or s.get("parent_title") or title
        p_start = s.get("page", 1)
        p_end = s.get("end_page", p_start)
        pages = list(range(p_start, p_end + 1)) if p_end >= p_start else [p_start]
        hierarchy_path = reg_info.get("hierarchy_path", [ch_title, title])

        if title in ["Python Module Index", "Index"]:
            skipped_sections.append({"index": idx, "section_id": sid, "title": title, "reason": "Index / back matter"})
            continue

        raw_text = s.get("text", "")
        if len(raw_text) < 100:
            skipped_sections.append({"index": idx, "section_id": sid, "title": title, "reason": f"Insufficient content ({len(raw_text)} chars)"})
            continue

        sents = extract_sentences(raw_text)
        if not sents:
            skipped_sections.append({"index": idx, "section_id": sid, "title": title, "reason": "No extracted prose sentences (code/array output only)"})
            continue

        eligible_sections.append(sid)
        sec_qs: list[dict[str, Any]] = []

        def _try_add_q(q_type: str, question: str, answer_sent: str) -> bool:
            if len(sec_qs) >= target_per_section:
                return False
            q_norm = normalize_q(question)
            if q_norm in seen_q_norms:
                return False
            q_toks = set(q_norm.split())
            if is_near_duplicate(q_toks, token_sets):
                return False

            seen_q_norms.add(q_norm)
            token_sets.append(q_toks)

            # Supporting context is the answer sentence plus surrounding text if available
            context = answer_sent
            if answer_sent in sents:
                s_idx = sents.index(answer_sent)
                window_start = max(0, s_idx - 1)
                window_end = min(len(sents), s_idx + 2)
                context = " ".join(sents[window_start:window_end])

            rec = {
                "question_id": f"stair_q_{len(examples) + len(sec_qs) + 1:05d}",
                "question": question,
                "target_section_id": sid,
                "target_section_title": title,
                "chapter_title": ch_title,
                "gold_answer": answer_sent,
                "source_pages": pages,
                "supporting_context": context,
                "question_type": q_type,
                "hierarchy_path": hierarchy_path,
            }
            sec_qs.append(rec)
            return True

        # 1. Definition question
        for sent in sents:
            if DEF_RE.search(sent) or len(sec_qs) == 0:
                term = extract_term(sent, title)
                q = f"In {ch_title}, what is the definition of {term} as presented in {title}?"
                if _try_add_q("definition", q, sent):
                    break

        # 2. Comparison question
        for sent in sents:
            if CMP_RE.search(sent):
                topic = extract_topic(sent, title)
                q = f"What trade-off or comparison regarding {topic} is discussed in {title}?"
                if _try_add_q("comparison", q, sent):
                    break

        # 3. Reasoning question
        for sent in sents:
            if REA_RE.search(sent):
                topic = extract_topic(sent, title)
                q = f"In {title}, what reasoning or causal explanation is given for {topic}?"
                if _try_add_q("reasoning", q, sent):
                    break

        # 4. Conceptual question
        for sent in sents:
            if CON_RE.search(sent):
                topic = extract_topic(sent, title)
                q = f"In {ch_title}, what conceptual role does {topic} play according to {title}?"
                if _try_add_q("conceptual", q, sent):
                    break

        # 5. Factual & multi-perspective fill up to target_per_section
        sent_cursor = 0
        fill_templates = [
            ("factual", "According to {title} in {ch_title}, what is stated regarding {topic}?"),
            ("conceptual", "How does {title} characterize the conceptual operation of {topic}?"),
            ("reasoning", "Why is {topic} significant within {title} as explained in {ch_title}?"),
            ("comparison", "In {ch_title}, how does {title} contrast or contextualize {topic}?"),
            ("factual", "What specific property of {topic} is documented in {title}?"),
        ]

        template_cursor = 0
        attempts = 0
        while len(sec_qs) < target_per_section and attempts < len(sents) * len(fill_templates):
            sent = sents[sent_cursor % len(sents)]
            q_type, tmpl = fill_templates[template_cursor % len(fill_templates)]
            topic = extract_topic(sent, title)
            q = tmpl.format(title=title, ch_title=ch_title, topic=topic)
            _try_add_q(q_type, q, sent)

            sent_cursor += 1
            template_cursor += 1
            attempts += 1

        examples.extend(sec_qs)

    # Re-index question IDs sequentially
    for i, ex in enumerate(examples):
        ex["question_id"] = f"stair_q_{i + 1:05d}"

    stats = {
        "total_examples": len(examples),
        "total_sections": len(sections),
        "eligible_sections": len(eligible_sections),
        "skipped_sections": len(skipped_sections),
        "skipped_details": skipped_sections,
        "type_counts": dict(Counter(e["question_type"] for e in examples)),
        "sec_example_counts": dict(Counter(e["target_section_id"] for e in examples)),
    }
    return examples, stats


# ---------------------------------------------------------------------------
# Section-Aware Within-Section Splitting
# ---------------------------------------------------------------------------

def split_within_section(
    examples: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
) -> dict[str, list[dict[str, Any]]]:
    """
    Split questions within each leaf section:
    - Target: ~70% train, ~10% val, ~20% test.
    - Every eligible leaf section has at least 1 question in train.
    - Questions in val/test are different from train questions (0 duplicate questions).
    """
    sec_to_exs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        sec_to_exs[ex["target_section_id"]].append(ex)

    total = len(examples)
    quotas = {
        "train": round(total * train_ratio),
        "validation": round(total * val_ratio),
        "test": total - round(total * train_ratio) - round(total * val_ratio),
    }

    counts = {"train": 0, "validation": 0, "test": 0}
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}

    # Pass 1: Ensure every section has at least 1 training example
    remaining: dict[str, list[dict[str, Any]]] = {}
    for sid, qs in sec_to_exs.items():
        if qs:
            qs[0]["split"] = "train"
            splits["train"].append(qs[0])
            counts["train"] += 1
            remaining[sid] = qs[1:]

    # Pass 2: Distribute remaining questions to meet quotas
    for sid, qs in remaining.items():
        for q in qs:
            def deficit(s: str) -> float:
                return quotas[s] - counts[s]
            best_split = max(["test", "validation", "train"], key=deficit)
            q["split"] = best_split
            splits[best_split].append(q)
            counts[best_split] += 1

    return splits


# ---------------------------------------------------------------------------
# Quality Control Verification
# ---------------------------------------------------------------------------

def verify_dataset(
    splits: dict[str, list[dict[str, Any]]],
    registry_path: str = "data/datasets/section_registry.json",
) -> list[str]:
    """Verify all required invariants."""
    issues: list[str] = []
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    valid_sec_map = {r["section_id"]: r for r in registry}

    all_exs = splits["train"] + splits["validation"] + splits["test"]
    seen_qids: set[str] = set()
    q_by_split: dict[str, set[str]] = defaultdict(set)

    for ex in all_exs:
        qid = ex["question_id"]
        if qid in seen_qids:
            issues.append(f"Duplicate question_id: {qid}")
        seen_qids.add(qid)

        q_norm = normalize_q(ex["question"])
        split = ex["split"]
        q_by_split[split].add(q_norm)

        # Target section verification
        sid = ex["target_section_id"]
        if sid not in valid_sec_map:
            issues.append(f"{qid}: Invalid target_section_id {sid}")
            continue

        sec = valid_sec_map[sid]
        if ex["target_section_title"] != sec["title"]:
            issues.append(f"{qid}: Title mismatch '{ex['target_section_title']}' vs '{sec['title']}'")

        # Source pages verification
        sec_pages = set(range(sec["page"], sec.get("end_page", sec["page"]) + 1))
        for p in ex["source_pages"]:
            if p not in sec_pages:
                issues.append(f"{qid}: Source page {p} not in section page range {sec['page']}-{sec.get('end_page')}")

        # Grounding verification
        if ex["gold_answer"] not in ex["supporting_context"]:
            issues.append(f"{qid}: gold_answer not in supporting_context")

    # Cross-split question leakage
    train_qs = q_by_split["train"]
    val_qs = q_by_split["validation"]
    test_qs = q_by_split["test"]

    if train_qs & val_qs:
        issues.append(f"Question leakage between train and validation: {len(train_qs & val_qs)} questions")
    if train_qs & test_qs:
        issues.append(f"Question leakage between train and test: {len(train_qs & test_qs)} questions")
    if val_qs & test_qs:
        issues.append(f"Question leakage between validation and test: {len(val_qs & test_qs)} questions")

    return issues


if __name__ == "__main__":
    print("Generating expanded dataset...")
    examples, stats = generate_expanded_dataset()
    print(f"Total examples generated: {stats['total_examples']}")
    print(f"Eligible sections covered: {stats['eligible_sections']} / {stats['total_sections']}")
    print(f"Skipped sections: {stats['skipped_sections']}")
    print(f"Question type breakdown: {stats['type_counts']}")

    print("Splitting dataset within sections...")
    splits = split_within_section(examples)
    print(f"Train examples: {len(splits['train'])}")
    print(f"Validation examples: {len(splits['validation'])}")
    print(f"Test examples: {len(splits['test'])}")

    print("Running quality control...")
    issues = verify_dataset(splits)
    print(f"Quality issues found: {len(issues)}")
    if issues:
        for iss in issues[:10]:
            print("  ISSUE:", iss)
    else:
        print("ALL QUALITY CHECKS PASSED PERFECTLY!")
