"""
scripts/generate_v4_dataset.py
──────────────────────────────
Generates clean, high-coverage STAIR V4 training, validation, and test splits
from `data/processed/sections_reconstructed_v4.json` without touching V3 datasets.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SKIP_TITLES = {"Python Module Index", "Index"}

# Filter out low-information/artifact nouns seen in V3 templates
BAD_TOPIC_WORDS = {
    "situation", "ourgoal", "thegoal", "below", "above", "following", "example",
    "section", "chapter", "figure", "table", "thing", "things", "something",
    "anything", "nothing", "everything", "which", "these", "those", "there",
    "their", "where", "would", "could", "should", "another", "other", "first",
    "second", "third", "using", "based", "given", "note", "notes",
}


def extract_clean_sentences(text: str) -> list[str]:
    """Extract readable, complete prose sentences from normalized reconstructed text."""
    # Remove equation numbers like (2.4.1) and code-heavy fragments
    cleaned = re.sub(r"\(\d+(?:\.\d+)+\)", " ", text)
    raw_sents = re.split(r"(?<=[.!?])\s+", cleaned)
    out: list[str] = []
    for s in raw_sents:
        s = s.strip()
        words = s.split()
        if len(words) < 6 or len(words) > 55:
            continue
        if not s[0].isupper() or not s.endswith((".", "!", "?")):
            continue
        if s.count("=") > 2 or s.count("{") > 1 or s.count("[") > 2:
            continue
        if any(tok in s for tok in ("def ", "import ", ">>>", "plt.", "np.", "torch.")):
            continue
        # Reject sentences still containing unsegmented >=22-char words
        long_alpha = [w for w in re.findall(r"[A-Za-z]+", s) if len(w) >= 22]
        if long_alpha:
            continue
        out.append(s)
    return out


def extract_key_phrase(sent: str, section_title: str) -> str:
    """Extract a meaningful multi-word concept phrase or fall back to section title."""
    m = re.search(
        r"\b(?:is defined as|refers to|is called|known as|denotes)\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9 \-]{3,42}?)(?:[.,;]|$)",
        sent,
        re.I,
    )
    if m:
        cand = m.group(1).strip()
        if cand.lower() not in BAD_TOPIC_WORDS and len(cand.split()) <= 5:
            return cand

    words = [
        w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]*", sent)
        if len(w) >= 5 and w.lower() not in BAD_TOPIC_WORDS
    ]
    if len(words) >= 2:
        return f"{words[0]} {words[1]}"
    if words:
        return words[0]
    return section_title


def build_section_questions(rec: dict[str, Any], alias: str) -> list[dict[str, Any]]:
    """Build up to 3 distinct, clean grounded questions for a leaf section."""
    title = rec["title"]
    chapter = rec["chapter_title"]
    text = rec.get("normalized_text") or rec.get("reconstructed_text") or ""
    sents = extract_clean_sentences(text)
    if not sents and len(text) < 80:
        return []

    questions: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    def _add(q_type: str, q_text: str, answer_text: str, split_hint: str) -> None:
        norm = re.sub(r"\s+", " ", q_text.strip())
        if norm.lower() in seen_q:
            return
        seen_q.add(norm.lower())
        questions.append({
            "question": norm,
            "query": norm,
            "question_type": q_type,
            "target_section_id": rec["section_id"],
            "target_section_title": title,
            "target_alias": alias,
            "gold_section_id": rec["section_id"],
            "gold_section_title": title,
            "chapter_title": chapter,
            "source_pages": list(range(rec["page"], rec["end_page"] + 1)),
            "gold_answer": answer_text,
            "supporting_context": " ".join(sents[:3]) if sents else text[:400],
            "hierarchy_path": rec.get("hierarchy_path", [chapter, title]),
            "_split_hint": split_hint,
        })

    # Question 1 (train): Section + chapter conceptual definition
    ans1 = sents[0] if sents else text[:260]
    _add(
        "conceptual",
        f"In the {chapter} chapter, what core concept is covered in {title}?",
        ans1,
        "train",
    )

    # Question 2 (train): Content-grounded phrase question
    if len(sents) >= 2:
        phrase = extract_key_phrase(sents[1], title)
        _add(
            "factual",
            f"How does {chapter} explain {phrase} in the context of {title}?",
            sents[1],
            "train",
        )
    elif sents:
        phrase = extract_key_phrase(sents[0], title)
        _add(
            "definition",
            f"What does Dive into Deep Learning state about {phrase}?",
            sents[0],
            "train",
        )

    # Question 3 (validation or test): Unseen phrasing grounded in a distinct sentence
    if len(sents) >= 3:
        phrase3 = extract_key_phrase(sents[2], title)
        _add(
            "reasoning",
            f"Why is {phrase3} significant when studying {chapter}?",
            sents[2],
            "eval",
        )
    elif len(sents) >= 1:
        _add(
            "definition",
            f"Summarize the main mathematical or algorithmic idea presented in {title}.",
            sents[-1],
            "eval",
        )

    return questions


def generate_v4_dataset(
    reconstructed_path: str | Path = "data/processed/sections_reconstructed_v4.json",
    alias_map_path: str | Path = "data/datasets/section_alias_map.json",
    output_dir: str | Path = "data/datasets/v4",
) -> dict[str, Any]:
    records = json.loads(Path(reconstructed_path).read_text(encoding="utf-8"))
    alias_data = json.loads(Path(alias_map_path).read_text(encoding="utf-8"))
    id_to_alias = alias_data.get("id_to_alias") or {
        v: k for k, v in alias_data.get("alias_to_id", {}).items()
    }

    train_list: list[dict[str, Any]] = []
    val_list: list[dict[str, Any]] = []
    test_list: list[dict[str, Any]] = []

    q_counter = 0
    eval_counter = 0
    covered_sections = 0

    for rec in records:
        if rec["title"] in SKIP_TITLES:
            continue
        sid = rec["section_id"]
        alias = id_to_alias.get(sid, "")
        if not alias:
            continue

        sec_qs = build_section_questions(rec, alias)
        if not sec_qs:
            continue
        covered_sections += 1

        for item in sec_qs:
            q_counter += 1
            hint = item.pop("_split_hint")
            if hint == "train":
                split_name = "train"
                target_bucket = train_list
            else:
                eval_counter += 1
                # Deterministic ~35% validation, ~65% test among held-out unseen queries
                if eval_counter % 3 == 0:
                    split_name = "validation"
                    target_bucket = val_list
                else:
                    split_name = "test"
                    target_bucket = test_list

            item["question_id"] = f"stair_v4_q_{q_counter:05d}"
            item["split"] = split_name
            target_bucket.append(item)

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "stair_v4_train.json").write_text(
        json.dumps(train_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_p / "stair_v4_validation.json").write_text(
        json.dumps(val_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_p / "stair_v4_test.json").write_text(
        json.dumps(test_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stats = {
        "total_samples": len(train_list) + len(val_list) + len(test_list),
        "train_samples": len(train_list),
        "validation_samples": len(val_list),
        "test_samples": len(test_list),
        "covered_leaf_sections": covered_sections,
        "question_types": dict(
            Counter(x["question_type"] for x in train_list + val_list + test_list)
        ),
    }
    (out_p / "dataset_v4_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


if __name__ == "__main__":
    result = generate_v4_dataset()
    print(json.dumps(result, indent=2))
