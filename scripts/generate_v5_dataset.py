"""
scripts/generate_v5_dataset.py
──────────────────────────────
Generates balanced, leak-free STAIR V5 datasets (`data/datasets/v5/`) from the
zero-duplicate reconstructed corpus (`sections_reconstructed_v4.json`).

Fixes V4's train/test template distribution shift by mixing BOTH title-anchored
and title-free semantic queries across train, validation, and test splits, plus
exporting a pure title-free evaluation set (`stair_v5_titlefree_test.json`).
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

from scripts.generate_v4_dataset import (  # noqa: E402
    BAD_TOPIC_WORDS,
    SKIP_TITLES,
    extract_clean_sentences,
    extract_key_phrase,
)


def _strip_title_mentions(sentence: str, title: str) -> str:
    """Create a clue snippet without giving away the exact section title."""
    title_words = [re.escape(w) for w in re.findall(r"[A-Za-z0-9]+", title) if len(w) >= 4]
    if not title_words:
        return sentence
    masked = sentence
    for tw in title_words:
        masked = re.sub(rf"\b{tw}\b", "this concept", masked, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", masked).strip()


def build_balanced_v5_questions(rec: dict[str, Any], alias: str) -> list[dict[str, Any]]:
    title = rec["title"]
    chapter = rec["chapter_title"]
    parent = rec.get("parent_title") or chapter
    text = rec.get("normalized_text") or rec.get("reconstructed_text") or ""
    sents = extract_clean_sentences(text)
    if not sents and len(text) < 80:
        return []

    questions: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    def _add(q_type: str, q_text: str, answer_text: str, has_title: bool) -> None:
        norm = re.sub(r"\s+", " ", q_text.strip())
        if norm.lower() in seen_q:
            return
        seen_q.add(norm.lower())
        questions.append({
            "question": norm,
            "query": norm,
            "question_type": q_type,
            "has_title_hint": has_title,
            "target_section_id": rec["section_id"],
            "target_section_title": title,
            "target_alias": alias,
            "gold_section_id": rec["section_id"],
            "gold_section_title": title,
            "chapter_title": chapter,
            "parent_title": parent,
            "source_pages": list(range(rec["page"], rec["end_page"] + 1)),
            "gold_answer": answer_text,
            "supporting_context": " ".join(sents[:3]) if sents else text[:400],
            "hierarchy_path": rec.get("hierarchy_path", [chapter, title]),
        })

    # 1. Title-free semantic clue query
    if sents:
        p1 = extract_key_phrase(sents[0], title)
        clue = _strip_title_mentions(sents[0], title)[:140]
        _add(
            "semantic_clue",
            f"In {chapter} ({parent}), which topic explains {p1} — specifically: {clue}",
            sents[0],
            has_title=False,
        )

    # 2. Title-anchored conceptual query
    ans_title = sents[1] if len(sents) >= 2 else (sents[0] if sents else text[:260])
    _add(
        "conceptual",
        f"Under {parent}, what core idea is presented in {title}?",
        ans_title,
        has_title=True,
    )

    # 3. Title-free mechanism / reasoning query
    if len(sents) >= 2:
        p2 = extract_key_phrase(sents[1], title)
        clue2 = _strip_title_mentions(sents[1], title)[:140]
        _add(
            "reasoning",
            f"How does {chapter} formalize or apply {p2} ({clue2})?",
            sents[1],
            has_title=False,
        )

    # 4. Fourth distinct query (alternating title-free / definition)
    if len(sents) >= 3:
        p3 = extract_key_phrase(sents[2], title)
        _add(
            "factual",
            f"What property or behavior of {p3} is discussed under {parent}?",
            sents[2],
            has_title=False,
        )
    elif len(sents) >= 1:
        _add(
            "definition",
            f"Summarize the primary formulation in {title} ({chapter}).",
            sents[-1],
            has_title=True,
        )

    return questions


def generate_v5_dataset(
    reconstructed_path: str | Path = "data/processed/sections_reconstructed_v4.json",
    alias_map_path: str | Path = "data/datasets/section_alias_map.json",
    output_dir: str | Path = "data/datasets/v5",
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
    covered_sections = 0

    for sec_idx, rec in enumerate(records):
        if rec["title"] in SKIP_TITLES:
            continue
        sid = rec["section_id"]
        alias = id_to_alias.get(sid, "")
        if not alias:
            continue

        sec_qs = build_balanced_v5_questions(rec, alias)
        if not sec_qs:
            continue
        covered_sections += 1

        # Rotate which slot goes to test/val per section so EVERY question style
        # (title-free AND title-anchored) appears proportionally across train/val/test!
        n_qs = len(sec_qs)
        test_slot = sec_idx % n_qs
        val_slot = (sec_idx + 1) % n_qs if n_qs >= 3 else -1

        for slot_idx, item in enumerate(sec_qs):
            q_counter += 1
            if slot_idx == test_slot and n_qs >= 2:
                split_name = "test"
                bucket = test_list
            elif slot_idx == val_slot and n_qs >= 3:
                split_name = "validation"
                bucket = val_list
            else:
                split_name = "train"
                bucket = train_list

            item["question_id"] = f"stair_v5_q_{q_counter:05d}"
            item["split"] = split_name
            bucket.append(item)

    titlefree_test = [q for q in test_list if not q.get("has_title_hint", False)]

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "stair_v5_train.json").write_text(
        json.dumps(train_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_p / "stair_v5_validation.json").write_text(
        json.dumps(val_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_p / "stair_v5_test.json").write_text(
        json.dumps(test_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_p / "stair_v5_titlefree_test.json").write_text(
        json.dumps(titlefree_test, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stats = {
        "total_samples": len(train_list) + len(val_list) + len(test_list),
        "train_samples": len(train_list),
        "validation_samples": len(val_list),
        "test_samples": len(test_list),
        "titlefree_test_samples": len(titlefree_test),
        "covered_leaf_sections": covered_sections,
        "train_titlefree_pct": round(
            sum(1 for q in train_list if not q["has_title_hint"]) / max(1, len(train_list)) * 100,
            2,
        ),
        "test_titlefree_pct": round(
            len(titlefree_test) / max(1, len(test_list)) * 100,
            2,
        ),
        "question_types": dict(
            Counter(x["question_type"] for x in train_list + val_list + test_list)
        ),
    }
    (out_p / "dataset_v5_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


if __name__ == "__main__":
    print(json.dumps(generate_v5_dataset(), indent=2))
