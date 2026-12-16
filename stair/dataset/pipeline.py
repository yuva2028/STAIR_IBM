"""
stair/dataset/pipeline.py
─────────────────────────
Milestone 3 — End-to-End Validation & Dataset Generation Pipeline.

Usage (CLI)
───────────
    python -m stair.dataset.pipeline
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

from loguru import logger

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from stair.dataset.generator import (
    DEFAULT_CATEGORY_QUOTAS,
    DatasetGenerator,
    DatasetRecord,
)
from stair.dataset.validator import load_and_validate_corpus


def run_dataset_pipeline(
    project_root: Path | str | None = None,
    mode: str = "auto",
    quotas: dict[str, int] | None = None,
) -> dict:
    """
    Execute Milestone 3 Tasks 1–6:
      1. Validate extracted corpus (document.json, toc.json, sections.json).
      2. Generate 100 grounded Q&A records across 5 categories.
      3. Perform section-aware 70 / 10 / 20 split.
      4. Save:
         - data/datasets/stair_train.json
         - data/datasets/stair_validation.json
         - data/evaluation/questions.json
         - data/datasets/section_registry.json
    """
    root = Path(project_root) if project_root else _PROJECT_ROOT

    # ── Task 1: Validate corpus ───────────────────────────────────────
    sections, report = load_and_validate_corpus(project_root=root)

    print("\n" + "=" * 66)
    print("  STAIR Milestone 3 — Task 1: Corpus Validation Report")
    print("=" * 66)
    print(f"  Document Title         : {report.doc_title}")
    print(f"  Total Pages            : {report.total_pages}")
    print(f"  Extracted Chapters     : {report.n_chapters}")
    print(f"  Total ToC Nodes        : {report.n_toc_nodes}")
    print(f"  Leaf Sections          : {report.n_leaf_sections}")
    print(f"  Raw Section IDs        : {report.raw_section_ids_present}")
    print(f"  Assigned Section IDs   : {report.assigned_section_ids}")
    print(f"  Parent-Child Issues    : {len(report.parent_child_issues)}")
    print(f"  Invalid Page Ranges    : {len(report.invalid_page_ranges)}")
    print(f"  Empty Sections         : {len(report.empty_sections)}")
    print(f"  Duplicate Titles       : {len(report.duplicate_titles)}")
    print(f"  Shared Page Spans      : {report.shared_page_spans_count}")
    print(f"  Structural Valid       : {report.is_valid}")
    print("-" * 66)
    print("  5 Representative Sections:")
    for rep in report.representative_sections:
        print(
            f"    • [{rep['section_id']}] {rep['title']} "
            f"(Chapter: {rep['chapter_title']}, p.{rep['page']}–{rep['end_page']}, "
            f"{rep['char_count']} chars)"
        )
    if report.notes:
        print("-" * 66)
        print("  Validation Notes:")
        for note in report.notes:
            print(f"    - {note}")
    print("=" * 66)

    # ── Tasks 2–5: Generate & split dataset ──────────────────────────
    ollama_url = "http://localhost:11434"
    ollama_model = "qwen2.5:0.5b"
    try:
        from utils.config import CFG

        ollama_url = CFG.llm.get("base_url", ollama_url)
        ollama_model = CFG.llm.get("model", ollama_model)
    except Exception:
        pass

    generator = DatasetGenerator(
        sections=sections,
        mode=mode,
        ollama_base_url=ollama_url,
        ollama_model=ollama_model,
    )
    splits, quality_issues = generator.run(quotas=quotas or DEFAULT_CATEGORY_QUOTAS)

    train_records = splits["train"]
    val_records = splits["validation"]
    eval_records = splits["test"]
    all_records = train_records + val_records + eval_records

    # ── Task 6: Save outputs ──────────────────────────────────────────
    dir_datasets = root / "data" / "datasets"
    dir_eval = root / "data" / "evaluation"
    dir_datasets.mkdir(parents=True, exist_ok=True)
    dir_eval.mkdir(parents=True, exist_ok=True)

    train_path = dir_datasets / "stair_train.json"
    val_path = dir_datasets / "stair_validation.json"
    eval_path = dir_eval / "questions.json"
    registry_path = dir_datasets / "section_registry.json"

    def _save_json(path: Path, payload: object) -> None:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    _save_json(train_path, [r.to_dict() for r in train_records])
    _save_json(val_path, [r.to_dict() for r in val_records])
    _save_json(eval_path, [r.to_dict() for r in eval_records])
    _save_json(
        registry_path,
        [s.to_dict(include_text=False) for s in sections],
    )

    logger.info(f"Saved training set   → {train_path} ({len(train_records)})")
    logger.info(f"Saved validation set → {val_path} ({len(val_records)})")
    logger.info(f"Saved evaluation set → {eval_path} ({len(eval_records)})")
    logger.info(f"Saved registry       → {registry_path} ({len(sections)})")

    type_dist = dict(Counter(r.question_type for r in all_records))
    summary = {
        "validation": report.to_dict(),
        "n_valid_questions": len(all_records),
        "n_train": len(train_records),
        "n_validation": len(val_records),
        "n_evaluation": len(eval_records),
        "question_type_distribution": type_dist,
        "quality_issues": quality_issues,
        "ollama_model_used": generator.ollama_used,
        "limitation_note": generator.limitation_note,
        "outputs": {
            "stair_train": str(train_path),
            "stair_validation": str(val_path),
            "evaluation_questions": str(eval_path),
            "section_registry": str(registry_path),
        },
    }

    print("\n" + "=" * 66)
    print("  STAIR Milestone 3 — Dataset Generation Complete")
    print("=" * 66)
    print(f"  Valid Questions        : {len(all_records)}")
    print(f"  Training Examples      : {len(train_records)}")
    print(f"  Validation Examples    : {len(val_records)}")
    print(f"  Evaluation Examples    : {len(eval_records)}")
    print(f"  Category Distribution  : {type_dist}")
    print(f"  Quality Issues         : {len(quality_issues)}")
    if generator.limitation_note:
        print(f"  Local LLM Status       : {generator.limitation_note}")
    print("=" * 66 + "\n")

    return summary


if __name__ == "__main__":
    run_dataset_pipeline()
