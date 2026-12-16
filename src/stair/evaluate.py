"""
src/stair/evaluate.py
─────────────────────
STAIR Retrieval Evaluation Engine (Zero-Shot Base Model & Fine-Tuned LoRA).

Evaluates a STAIRRetriever on the test set (`data/evaluation/questions.json`,
111 questions) and measures:
- Recall@1 (exact raw model prediction match)
- Valid leaf prediction rate (non-fallback valid section ID output rate)
- Section prediction accuracy (raw & end-to-end with fallback)
- Accuracy by question type (factual, conceptual, definition, comparison, reasoning)
- Inference latency (mean, median, p95 seconds/query)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from src.stair.retriever import PredictionResult, STAIRRetriever


def compute_evaluation_metrics(
    records: list[dict[str, Any]],
    predictions: list[PredictionResult],
    latencies: list[float],
) -> dict[str, Any]:
    """
    Compute standardized STAIR retrieval metrics from predictions and ground-truth records.
    """
    total = len(records)
    if total == 0:
        return {"total_questions": 0}

    raw_correct = 0
    end_to_end_correct = 0
    valid_leaf_count = 0

    by_type_total: Counter[str] = Counter()
    by_type_raw_correct: Counter[str] = Counter()
    by_type_e2e_correct: Counter[str] = Counter()

    per_example_results: list[dict[str, Any]] = []

    for rec, pred, lat in zip(records, predictions, latencies):
        gold_sid = rec.get("target_section_id") or rec.get("gold_section_id", "")
        q_type = rec.get("question_type", "unknown")
        by_type_total[q_type] += 1

        is_valid_leaf = pred.is_valid and not pred.fallback_used
        if is_valid_leaf:
            valid_leaf_count += 1

        is_e2e_match = pred.section_id == gold_sid
        is_raw_match = is_valid_leaf and is_e2e_match

        if is_raw_match:
            raw_correct += 1
            by_type_raw_correct[q_type] += 1
        if is_e2e_match:
            end_to_end_correct += 1
            by_type_e2e_correct[q_type] += 1

        per_example_results.append({
            "question_id": rec.get("question_id", ""),
            "question_type": q_type,
            "gold_section_id": gold_sid,
            "predicted_section_id": pred.section_id,
            "raw_match": is_raw_match,
            "end_to_end_match": is_e2e_match,
            "valid_leaf_prediction": is_valid_leaf,
            "fallback_used": pred.fallback_used,
            "latency_sec": round(lat, 4),
        })

    sorted_lats = sorted(latencies) if latencies else [0.0]
    p95_idx = min(len(sorted_lats) - 1, int(0.95 * len(sorted_lats)))

    accuracy_by_type = {}
    for qt, cnt in sorted(by_type_total.items()):
        accuracy_by_type[qt] = {
            "count": cnt,
            "raw_recall_at_1": round(by_type_raw_correct[qt] / cnt, 4),
            "end_to_end_accuracy": round(by_type_e2e_correct[qt] / cnt, 4),
        }

    return {
        "total_questions": total,
        "recall_at_1": round(raw_correct / total, 4),
        "valid_leaf_prediction_rate": round(valid_leaf_count / total, 4),
        "section_prediction_accuracy": round(end_to_end_correct / total, 4),
        "raw_correct_count": raw_correct,
        "end_to_end_correct_count": end_to_end_correct,
        "valid_leaf_count": valid_leaf_count,
        "accuracy_by_question_type": accuracy_by_type,
        "latency_seconds": {
            "mean": round(statistics.mean(sorted_lats), 4),
            "median": round(statistics.median(sorted_lats), 4),
            "p95": round(sorted_lats[p95_idx], 4),
        },
        "predictions": per_example_results,
    }


def evaluate_retriever(
    test_path: str | Path = "data/evaluation/questions.json",
    output_path: str | Path = "results/base_model_eval.json",
    model_path: Optional[str] = None,
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    load_model: bool = True,
    max_questions: Optional[int] = None,
) -> dict[str, Any]:
    """
    Run STAIRRetriever on `test_path` and save evaluation metrics to `output_path`.
    Pass `model_path=None` for zero-shot base model evaluation, or
    `model_path="models/stair-retriever"` for fine-tuned LoRA evaluation.
    """
    test_p = Path(test_path)
    if not test_p.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_p}")

    records = json.loads(test_p.read_text(encoding="utf-8"))
    if max_questions is not None:
        records = records[:max_questions]

    retriever = STAIRRetriever(
        model_path=model_path,
        base_model_name=base_model_name,
        load_model=load_model,
    )

    predictions: list[PredictionResult] = []
    latencies: list[float] = []

    logger.info(
        f"Evaluating {'fine-tuned' if model_path else 'zero-shot base'} model "
        f"on {len(records)} test questions..."
    )

    for idx, rec in enumerate(records):
        q = rec.get("question") or rec.get("query", "")
        t0 = time.perf_counter()
        pred = retriever.predict(q, temperature=0.0)
        latencies.append(time.perf_counter() - t0)
        predictions.append(pred)

        if (idx + 1) % 20 == 0 or (idx + 1) == len(records):
            logger.info(f"Evaluated {idx + 1}/{len(records)} questions.")

    metrics = compute_evaluation_metrics(records, predictions, latencies)
    metrics["model_type"] = "fine_tuned_lora" if model_path else "zero_shot_base"
    metrics["base_model_name"] = base_model_name
    metrics["adapter_path"] = model_path

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Saved evaluation results to {out_p}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="STAIR Test Set Evaluator")
    parser.add_argument("--test_path", type=str, default="data/evaluation/questions.json")
    parser.add_argument("--output_path", type=str, default="results/base_model_eval.json")
    parser.add_argument("--model_path", type=str, default=None, help="LoRA adapter path (omit for zero-shot base)")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--run", action="store_true", help="Actually load model weights and run inference")
    parser.add_argument("--max_questions", type=int, default=None)
    args = parser.parse_args()

    if not args.run:
        test_p = Path(args.test_path)
        n = len(json.loads(test_p.read_text(encoding="utf-8"))) if test_p.exists() else 0
        print(
            json.dumps(
                {
                    "status": "dry_run_ready",
                    "test_path": args.test_path,
                    "test_questions": n,
                    "output_path": args.output_path,
                    "model_path": args.model_path,
                    "base_model": args.base_model,
                },
                indent=2,
            )
        )
        return

    metrics = evaluate_retriever(
        test_path=args.test_path,
        output_path=args.output_path,
        model_path=args.model_path,
        base_model_name=args.base_model,
        load_model=True,
        max_questions=args.max_questions,
    )
    summary = {k: v for k, v in metrics.items() if k != "predictions"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
