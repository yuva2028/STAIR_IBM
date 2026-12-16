"""
tests/test_milestone3_dataset.py
────────────────────────────────
Unit and integration tests for Milestone 3 (STAIR Dataset Generation):
  - Corpus validation (chapters, leaf sections, section IDs, parent-child, pages)
  - Dataset schema validation
  - Missing source references & invalid section IDs
  - Duplicate & near-duplicate question detection
  - Section-aware split leakage detection
  - Missing / ungrounded answers
  - Citation / page validity
  - Verification of the generated textbook datasets on disk

Run with:
    pytest tests/test_milestone3_dataset.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from stair.dataset.generator import (
    REQUIRED_RECORD_FIELDS,
    DatasetGenerator,
    DatasetRecord,
    ExtractiveQuestionGenerator,
    detect_local_ollama,
    split_dataset_section_aware,
    verify_dataset_quality,
)
from stair.dataset.validator import (
    SectionRecord,
    load_and_validate_corpus,
    make_section_id,
)


# ── Synthetic Corpus Fixtures ────────────────────────────────────────────────

def _build_synthetic_sections() -> list[SectionRecord]:
    """Create 8 clean synthetic sections across 2 chapters."""
    return [
        SectionRecord(
            section_id=make_section_id(0, "Linear Regression"),
            index=0,
            title="Linear Regression",
            level=2,
            page=10,
            end_page=12,
            parent_title="Linear Neural Networks",
            chapter_title="Linear Neural Networks",
            hierarchy_path=["Linear Neural Networks", "Linear Regression"],
            source="native",
            text=(
                "Linear regression is a method for predicting a continuous target from input features. "
                "Training linear models requires minimizing squared error loss over observed examples."
            ),
            char_count=176,
        ),
        SectionRecord(
            section_id=make_section_id(1, "Stochastic Gradient Descent"),
            index=1,
            title="Stochastic Gradient Descent",
            level=2,
            page=13,
            end_page=15,
            parent_title="Linear Neural Networks",
            chapter_title="Linear Neural Networks",
            hierarchy_path=["Linear Neural Networks", "Stochastic Gradient Descent"],
            source="native",
            text=(
                "Stochastic gradient descent updates parameters using small minibatches rather than the full dataset. "
                "Using minibatches reduces computation per update because gradients are estimated on fewer samples."
            ),
            char_count=202,
        ),
        SectionRecord(
            section_id=make_section_id(2, "Softmax Regression"),
            index=2,
            title="Softmax Regression",
            level=2,
            page=16,
            end_page=18,
            parent_title="Linear Neural Networks",
            chapter_title="Linear Neural Networks",
            hierarchy_path=["Linear Neural Networks", "Softmax Regression"],
            source="native",
            text=(
                "Softmax regression is called multiclass classification when outputs represent discrete categories. "
                "The softmax operation converts raw logits into nonnegative probabilities summing to one."
            ),
            char_count=190,
        ),
        SectionRecord(
            section_id=make_section_id(3, "Hidden Layers"),
            index=3,
            title="Hidden Layers",
            level=2,
            page=20,
            end_page=22,
            parent_title="Multilayer Perceptrons",
            chapter_title="Multilayer Perceptrons",
            hierarchy_path=["Multilayer Perceptrons", "Hidden Layers"],
            source="native",
            text=(
                "Multilayer perceptrons stack hidden layers between inputs and outputs to model nonlinear functions. "
                "Activation functions are essential because linear compositions alone collapse into a single linear map."
            ),
            char_count=207,
        ),
        SectionRecord(
            section_id=make_section_id(4, "Dropout Regularization"),
            index=4,
            title="Dropout Regularization",
            level=2,
            page=23,
            end_page=25,
            parent_title="Multilayer Perceptrons",
            chapter_title="Multilayer Perceptrons",
            hierarchy_path=["Multilayer Perceptrons", "Dropout Regularization"],
            source="native",
            text=(
                "Dropout is a technique for regularizing neural networks by zeroing random activations during training. "
                "Unlike weight decay, dropout injects stochastic noise directly into intermediate representations."
            ),
            char_count=201,
        ),
        SectionRecord(
            section_id=make_section_id(5, "Weight Decay"),
            index=5,
            title="Weight Decay",
            level=2,
            page=26,
            end_page=28,
            parent_title="Multilayer Perceptrons",
            chapter_title="Multilayer Perceptrons",
            hierarchy_path=["Multilayer Perceptrons", "Weight Decay"],
            source="native",
            text=(
                "Weight decay penalizes large parameter norms to prevent models from overfitting noisy training samples. "
                "Regularizing parameters helps generalization when training data is limited."
            ),
            char_count=180,
        ),
    ]


def _make_valid_record(
    qid: str = "q_0001",
    sec: SectionRecord | None = None,
    split: str = "train",
    q_type: str = "definition",
) -> DatasetRecord:
    if sec is None:
        sec = _build_synthetic_sections()[0]
    sent = "Linear regression is a method for predicting a continuous target from input features."
    return DatasetRecord(
        question_id=qid,
        question="In Linear Neural Networks, what is Linear regression?",
        gold_answer=sent,
        gold_section_id=sec.section_id,
        gold_section_title=sec.title,
        chapter_title=sec.chapter_title,
        source_pages=[sec.page],
        question_type=q_type,
        supporting_context=sec.text,
        split=split,
    )


def _write_synthetic_corpus_files(tmp_path: Path) -> Path:
    """Create minimal document.json, toc.json, and sections.json on disk."""
    (tmp_path / "data" / "structures").mkdir(parents=True)
    (tmp_path / "data" / "processed").mkdir(parents=True)

    doc = {
        "title": "Synthetic Book",
        "total_pages": 30,
        "metadata": {},
        "children": [
            {
                "title": "Linear Neural Networks",
                "level": 1,
                "page": 10,
                "end_page": 18,
                "parent_title": None,
                "source": "native",
                "text": "",
                "children": [
                    {
                        "title": "Linear Regression",
                        "level": 2,
                        "page": 10,
                        "end_page": 12,
                        "parent_title": "Linear Neural Networks",
                        "source": "native",
                        "text": "Linear regression text.",
                        "children": [],
                    },
                    {
                        "title": "Softmax Regression",
                        "level": 2,
                        "page": 16,
                        "end_page": 18,
                        "parent_title": "Linear Neural Networks",
                        "source": "native",
                        "text": "Softmax regression text.",
                        "children": [],
                    },
                ],
            }
        ],
    }
    toc = {
        "title": "Synthetic Book",
        "total_pages": 30,
        "metadata": {},
        "children": [
            {
                "title": "Linear Neural Networks",
                "level": 1,
                "page": 10,
                "end_page": 18,
                "parent_title": None,
                "source": "native",
                "children": [
                    {
                        "title": "Linear Regression",
                        "level": 2,
                        "page": 10,
                        "end_page": 12,
                        "parent_title": "Linear Neural Networks",
                        "source": "native",
                        "children": [],
                    },
                    {
                        "title": "Softmax Regression",
                        "level": 2,
                        "page": 16,
                        "end_page": 18,
                        "parent_title": "Linear Neural Networks",
                        "source": "native",
                        "children": [],
                    },
                ],
            }
        ],
    }
    sections = [
        {
            "title": "Linear Regression",
            "level": 2,
            "page": 10,
            "end_page": 12,
            "parent_title": "Linear Neural Networks",
            "source": "native",
            "text": "Linear regression is a supervised learning method.",
            "char_count": 50,
        },
        {
            "title": "Softmax Regression",
            "level": 2,
            "page": 16,
            "end_page": 18,
            "parent_title": "Linear Neural Networks",
            "source": "native",
            "text": "Softmax regression handles multiclass classification.",
            "char_count": 53,
        },
    ]
    (tmp_path / "data" / "structures" / "document.json").write_text(
        json.dumps(doc), encoding="utf-8"
    )
    (tmp_path / "data" / "processed" / "toc.json").write_text(
        json.dumps(toc), encoding="utf-8"
    )
    (tmp_path / "data" / "processed" / "sections.json").write_text(
        json.dumps(sections), encoding="utf-8"
    )
    return tmp_path


# ============================================================================
# 1. Corpus Validation
# ============================================================================

class TestCorpusValidation:

    def test_valid_synthetic_corpus(self, tmp_path):
        root = _write_synthetic_corpus_files(tmp_path)
        sections, report = load_and_validate_corpus(project_root=root)
        assert report.is_valid
        assert report.n_chapters == 1
        assert report.n_leaf_sections == 2
        assert len(sections) == 2
        assert sections[0].section_id.startswith("sec_0001_")
        assert sections[0].chapter_title == "Linear Neural Networks"

    def test_detects_empty_section(self, tmp_path):
        root = _write_synthetic_corpus_files(tmp_path)
        sec_path = root / "data" / "processed" / "sections.json"
        secs = json.loads(sec_path.read_text(encoding="utf-8"))
        secs[0]["text"] = "   "
        sec_path.write_text(json.dumps(secs), encoding="utf-8")

        _, report = load_and_validate_corpus(project_root=root)
        assert not report.is_valid
        assert len(report.empty_sections) == 1

    def test_detects_invalid_page_range(self, tmp_path):
        root = _write_synthetic_corpus_files(tmp_path)
        sec_path = root / "data" / "processed" / "sections.json"
        secs = json.loads(sec_path.read_text(encoding="utf-8"))
        secs[0]["end_page"] = 9999  # exceeds total_pages=30
        sec_path.write_text(json.dumps(secs), encoding="utf-8")

        _, report = load_and_validate_corpus(project_root=root)
        assert not report.is_valid
        assert len(report.invalid_page_ranges) == 1

    def test_section_ids_unique_even_for_duplicate_titles(self):
        id1 = make_section_id(0, "Training")
        id2 = make_section_id(15, "Training")
        assert id1 != id2


# ============================================================================
# 2. Dataset Schema & Quality Control
# ============================================================================

class TestDatasetQualityControl:

    def test_required_schema_fields_present(self):
        rec = _make_valid_record()
        d = rec.to_dict()
        for field_name in REQUIRED_RECORD_FIELDS:
            assert field_name in d, f"Missing required field: {field_name}"
        assert d["target_section_id"] == d["gold_section_id"]
        assert d["target_section_title"] == d["gold_section_title"]
        assert d["query"] == d["question"]

    def test_valid_record_passes_quality_check(self):
        secs = _build_synthetic_sections()
        rec = _make_valid_record(sec=secs[0])
        issues = verify_dataset_quality([rec], secs)
        assert issues == []

    def test_missing_source_references_detected(self):
        secs = _build_synthetic_sections()
        rec = _make_valid_record(sec=secs[0])
        rec.supporting_context = ""
        rec.source_pages = []
        issues = verify_dataset_quality([rec], secs)
        assert any("supporting_context" in i for i in issues)
        assert any("source_pages" in i for i in issues)

    def test_invalid_section_id_detected(self):
        secs = _build_synthetic_sections()
        rec = _make_valid_record(sec=secs[0])
        rec.gold_section_id = "sec_9999_fabricated"
        rec.source_section_ids = ["sec_9999_fabricated"]
        issues = verify_dataset_quality([rec], secs)
        assert any("invalid gold_section_id" in i for i in issues)

    def test_missing_answer_detected(self):
        secs = _build_synthetic_sections()
        rec = _make_valid_record(sec=secs[0])
        rec.gold_answer = ""
        issues = verify_dataset_quality([rec], secs)
        assert any("gold_answer" in i for i in issues)

    def test_ungrounded_fabricated_answer_detected(self):
        secs = _build_synthetic_sections()
        rec = _make_valid_record(sec=secs[0])
        rec.gold_answer = "This fabricated answer does not exist in the textbook."
        issues = verify_dataset_quality([rec], secs)
        assert any("not grounded" in i for i in issues)

    def test_invalid_citation_page_detected(self):
        secs = _build_synthetic_sections()
        rec = _make_valid_record(sec=secs[0])  # valid range: 10..12
        rec.source_pages = [999]
        issues = verify_dataset_quality([rec], secs)
        assert any("out-of-range source_pages" in i for i in issues)

    def test_duplicate_questions_detected(self):
        secs = _build_synthetic_sections()
        r1 = _make_valid_record(qid="q_0001", sec=secs[0], split="train")
        r2 = _make_valid_record(qid="q_0002", sec=secs[1], split="test")
        r2.question = r1.question  # exact duplicate across splits
        r2.gold_answer = "Stochastic gradient descent updates parameters using small minibatches rather than the full dataset."
        r2.supporting_context = secs[1].text
        issues = verify_dataset_quality([r1, r2], secs)
        assert any("Duplicate normalized question" in i for i in issues)


# ============================================================================
# 3. Section-Aware Split & Leakage Prevention
# ============================================================================

class TestSectionAwareSplitting:

    def test_split_leakage_detected_by_verifier(self):
        secs = _build_synthetic_sections()
        r1 = _make_valid_record(qid="q_0001", sec=secs[0], split="train")
        r2 = _make_valid_record(qid="q_0002", sec=secs[0], split="test")
        r2.question = "What does linear regression minimize during training?"
        r2.gold_answer = "Training linear models requires minimizing squared error loss over observed examples."
        issues = verify_dataset_quality([r1, r2], secs)
        assert any("Split leakage" in i for i in issues)

    def test_section_aware_splitter_prevents_leakage(self):
        secs = _build_synthetic_sections()
        # Two questions share secs[0] -> must land in the same split
        r1 = _make_valid_record(qid="q_0001", sec=secs[0], q_type="definition")
        r2 = _make_valid_record(qid="q_0002", sec=secs[0], q_type="factual")
        r2.question = "What loss does training linear models minimize?"
        r2.gold_answer = "Training linear models requires minimizing squared error loss over observed examples."

        r3 = _make_valid_record(qid="q_0003", sec=secs[1], q_type="comparison")
        r3.question = "How does SGD differ from full-batch updates?"
        r3.gold_answer = "Stochastic gradient descent updates parameters using small minibatches rather than the full dataset."
        r3.supporting_context = secs[1].text

        r4 = _make_valid_record(qid="q_0004", sec=secs[3], q_type="conceptual")
        r4.question = "Why are activation functions essential in MLPs?"
        r4.gold_answer = "Activation functions are essential because linear compositions alone collapse into a single linear map."
        r4.supporting_context = secs[3].text

        r5 = _make_valid_record(qid="q_0005", sec=secs[4], q_type="definition")
        r5.question = "What is dropout in neural networks?"
        r5.gold_answer = "Dropout is a technique for regularizing neural networks by zeroing random activations during training."
        r5.supporting_context = secs[4].text

        records = [r1, r2, r3, r4, r5]
        splits = split_dataset_section_aware(records, secs)
        all_split_recs = splits["train"] + splits["validation"] + splits["test"]
        assert r1.split == r2.split
        issues = verify_dataset_quality(all_split_recs, secs)
        assert issues == []


# ============================================================================
# 4. Generator & Offline Ollama Fallback
# ============================================================================

class TestDatasetGenerator:

    def test_synthetic_extractive_generation(self):
        secs = _build_synthetic_sections()
        gen = DatasetGenerator(secs, mode="extractive")
        quotas = {
            "definition": 1,
            "comparison": 1,
            "conceptual": 1,
            "factual": 1,
            "multi_section": 1,
        }
        splits, issues = gen.run(quotas=quotas)
        total = len(splits["train"]) + len(splits["validation"]) + len(splits["test"])
        assert total == 5
        assert issues == []

    def test_ollama_mode_raises_when_unavailable(self):
        secs = _build_synthetic_sections()
        # Use unreachable closed port to simulate absent Ollama cleanly
        gen = DatasetGenerator(
            secs, mode="ollama", ollama_base_url="http://127.0.0.1:59999"
        )
        with pytest.raises(RuntimeError, match="unavailable"):
            gen.run()

    def test_detect_local_ollama_returns_none_when_offline(self):
        assert detect_local_ollama(base_url="http://127.0.0.1:59999", timeout=0.5) is None


# ============================================================================
# 5. Generated Textbook Output Files Verification
# ============================================================================

class TestGeneratedTextbookDatasets:
    """Validate the actual Milestone 3 datasets produced from Dive into Deep Learning."""

    def test_generated_files_exist_and_pass_quality_control(self):
        root = Path(__file__).resolve().parent.parent
        train_p = root / "data" / "datasets" / "stair_train.json"
        val_p = root / "data" / "datasets" / "stair_validation.json"
        eval_p = root / "data" / "evaluation" / "questions.json"

        # If expanded dataset is active in main directory, verify baseline via backup_v1
        backup_p = root / "data" / "datasets" / "backup_v1" / "stair_train.json"
        if backup_p.exists():
            train_p = backup_p
            val_p = root / "data" / "datasets" / "backup_v1" / "stair_validation.json"
            eval_p = root / "data" / "datasets" / "backup_v1" / "evaluation_questions.json"

        assert train_p.exists(), f"Missing {train_p}"
        assert val_p.exists(), f"Missing {val_p}"
        assert eval_p.exists(), f"Missing {eval_p}"

        train_data = json.loads(train_p.read_text(encoding="utf-8"))
        val_data = json.loads(val_p.read_text(encoding="utf-8"))
        eval_data = json.loads(eval_p.read_text(encoding="utf-8"))

        assert len(train_data) == 70
        assert len(val_data) == 10
        assert len(eval_data) == 20

        assert all(r["split"] == "train" for r in train_data)
        assert all(r["split"] == "validation" for r in val_data)
        assert all(r["split"] == "test" for r in eval_data)

        sections, report = load_and_validate_corpus(project_root=root)
        assert report.is_valid

        all_records = [
            DatasetRecord(
                question_id=r["question_id"],
                question=r["question"],
                gold_answer=r["gold_answer"],
                gold_section_id=r["gold_section_id"],
                gold_section_title=r["gold_section_title"],
                chapter_title=r["chapter_title"],
                source_pages=r["source_pages"],
                question_type=r["question_type"],
                supporting_context=r["supporting_context"],
                split=r["split"],
                target_section_id=r["target_section_id"],
                target_section_title=r["target_section_title"],
                source_section_ids=r["source_section_ids"],
                hierarchy_path=r["hierarchy_path"],
                generation_method=r["generation_method"],
            )
            for r in (train_data + val_data + eval_data)
        ]

        issues = verify_dataset_quality(all_records, sections)
        assert issues == []
