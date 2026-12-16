"""
tests/test_stair_core.py
────────────────────────
Comprehensive unit and integration tests for STAIR core modules:
- ToCSerializer (hierarchical indented outline & flat leaf catalog)
- STAIRDatasetBuilder (STAIRExample schema, grounding, section-aware splitting)
- STAIRTrainer & STAIRTrainerConfig (configuration, ChatML prompt formatting, dry-run safety)
- STAIRRetriever & PredictionResult (output parsing, strict validation, hallucination fallback)
- SectionFetcher & FetchedSection (text retrieval, page numbers, metadata, citations)

Run with:
    pytest tests/test_stair_core.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


HAS_TORCH = _torch_available()
requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch DLL blocked by OS policy")

from src.stair.dataset_builder import STAIRDatasetBuilder, STAIRExample, ToCSerializer
from src.stair.retriever import PredictionResult, STAIRRetriever
from src.stair.section_fetcher import FetchedSection, SectionFetcher
from src.stair.train import STAIRTrainer, STAIRTrainerConfig, format_stair_prompt


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_toc_data() -> dict[str, Any]:
    return {
        "title": "Deep Learning Textbook",
        "children": [
            {
                "title": "Introduction",
                "level": 1,
                "page": 1,
                "children": [
                    {
                        "title": "Machine Learning",
                        "level": 2,
                        "page": 5,
                        "section_id": "sec_0001_machine_learning",
                        "children": [],
                    },
                    {
                        "title": "Deep Learning Overview",
                        "level": 2,
                        "page": 12,
                        "section_id": "sec_0002_deep_learning_overview",
                        "children": [],
                    },
                ],
            },
            {
                "title": "Linear Neural Networks",
                "level": 1,
                "page": 25,
                "children": [
                    {
                        "title": "Linear Regression",
                        "level": 2,
                        "page": 28,
                        "section_id": "sec_0003_linear_regression",
                        "children": [],
                    }
                ],
            },
        ],
    }


@pytest.fixture
def sample_sections_data() -> list[dict[str, Any]]:
    return [
        {
            "section_id": "sec_0001_machine_learning",
            "title": "Machine Learning",
            "parent_title": "Introduction",
            "chapter_title": "Introduction",
            "page": 5,
            "end_page": 11,
            "text": (
                "Machine learning is the study of computer algorithms that improve automatically through experience. "
                "Supervised learning trains a model on input-output pairs to predict outcomes on unseen data. "
                "Unsupervised learning discovers hidden patterns in data without explicit labels."
            ),
            "char_count": 277,
            "source": "native",
        },
        {
            "section_id": "sec_0002_deep_learning_overview",
            "title": "Deep Learning Overview",
            "parent_title": "Introduction",
            "chapter_title": "Introduction",
            "page": 12,
            "end_page": 24,
            "text": (
                "Deep learning models use multiple layers to progressively extract higher-level features from raw input. "
                "Neural networks with many layers can represent complex functions through composition of simple non-linearities."
            ),
            "char_count": 222,
            "source": "native",
        },
        {
            "section_id": "sec_0003_linear_regression",
            "title": "Linear Regression",
            "parent_title": "Linear Neural Networks",
            "chapter_title": "Linear Neural Networks",
            "page": 28,
            "end_page": 35,
            "text": (
                "Linear regression is a regression model that estimates the relationship between a scalar response and explanatory variables. "
                "We optimize model weights by minimizing the mean squared error loss function using gradient descent."
            ),
            "char_count": 253,
            "source": "native",
        },
    ]


# ---------------------------------------------------------------------------
# Test ToCSerializer
# ---------------------------------------------------------------------------


class TestToCSerializer:
    def test_indented_outline_formatting(self, sample_toc_data: dict[str, Any]):
        outline = ToCSerializer.to_indented_outline(
            sample_toc_data, include_pages=True, include_section_ids=True
        )
        assert "- Introduction (p. 1)" in outline
        assert "  - Machine Learning [sec_0001_machine_learning] (p. 5)" in outline
        assert "  - Deep Learning Overview [sec_0002_deep_learning_overview] (p. 12)" in outline
        assert "- Linear Neural Networks (p. 25)" in outline
        assert "  - Linear Regression [sec_0003_linear_regression] (p. 28)" in outline

    def test_indented_outline_without_ids(self, sample_toc_data: dict[str, Any]):
        outline = ToCSerializer.to_indented_outline(
            sample_toc_data, include_pages=True, include_section_ids=False
        )
        assert "- Introduction (p. 1)" in outline
        assert "  - Machine Learning (p. 5)" in outline
        assert "[sec_" not in outline

    def test_leaf_catalog_formatting(self, sample_sections_data: list[dict[str, Any]]):
        catalog = ToCSerializer.to_leaf_catalog(
            sample_sections_data, include_chapter=True, include_pages=True
        )
        assert "[sec_0001_machine_learning]" in catalog
        assert "Chapter: Introduction | Section: Machine Learning (pp. 5-11)" in catalog
        assert "[sec_0003_linear_regression]" in catalog
        assert "Chapter: Linear Neural Networks | Section: Linear Regression (pp. 28-35)" in catalog


# ---------------------------------------------------------------------------
# Test STAIRDatasetBuilder & STAIRExample
# ---------------------------------------------------------------------------


class TestSTAIRDatasetBuilder:
    def test_stair_example_serialization(self):
        example = STAIRExample(
            question_id="q_0001",
            question="What is supervised learning?",
            target_section_id="sec_0001_machine_learning",
            target_section_title="Machine Learning",
            chapter_title="Introduction",
            source_pages=[5, 6],
            question_type="definition",
            gold_answer="Supervised learning trains a model on input-output pairs.",
            supporting_context="Supervised learning trains a model on input-output pairs to predict outcomes.",
            split="train",
            hierarchy_path=["Introduction", "Machine Learning"],
        )
        d = example.to_dict()
        assert d["question_id"] == "q_0001"
        assert d["target_section_id"] == "sec_0001_machine_learning"
        assert d["split"] == "train"

        reconstructed = STAIRExample.from_dict(d)
        assert reconstructed.question_id == example.question_id
        assert reconstructed.target_section_id == example.target_section_id
        assert reconstructed.gold_answer == example.gold_answer
        assert reconstructed.source_pages == [5, 6]

    def test_section_aware_split_unseen_mode(self, tmp_path: Path, sample_sections_data: list[dict[str, Any]], sample_toc_data: dict[str, Any]):
        extended_sections: list[dict[str, Any]] = []
        for i in range(10):
            base = sample_sections_data[i % len(sample_sections_data)]
            item = dict(base)
            item["section_id"] = f"sec_{i+1:04d}_{item['title'].lower().replace(' ', '_')}"
            extended_sections.append(item)

        toc_file = tmp_path / "toc.json"
        toc_file.write_text(json.dumps(sample_toc_data), encoding="utf-8")
        sections_file = tmp_path / "sections.json"
        sections_file.write_text(json.dumps(extended_sections), encoding="utf-8")
        registry_file = tmp_path / "section_registry.json"
        registry_file.write_text(json.dumps(extended_sections), encoding="utf-8")

        builder = STAIRDatasetBuilder(
            sections_path=str(sections_file),
            toc_path=str(toc_file),
            registry_path=str(registry_file),
        )
        examples, _ = builder.generate_examples(min_section_chars=50, total_target=20)
        assert len(examples) > 0

        # Unseen section split: sections are disjoint across splits
        splits = builder.split_data(examples, split_mode="unseen_section", train_ratio=0.7, val_ratio=0.1, test_ratio=0.2)
        train_sec_ids = {e.target_section_id for e in splits["train"]}
        val_sec_ids = {e.target_section_id for e in splits["validation"]}
        test_sec_ids = {e.target_section_id for e in splits["test"]}

        assert len(train_sec_ids.intersection(val_sec_ids)) == 0
        assert len(train_sec_ids.intersection(test_sec_ids)) == 0
        assert len(val_sec_ids.intersection(test_sec_ids)) == 0

    def test_within_section_split_coverage_and_no_leakage(self, tmp_path: Path, sample_sections_data: list[dict[str, Any]], sample_toc_data: dict[str, Any]):
        extended_sections: list[dict[str, Any]] = []
        for i in range(6):
            base = sample_sections_data[i % len(sample_sections_data)]
            item = dict(base)
            item["section_id"] = f"sec_{i+1:04d}_{item['title'].lower().replace(' ', '_')}"
            extended_sections.append(item)

        toc_file = tmp_path / "toc.json"
        toc_file.write_text(json.dumps(sample_toc_data), encoding="utf-8")
        sections_file = tmp_path / "sections.json"
        sections_file.write_text(json.dumps(extended_sections), encoding="utf-8")
        registry_file = tmp_path / "section_registry.json"
        registry_file.write_text(json.dumps(extended_sections), encoding="utf-8")

        builder = STAIRDatasetBuilder(
            sections_path=str(sections_file),
            toc_path=str(toc_file),
            registry_path=str(registry_file),
        )
        examples, _ = builder.generate_examples(min_section_chars=50, max_questions_per_section=5)
        assert len(examples) > 0
        splits = builder.split_data(examples, split_mode="within_section", train_ratio=0.7, val_ratio=0.1, test_ratio=0.2)

        # 1. Every eligible section must have at least one question in train
        all_sids = {e.target_section_id for e in examples}
        train_sids = {e.target_section_id for e in splits["train"]}
        assert all_sids == train_sids

        # 2. Zero duplicate questions across splits
        train_qs = {e.question.strip().lower() for e in splits["train"]}
        val_qs = {e.question.strip().lower() for e in splits["validation"]}
        test_qs = {e.question.strip().lower() for e in splits["test"]}

        assert len(train_qs.intersection(val_qs)) == 0
        assert len(train_qs.intersection(test_qs)) == 0
        assert len(val_qs.intersection(test_qs)) == 0

        # 3. Quality control passes
        issues = builder.verify_quality(splits)
        assert len(issues) == 0



# ---------------------------------------------------------------------------
# Test STAIRTrainerConfig & Prompt Formatting
# ---------------------------------------------------------------------------


class TestSTAIRTrainerConfigAndPrompts:
    def test_config_defaults(self):
        cfg = STAIRTrainerConfig()
        assert cfg.base_model_name == "Qwen/Qwen2.5-0.5B-Instruct"
        assert cfg.lora_r == 16
        assert cfg.lora_alpha == 32
        assert "q_proj" in cfg.target_modules
        assert "v_proj" in cfg.target_modules

    def test_config_serialization(self):
        cfg = STAIRTrainerConfig(learning_rate=1e-4, num_train_epochs=5)
        d = cfg.to_dict()
        assert d["learning_rate"] == 1e-4
        assert d["num_train_epochs"] == 5

        cfg2 = STAIRTrainerConfig.from_dict(d)
        assert cfg2.learning_rate == 1e-4
        assert cfg2.num_train_epochs == 5

    def test_format_stair_prompt_inference(self):
        prompt = format_stair_prompt(
            question="What is gradient descent?",
            toc_text="- Linear Neural Networks (p. 25)\n  - Linear Regression [sec_0003] (p. 28)",
        )
        assert "<|im_start|>system" in prompt
        assert "What is gradient descent?" in prompt
        assert "- Linear Neural Networks (p. 25)" in prompt
        assert "<|im_start|>assistant\n" in prompt
        assert prompt.endswith("<|im_start|>assistant\n")

    def test_format_stair_prompt_training(self):
        # V3 aligned format: alias only, no title regeneration, no canonical ID instruction
        v3_prompt = format_stair_prompt(
            question="What is gradient descent?",
            toc_text="25 Linear Neural Networks:\n  28 AC Linear Regression",
            target_section_id="AC",
            use_alias_format=True,
        )
        assert "Target Section Alias: AC<|im_end|>" in v3_prompt
        assert "Do not generate canonical section IDs" in v3_prompt
        assert "Target Section Title:" not in v3_prompt

        # Legacy V1/V2 format compatibility
        legacy_prompt = format_stair_prompt(
            question="What is gradient descent?",
            toc_text="- Linear Neural Networks",
            target_section_id="sec_0003_linear_regression",
            target_section_title="Linear Regression",
            use_alias_format=False,
        )
        assert "Target Section ID: sec_0003_linear_regression" in legacy_prompt
        assert "Target Section Title: Linear Regression" in legacy_prompt
        assert legacy_prompt.endswith("<|im_end|>")

    def test_dry_run_safety(self):
        trainer = STAIRTrainer()
        # Verify trainer does not automatically run unless run_training() is called
        assert trainer.model is None
        assert trainer.tokenizer is None
        res = trainer.train(dry_run=True)
        assert res["status"] == "dry_run_completed"
        assert res["train_samples"] == 393
        assert res["val_samples"] == 57

    def test_trainer_config_t4_and_no_truncation_defaults(self):
        cfg = STAIRTrainerConfig()
        assert cfg.output_dir == "models/stair-retriever-v3"
        assert cfg.use_compact_toc is True
        assert cfg.use_alias_targets is True
        assert cfg.max_seq_length >= 12288
        assert cfg.per_device_train_batch_size == 1
        assert cfg.gradient_accumulation_steps == 8
        assert cfg.gradient_checkpointing is True
        assert cfg.gradient_checkpointing_mode == "partial"
        assert cfg.load_best_model_at_end is True
        assert cfg.evaluation_strategy == "steps"
        assert cfg.save_strategy == "steps"
        assert cfg.save_steps == 10
        assert cfg.eval_steps == 10
        assert cfg.num_train_epochs == 1

    def test_assistant_label_masking_and_no_silent_truncation(self):
        from src.stair.train import tokenize_with_assistant_masking

        class _DummyTok:
            pad_token_id = 0
            def encode(self, text, add_special_tokens=False):
                return [ord(w[0]) % 100 + 1 for w in text.split()]

        tok = _DummyTok()
        id_map = {"sec_0140_dropout": "DQ"}
        item = tokenize_with_assistant_masking(
            tok,
            question="What is dropout?",
            toc_text="190 DQ Dropout",
            target_section_id="sec_0140_dropout",
            target_section_title="Dropout",
            max_seq_length=500,
            id_to_alias=id_map,
            use_alias_targets=True,
        )
        assert len(item["input_ids"]) == len(item["labels"])
        assert item["labels"][0] == -100
        assert any(l != -100 for l in item["labels"])

        # Explicit error when canonical ID lacks a registered alias
        with pytest.raises(ValueError, match="does not have a registered alias"):
            tokenize_with_assistant_masking(
                tok, "Q", "ToC", "sec_missing_999", id_to_alias=id_map, max_seq_length=500
            )

        with pytest.raises(ValueError, match="silently truncate"):
            tokenize_with_assistant_masking(
                tok, "Q", "ToC " * 200, "sec_0140_dropout", id_to_alias=id_map, max_seq_length=50
            )

        # Boundary-merging tokenizer check: prompt_ids must still become exact prefix!
        class _BoundaryMergeTok:
            pad_token_id = 0
            def encode(self, text, add_special_tokens=False):
                # Intentionally alter trailing token if 'assistant\nTarget' crosses boundary
                if "assistant\nTarget" in text:
                    return [999, 888, 777]
                return [ord(w[0]) % 100 + 1 for w in text.split()]

        mtok = _BoundaryMergeTok()
        m_item = tokenize_with_assistant_masking(
            mtok, "What?", "190 DQ Dropout", "sec_0140_dropout", id_to_alias=id_map, max_seq_length=500
        )
        p_ids = mtok.encode(
            format_stair_prompt("What?", "190 DQ Dropout", use_alias_format=True),
            add_special_tokens=False,
        )
        assert m_item["input_ids"][: len(p_ids)] == p_ids
        assert all(l == -100 for l in m_item["labels"][: len(p_ids)])
        assert all(l != -100 for l in m_item["labels"][len(p_ids) :])

    @requires_torch
    def test_data_collator_padding_with_torch(self):
        from src.stair.train import STAIRDataCollator

        collator = STAIRDataCollator(pad_token_id=0)
        batch = collator([
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, -100, 3]},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 5]},
        ])
        assert batch["input_ids"].shape == (2, 3)
        assert batch["labels"][1, 2].item() == -100

    def test_evaluation_metrics_computation(self):
        from src.stair.evaluate import compute_evaluation_metrics

        records = [
            {"question_id": "q1", "question_type": "factual", "target_section_id": "sec_1"},
            {"question_id": "q2", "question_type": "reasoning", "target_section_id": "sec_2"},
        ]
        preds = [
            PredictionResult(section_id="sec_1", section_title="S1", is_valid=True, fallback_used=False),
            PredictionResult(section_id="sec_2", section_title="S2", is_valid=False, fallback_used=True),
        ]
        m = compute_evaluation_metrics(records, preds, [0.5, 1.5])
        assert m["total_questions"] == 2
        assert m["recall_at_1"] == 0.5
        assert m["valid_leaf_prediction_rate"] == 0.5
        assert m["section_prediction_accuracy"] == 1.0
        assert m["latency_seconds"]["mean"] == 1.0

    def test_colab_notebook_valid_json(self):
        nb_path = Path("notebooks/stair_qwen_lora_colab.ipynb")
        assert nb_path.exists()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert len(nb["cells"]) >= 13

    def test_detect_gpu_precision_t4_vs_ampere(self, monkeypatch):
        from types import SimpleNamespace
        from src.stair.train import detect_gpu_precision

        fake_cuda = SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda: (7, 5),
            is_bf16_supported=lambda: True,
        )
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
        assert detect_gpu_precision() == (True, False)

        fake_cuda.get_device_capability = lambda: (8, 0)
        assert detect_gpu_precision() == (False, True)

    def test_selective_loss_mathematical_equivalence_numpy(self):
        import numpy as np

        rng = np.random.default_rng(42)
        B, L, H, V = 2, 7, 8, 19
        hidden = rng.normal(size=(B, L, H)).astype(np.float32)
        lm_head = rng.normal(size=(H, V)).astype(np.float32)
        labels = np.array([
            [-100, -100, -100, 4, 5, 6, 7],
            [-100, -100, 10, 11, 12, -100, -100],
        ])

        def _ce(logits_2d, targets_1d):
            m = logits_2d.max(axis=-1, keepdims=True)
            exp = np.exp(logits_2d - m)
            probs = exp / exp.sum(axis=-1, keepdims=True)
            return float(-np.log(probs[np.arange(len(targets_1d)), targets_1d]).mean())

        # A. Full logits causal CE
        full_logits = hidden @ lm_head
        s_logits = full_logits[:, :-1, :].reshape(-1, V)
        s_labels = labels[:, 1:].reshape(-1)
        valid = s_labels != -100
        expected_loss = _ce(s_logits[valid], s_labels[valid])

        # B. Selective assistant-only CE (never computes full [B, L, V])
        sel_hidden = hidden[:, :-1, :][labels[:, 1:] != -100]
        sel_targets = labels[:, 1:][labels[:, 1:] != -100]
        sel_logits = sel_hidden @ lm_head
        assert sel_logits.shape == (7, V)
        sel_loss = _ce(sel_logits, sel_targets)
        assert np.isclose(sel_loss, expected_loss, atol=1e-6)

    @requires_torch
    def test_selective_assistant_loss_matches_full_causal_ce_and_propagates_grads(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from types import SimpleNamespace
        from src.stair.train import compute_assistant_only_loss, build_selective_loss_trainer_class

        torch.manual_seed(42)
        vocab_size, hidden_size = 37, 16

        class _TinyBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(vocab_size, hidden_size)
                self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
                # Simulated frozen base + trainable LoRA weights
                self.proj.weight.requires_grad_(False)
                self.lora_A = nn.Parameter(torch.randn(hidden_size, 4) * 0.02)
                self.lora_B = nn.Parameter(torch.randn(4, hidden_size) * 0.02)

            def forward(self, input_ids, attention_mask=None, use_cache=False, output_attentions=False, return_dict=True):
                h = self.embed(input_ids)
                if attention_mask is not None:
                    h = h * attention_mask.unsqueeze(-1)
                out = self.proj(h) + (h @ self.lora_A) @ self.lora_B
                return SimpleNamespace(last_hidden_state=out)

        class _TinyCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _TinyBackbone()
                self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
                self.config = SimpleNamespace(vocab_size=vocab_size)

        class _TinyPeftWrapper(nn.Module):
            def __init__(self, base):
                super().__init__()
                self._base = base

            def get_base_model(self):
                return self._base

        peft_model = _TinyPeftWrapper(_TinyCausalLM())

        # Batch of 2 with prompt (-100), assistant tokens, and padding (-100)
        input_ids = torch.tensor([
            [1, 2, 3, 4, 5, 6, 7],
            [8, 9, 10, 11, 12, 0, 0],
        ], dtype=torch.long)
        attention_mask = torch.tensor([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 0, 0],
        ], dtype=torch.long)
        labels = torch.tensor([
            [-100, -100, -100, 4, 5, 6, 7],      # 4 assistant targets
            [-100, -100, 10, 11, 12, -100, -100], # 3 assistant targets + 2 pad
        ], dtype=torch.long)

        # A. Standard full-sequence causal cross-entropy
        base_lm = peft_model.get_base_model()
        full_hidden = base_lm.model(input_ids, attention_mask=attention_mask).last_hidden_state
        full_logits = base_lm.lm_head(full_hidden)
        shift_logits = full_logits[:, :-1, :].contiguous().view(-1, vocab_size).float()
        shift_labels = labels[:, 1:].contiguous().view(-1)
        expected_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

        # B. Selective assistant-only loss
        sel_loss, details = compute_assistant_only_loss(
            peft_model, input_ids, attention_mask, labels, return_details=True
        )
        assert torch.allclose(sel_loss, expected_loss, atol=1e-5)
        assert details["num_target_tokens"] == 7
        assert details["selective_logits_shape"] == (7, vocab_size)

        # Verify gradient propagation to LoRA & lm_head
        sel_loss.backward()
        assert base_lm.model.lora_A.grad is not None and torch.isfinite(base_lm.model.lora_A.grad).all()
        assert base_lm.model.lora_B.grad is not None and torch.isfinite(base_lm.model.lora_B.grad).all()
        assert base_lm.lm_head.weight.grad is not None

        # Verify empty target positions (-100 everywhere) handled cleanly
        empty_labels = torch.full_like(labels, -100)
        zero_loss, empty_details = compute_assistant_only_loss(
            peft_model, input_ids, attention_mask, empty_labels, return_details=True
        )
        assert zero_loss.item() == 0.0
        assert empty_details["selective_logits_shape"] == (0, vocab_size)
        zero_loss.backward()

        # Verify custom Trainer class exposes compute_loss and prediction_step
        class _DummyTrainer:
            def compute_loss_context_manager(self):
                from contextlib import nullcontext
                return nullcontext()
            def _prepare_inputs(self, inputs):
                return inputs

        TrainerCls = build_selective_loss_trainer_class(base_trainer_cls=_DummyTrainer)
        assert hasattr(TrainerCls, "compute_loss")
        assert hasattr(TrainerCls, "prediction_step")
        inst = TrainerCls()
        loss_val = inst.compute_loss(peft_model, {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels})
        assert torch.allclose(loss_val, expected_loss, atol=1e-5)
        pred_loss, pred_logits, pred_labels = inst.prediction_step(
            peft_model, {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}, prediction_loss_only=True
        )
        assert torch.allclose(pred_loss, expected_loss, atol=1e-5)
        assert pred_logits is None and pred_labels is None

    def test_training_arguments_transformers_5_22_1_compatibility(self):
        from src.stair.train import STAIRTrainerConfig, build_training_arguments_kwargs

        cfg = STAIRTrainerConfig(
            fp16=True, bf16=False, warmup_ratio=0.05, num_train_epochs=3, save_steps=10, eval_steps=10
        )

        # 1. Transformers 5.22.1: warmup_ratio unsupported, warmup_steps & eval_strategy supported
        v5_params = {"output_dir", "eval_strategy", "warmup_steps", "fp16", "bf16"}
        kw_v5 = build_training_arguments_kwargs(
            cfg, train_dataset_len=393, ta_params=v5_params, transformers_version="5.22.1"
        )
        assert "warmup_ratio" not in kw_v5
        assert kw_v5["warmup_steps"] == 0.05
        assert isinstance(kw_v5["warmup_steps"], float)
        assert kw_v5["eval_strategy"] == "steps"
        assert kw_v5["save_steps"] == 10
        assert kw_v5["eval_steps"] == 10
        assert "evaluation_strategy" not in kw_v5
        assert kw_v5["fp16"] is True and kw_v5["bf16"] is False
        assert kw_v5["prediction_loss_only"] is True

        # 2. Legacy Transformers 4.x with warmup_ratio & evaluation_strategy
        v4_params = {"output_dir", "evaluation_strategy", "warmup_ratio", "warmup_steps"}
        kw_v4 = build_training_arguments_kwargs(
            cfg, train_dataset_len=393, ta_params=v4_params, transformers_version="4.40.0"
        )
        assert kw_v4["warmup_ratio"] == 0.05
        assert kw_v4["evaluation_strategy"] == "steps"

        # 3. Older version without warmup_ratio -> integer warmup_steps from dataset size
        # 393 / (1 * 8) = 50 steps/epoch * 3 epochs = 150 total steps; round(150 * 0.05) = 8
        old_no_ratio_params = {"output_dir", "evaluation_strategy", "warmup_steps"}
        kw_old = build_training_arguments_kwargs(
            cfg, train_dataset_len=393, ta_params=old_no_ratio_params, transformers_version="4.30.0"
        )
        assert "warmup_ratio" not in kw_old
        assert isinstance(kw_old["warmup_steps"], int)
        assert kw_old["warmup_steps"] == 8

    def test_checkpoint_recovery_local_and_drive_backup(self, tmp_path: Path):
        from src.stair.train import find_latest_checkpoint

        out_dir = tmp_path / "models"
        drv_dir = tmp_path / "drive_backups"
        assert find_latest_checkpoint(out_dir, drv_dir) is None

        # Drive backup has checkpoint-20 while local output_dir was wiped
        (drv_dir / "checkpoint-10").mkdir(parents=True)
        (drv_dir / "checkpoint-20").mkdir(parents=True)
        (drv_dir / "checkpoint-20" / "trainer_state.json").write_text('{"global_step": 20}', encoding="utf-8")

        resumed = find_latest_checkpoint(out_dir, drv_dir)
        assert resumed is not None and resumed.endswith("checkpoint-20")
        assert (out_dir / "checkpoint-20" / "trainer_state.json").exists()

        # Local checkpoint-30 takes precedence over checkpoint-20
        (out_dir / "checkpoint-30").mkdir(parents=True)
        assert find_latest_checkpoint(out_dir, drv_dir).endswith("checkpoint-30")

    def test_compact_toc_hierarchy_duplicate_titles_and_training_inference_parity(self):
        toc_data = json.loads(Path("data/processed/toc.json").read_text(encoding="utf-8"))
        alias_data = json.loads(Path("data/datasets/section_alias_map.json").read_text(encoding="utf-8"))
        reg = json.loads(Path("data/datasets/section_registry.json").read_text(encoding="utf-8"))

        # Verify all 777 leaf sections including duplicate API 'Parameters' entries have unique aliases
        assert len(alias_data["alias_to_id"]) == 777
        assert len(alias_data["id_to_alias"]) == 777
        assert len(set(alias_data["aliases_in_order"])) == 777
        assert {r["section_id"] for r in reg} == set(alias_data["alias_to_id"].values())

        # Verify identical compact ToC across Trainer and Retriever (train/val/infer/eval parity)
        trainer = STAIRTrainer(STAIRTrainerConfig(use_compact_toc=True))
        _, _, train_toc = trainer.load_datasets()
        retriever = STAIRRetriever(use_compact_toc=True, load_model=False)
        assert train_toc == retriever.toc_text

        # Lossless round-trip parse check: 1,037 nodes, 777 leaves, parent-child preserved
        parsed = ToCSerializer.parse_compact_outline(train_toc)
        assert len(parsed) == 1037
        parsed_leaves = [n for n in parsed if n["is_leaf"]]
        assert len(parsed_leaves) == 777
        assert len({n["alias"] for n in parsed_leaves}) == 777

        # Verify alias -> canonical ID resolution works for duplicate-title nodes
        first_leaf_alias = parsed_leaves[0]["alias"]
        assert retriever.validate_prediction(first_leaf_alias) is True
        assert retriever.resolve_section_id(first_leaf_alias) == alias_data["alias_to_id"][first_leaf_alias]

    def test_v3_alias_parsing_backward_compat_and_full_dataset_alignment(self):
        from src.stair.train import resolve_target_alias

        alias_data = json.loads(Path("data/datasets/section_alias_map.json").read_text(encoding="utf-8"))
        id_to_alias = alias_data["id_to_alias"]
        alias_to_id = alias_data["alias_to_id"]

        retriever = STAIRRetriever(use_compact_toc=True, use_alias_format=True, load_model=False)

        # 1. V3 Target Section Alias parsing -> canonical ID & verified title
        pred_v3 = retriever.finalize_prediction("Target Section Alias: AF", question="What is data?")
        assert pred_v3.is_valid is True
        assert pred_v3.fallback_used is False
        assert pred_v3.section_id == alias_to_id["AF"]
        assert pred_v3.section_alias == "AF"
        assert pred_v3.section_title == "Data"

        # 2. Bare alias recognition
        raw_id_bare, _ = retriever.parse_model_output("The correct section is AA")
        assert raw_id_bare == "AA"
        assert retriever.resolve_section_id("AA") == "sec_0001_preface"

        # 3. Backward compatibility with canonical sec_xxxx ID format (V1/V2)
        pred_legacy = retriever.finalize_prediction(
            "Target Section ID: sec_0001_preface\nTarget Section Title: Preface",
            question="Preface?",
        )
        assert pred_legacy.is_valid is True
        assert pred_legacy.section_id == "sec_0001_preface"
        assert pred_legacy.section_title == "Preface"

        # 4. Invalid alias -> graceful fallback
        pred_bad = retriever.finalize_prediction("Target Section Alias: ZZZ999", question="What is data?")
        assert pred_bad.is_valid is False
        assert pred_bad.fallback_used is True
        assert pred_bad.section_id in retriever.valid_section_ids

        # 5. All 777 sections including duplicate 'Parameters' titles map cleanly
        dup_param_ids = [sid for sid in alias_to_id.values() if sid.endswith("_parameters")]
        assert len(dup_param_ids) >= 10
        assert len({id_to_alias[sid] for sid in dup_param_ids}) == len(dup_param_ids)

        # 6. Validate every record in train (393), val (57), test (111) resolves cleanly to non-sec alias
        for p in ("data/datasets/stair_train.json", "data/datasets/stair_validation.json", "data/datasets/stair_test.json"):
            recs = json.loads(Path(p).read_text(encoding="utf-8"))
            for r in recs:
                alias = resolve_target_alias(r["target_section_id"], id_to_alias=id_to_alias, alias_to_id=alias_to_id)
                assert alias in alias_to_id and not alias.startswith("sec_")
                assert retriever.resolve_section_id(alias) == r["target_section_id"]

        # 7. Training vs Inference prompt parity
        trainer = STAIRTrainer(STAIRTrainerConfig())
        train_recs, _, train_toc = trainer.load_datasets()
        q0 = train_recs[0]["question"]
        train_prompt = trainer.format_examples_for_training([train_recs[0]], train_toc)[0]
        infer_prompt = retriever.format_prompt(q0)
        assert train_prompt.startswith(infer_prompt)
        assert "Target Section ID:" not in infer_prompt
        assert "Target Section Alias: <alias>" in infer_prompt

    def test_benchmark_utilities_selection_logic(self, monkeypatch):
        from types import SimpleNamespace
        from src.stair import benchmark as bm

        fake_cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))

        # Mock run_timed_steps to return realistic T4 timings for full / partial / none
        timing_by_call = [
            {"sec_per_step": 6.5, "peak_vram_gb": 9.2, "loss": 2.1, "loss_finite": True, "lora_grads_available": True},
            {"sec_per_step": 4.9, "peak_vram_gb": 11.4, "loss": 2.1, "loss_finite": True, "lora_grads_available": True},
            {"sec_per_step": 3.8, "peak_vram_gb": 15.0, "loss": 2.1, "loss_finite": True, "lora_grads_available": True},  # unsafe (>=14.5)
        ]
        idx = [0]

        def _fake_timed(*args, **kwargs):
            res = dict(timing_by_call[idx[0]])
            idx[0] += 1
            return res

        monkeypatch.setattr(bm, "run_timed_steps", _fake_timed)
        monkeypatch.setattr(bm, "apply_gradient_checkpointing", lambda m, mode: mode)

        class _FakeCollator:
            def __call__(self, items):
                return {"input_ids": items}

        gc_out = bm.benchmark_gradient_checkpointing(
            model_builder=lambda m: object(),
            collator=_FakeCollator(),
            sample_item={"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            amp_dtype="float16",
        )
        # 'none' hit 15.0 GB (>14.5 GB safe limit), so 'partial' (4.9s, 11.4 GB) wins!
        assert gc_out["recommended_mode"] == "partial"

        # Now mock batch size benchmark: bs=2 unsafe vs bs=1 safe
        bs_timings = [
            {"sec_per_step": 0.6, "peak_vram_gb": 11.4, "loss": 2.0, "loss_finite": True, "lora_grads_available": True},
            {"sec_per_step": 0.5, "peak_vram_gb": 15.0, "loss": 2.0, "loss_finite": True, "lora_grads_available": True},
        ]
        b_idx = [0]

        def _fake_bs_timed(*args, **kwargs):
            r = dict(bs_timings[b_idx[0]])
            b_idx[0] += 1
            return r

        monkeypatch.setattr(bm, "run_timed_steps", _fake_bs_timed)
        bs_out = bm.benchmark_batch_sizes(
            model=object(),
            collator=_FakeCollator(),
            sample_items=[{"input_ids": [1]}, {"input_ids": [2]}],
            amp_dtype="float16",
        )
        assert bs_out["recommended_batch_size"] == 1
        assert bs_out["recommended_grad_accum"] == 8


# ---------------------------------------------------------------------------
# Test STAIRRetriever
# ---------------------------------------------------------------------------


class TestSTAIRRetriever:
    @pytest.fixture
    def retriever(self, tmp_path: Path, sample_toc_data: dict[str, Any], sample_sections_data: list[dict[str, Any]]):
        toc_file = tmp_path / "toc.json"
        toc_file.write_text(json.dumps(sample_toc_data), encoding="utf-8")

        reg_file = tmp_path / "section_registry.json"
        reg_file.write_text(json.dumps(sample_sections_data), encoding="utf-8")

        return STAIRRetriever(
            toc_path=str(toc_file),
            section_registry_path=str(reg_file),
            load_model=False,
        )

    def test_parse_model_output_standard(self, retriever: STAIRRetriever):
        raw = (
            "Target Section ID: sec_0001_machine_learning\n"
            "Target Section Title: Machine Learning"
        )
        sec_id, title = retriever.parse_model_output(raw)
        assert sec_id == "sec_0001_machine_learning"
        assert title == "Machine Learning"

    def test_parse_model_output_bracketed(self, retriever: STAIRRetriever):
        raw = "The answer can be found in [sec_0003_linear_regression] under Linear Regression."
        sec_id, title = retriever.parse_model_output(raw)
        assert sec_id == "sec_0003_linear_regression"

    def test_validate_prediction(self, retriever: STAIRRetriever):
        assert retriever.validate_prediction("sec_0001_machine_learning") is True
        assert retriever.validate_prediction("sec_0003_linear_regression") is True
        assert retriever.validate_prediction("sec_9999_hallucinated") is False
        assert retriever.validate_prediction(None) is False
        assert retriever.validate_prediction("") is False

    def test_fallback_recovers_embedded_valid_id(self, retriever: STAIRRetriever):
        raw = "I think the best section is sec_0002_deep_learning_overview because it discusses neural networks."
        res = retriever.fallback_prediction(
            query="What are multi-layer neural networks?",
            raw_output=raw,
        )
        assert res.section_id == "sec_0002_deep_learning_overview"
        assert res.section_title == "Deep Learning Overview"
        assert res.fallback_used is True
        assert res.is_valid is False

    def test_fallback_matches_exact_title(self, retriever: STAIRRetriever):
        res = retriever.fallback_prediction(
            query="Tell me about Linear Regression formulation and weights.",
            raw_output="Could not format standard output.",
        )
        assert res.section_id == "sec_0003_linear_regression"
        assert res.section_title == "Linear Regression"
        assert res.fallback_used is True

    def test_predict_graceful_without_loaded_model(self, retriever: STAIRRetriever):
        res = retriever.predict("How does supervised machine learning work?")
        assert res.section_id in retriever.valid_section_ids
        assert res.section_title != ""
        assert res.fallback_used is True
        assert res.page is not None


# ---------------------------------------------------------------------------
# Test SectionFetcher
# ---------------------------------------------------------------------------


class TestSectionFetcher:
    @pytest.fixture
    def fetcher(self, tmp_path: Path, sample_sections_data: list[dict[str, Any]]):
        sec_file = tmp_path / "sections.json"
        sec_file.write_text(json.dumps(sample_sections_data), encoding="utf-8")

        reg_file = tmp_path / "section_registry.json"
        reg_file.write_text(json.dumps(sample_sections_data), encoding="utf-8")

        doc_file = tmp_path / "document.json"
        doc_file.write_text(
            json.dumps({
                "title": "Dive into Deep Learning",
                "metadata": {"title": "Dive into Deep Learning", "author": "Zhang et al."},
            }),
            encoding="utf-8",
        )

        return SectionFetcher(
            sections_path=str(sec_file),
            registry_path=str(reg_file),
            document_path=str(doc_file),
        )

    def test_fetch_existing_section(self, fetcher: SectionFetcher):
        sec = fetcher.fetch_section("sec_0001_machine_learning")
        assert isinstance(sec, FetchedSection)
        assert sec.section_id == "sec_0001_machine_learning"
        assert sec.section_title == "Machine Learning"
        assert sec.chapter_title == "Introduction"
        assert sec.page == 5
        assert sec.end_page == 11
        assert sec.pages == [5, 6, 7, 8, 9, 10, 11]
        assert "Machine learning is the study" in sec.text
        assert sec.char_count == len(sec.text)
        assert sec.word_count > 0
        assert "Dive into Deep Learning" in sec.citation
        assert "pp. 5-11" in sec.citation

    def test_fetch_with_prediction_result(self, fetcher: SectionFetcher):
        pred = PredictionResult(
            section_id="sec_0003_linear_regression",
            section_title="Linear Regression",
        )
        sec = fetcher.fetch_section(pred)
        assert sec.section_id == "sec_0003_linear_regression"
        assert "minimizing the mean squared error" in sec.text

    def test_fetch_unknown_section_raises_key_error(self, fetcher: SectionFetcher):
        with pytest.raises(KeyError) as exc_info:
            fetcher.fetch_section("sec_unknown_9999")
        assert "sec_unknown_9999" in str(exc_info.value)

    def test_fetch_by_title(self, fetcher: SectionFetcher):
        sec = fetcher.fetch_by_title("Machine Learning")
        assert sec is not None
        assert sec.section_id == "sec_0001_machine_learning"

        missing = fetcher.fetch_by_title("Non-Existent Section Title")
        assert missing is None

    def test_search_sections(self, fetcher: SectionFetcher):
        results = fetcher.search("squared error loss gradient descent", top_k=2)
        assert len(results) > 0
        assert results[0].section_id == "sec_0003_linear_regression"

    def test_fetcher_len_and_getitem(self, fetcher: SectionFetcher):
        assert len(fetcher) == 3
        sec = fetcher["sec_0002_deep_learning_overview"]
        assert sec.section_title == "Deep Learning Overview"
        assert sec.page == 12


# ---------------------------------------------------------------------------
# Test Live Textbook Artifacts (Verification against real extracted files)
# ---------------------------------------------------------------------------


class TestLiveTextbookArtifacts:
    def test_live_section_fetcher_loads_full_textbook(self):
        fetcher = SectionFetcher()
        assert len(fetcher) == 777
        # Fetch the very first section
        first_sec = fetcher.fetch_section("sec_0001_preface")
        assert first_sec.section_title == "Preface"
        assert first_sec.page == 19
        assert len(first_sec.text) > 50
        assert "Dive into Deep Learning" in first_sec.citation

    def test_live_retriever_indexing(self):
        retriever = STAIRRetriever(load_model=False)
        assert len(retriever.valid_section_ids) == 777
        assert "sec_0001_preface" in retriever.valid_section_ids
        assert len(retriever.toc_text) > 1000

        # Test query fallback on real data
        res = retriever.predict("What is the preface about?")
        assert res.section_id in retriever.valid_section_ids
        assert res.section_title != ""
        assert res.page is not None

    def test_live_expanded_datasets_on_disk(self):
        train_p = Path("data/datasets/stair_train.json")
        val_p = Path("data/datasets/stair_validation.json")
        test_p = Path("data/evaluation/questions.json")
        reg_p = Path("data/datasets/section_registry.json")

        assert train_p.exists()
        assert val_p.exists()
        assert test_p.exists()
        assert reg_p.exists()

        train = json.loads(train_p.read_text(encoding="utf-8"))
        val = json.loads(val_p.read_text(encoding="utf-8"))
        test = json.loads(test_p.read_text(encoding="utf-8"))
        reg = json.loads(reg_p.read_text(encoding="utf-8"))

        valid_sids = {r["section_id"] for r in reg}
        all_exs = train + val + test

        # Total counts (natural, strictly grounded & uncorrupted)
        assert len(train) >= 350
        assert len(val) >= 50
        assert len(test) >= 100
        assert len(all_exs) >= 500

        # All 5 question types present in EVERY split (train, val, test)
        required_types = {"factual", "conceptual", "definition", "comparison", "reasoning"}
        assert required_types.issubset({e["question_type"] for e in train})
        assert required_types.issubset({e["question_type"] for e in val})
        assert required_types.issubset({e["question_type"] for e in test})

        # Invariants on each example
        seen_qids = set()
        seen_train_q = set()
        seen_val_q = set()
        seen_test_q = set()

        for e in all_exs:
            assert e["question_id"] not in seen_qids
            seen_qids.add(e["question_id"])
            assert e["target_section_id"] in valid_sids
            assert len(e["source_pages"]) > 0
            assert len(e["question"]) > 10
            assert len(e["gold_answer"]) > 5
            assert e["gold_answer"] in e["supporting_context"]
            # No artificial meta-framing
            assert "as presented in" not in e["question"].lower()
            assert "according to" not in e["question"].lower()

        for e in train:
            seen_train_q.add(e["question"].strip().lower())
        for e in val:
            seen_val_q.add(e["question"].strip().lower())
        for e in test:
            seen_test_q.add(e["question"].strip().lower())

        # Zero cross-split question leakage
        assert len(seen_train_q & seen_val_q) == 0
        assert len(seen_train_q & seen_test_q) == 0
        assert len(seen_val_q & seen_test_q) == 0

        # Section coverage: every eligible section in train
        train_sids = {e["target_section_id"] for e in train}
        assert len(train_sids) >= 250

    def test_text_normalizer_preserves_original_and_normalizes(self):
        from src.stair.text_normalizer import TextNormalizer

        raw = "Machine prod-\nucts\n(continuedfrompreviouspage)\n\u201cHello\u201d,world"
        norm = TextNormalizer([])
        cleaned = norm.normalize_text(raw)
        assert "products" in cleaned
        assert "continuedfrompreviouspage" not in cleaned
        assert '"Hello",world' in cleaned
        # Original string remains immutable
        assert "prod-\nucts" in raw
        assert Path("data/processed/sections_normalized.json").exists()


