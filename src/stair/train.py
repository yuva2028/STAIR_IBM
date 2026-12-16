"""
src/stair/train.py
──────────────────
Qwen LoRA Fine-Tuning Pipeline for STAIR.

Trains Qwen2.5-0.5B-Instruct using LoRA (Low-Rank Adaptation) via PEFT
to navigate a document Table of Contents and predict the exact leaf section ID
and title for a given user query.

Key Features:
1. Supplies complete serialized Table of Contents (23,946 tokens, zero truncation).
2. Exact -100 label masking on system, user prompt, and ToC tokens so training loss
   is computed strictly on the assistant's target section prediction.
3. Parameter-efficient fine-tuning via PEFT LoRA with frozen base weights.
4. Free T4 GPU memory optimization: batch_size=1, grad_accum=8, gradient
   checkpointing, SDPA attention, and FP16 precision.
5. Per-epoch validation with best-checkpoint selection and adapter saving.
6. Guarded: defaults to --dry_run locally so training is never launched unprompted.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from src.stair.dataset_builder import ToCSerializer


# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------


@dataclass
class STAIRTrainerConfig:
    """Hyperparameters and configuration for STAIR LoRA fine-tuning."""

    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    train_data_path: str = "data/datasets/stair_train.json"
    val_data_path: str = "data/datasets/stair_validation.json"
    toc_path: str = "data/processed/toc.json"
    registry_path: str = "data/datasets/section_registry.json"
    alias_map_path: str = "data/datasets/section_alias_map.json"
    use_compact_toc: bool = True
    use_alias_targets: bool = True
    output_dir: str = "models/stair-retriever-v3"
    drive_backup_dir: Optional[str] = None
    resume_from_checkpoint: Optional[str] = None

    # LoRA parameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # Optimization & T4-safe memory parameters
    learning_rate: float = 2e-4
    num_train_epochs: int = 1  # 1-epoch pilot default (V3 optimized)
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    gradient_checkpointing: bool = True
    gradient_checkpointing_mode: str = "partial"  # Preserved V3 partial GC configuration
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_seq_length: int = 12288  # Fits compact ToC + query + completion (~10,069 max) without truncation
    logging_steps: int = 5
    save_strategy: str = "steps"
    save_steps: int = 10
    evaluation_strategy: str = "steps"
    eval_steps: int = 10
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    save_total_limit: int = 3
    fp16: bool = False
    bf16: bool = False
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "STAIRTrainerConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def detect_gpu_precision() -> tuple[bool, bool]:
    """
    Detect optimal (fp16, bf16) precision from CUDA compute capability.

    Native BF16 requires Ampere or newer (compute capability major >= 8).
    On NVIDIA Tesla T4 (SM 7.5), torch.cuda.is_bf16_supported() may report
    emulated support, so we explicitly return (fp16=True, bf16=False).
    """
    import torch

    if not torch.cuda.is_available():
        return False, False

    major, _minor = torch.cuda.get_device_capability()
    native_bf16 = major >= 8
    if native_bf16 and torch.cuda.is_bf16_supported():
        return False, True
    return True, False


# ---------------------------------------------------------------------------
# Prompt Formatting & Label Masking
# ---------------------------------------------------------------------------


SYSTEM_PROMPT = (
    "You are STAIR (Structure-Aware Information Retriever), an AI specialized in "
    "hierarchical textbook navigation. Given a user question and the document's "
    "complete Table of Contents, select the exact leaf section and return its compact "
    "section alias."
)


def resolve_target_alias(
    target_section_id: str,
    id_to_alias: Optional[dict[str, str]] = None,
    alias_to_id: Optional[dict[str, str]] = None,
    alias_map_path: str | Path = "data/datasets/section_alias_map.json",
) -> str:
    """
    Convert a canonical target_section_id (e.g. 'sec_0010_classification') into its
    registered compact alias (e.g. 'AL'). Raises ValueError if no alias exists or
    if a canonical sec_xxxx string would remain as the target.
    """
    if id_to_alias is None:
        alias_p = Path(alias_map_path)
        if not alias_p.exists():
            raise FileNotFoundError(f"Alias map file not found: {alias_p}")
        alias_data = json.loads(alias_p.read_text(encoding="utf-8"))
        id_to_alias = dict(alias_data.get("id_to_alias", {}))
        if alias_to_id is None:
            alias_to_id = dict(alias_data.get("alias_to_id", {}))

    if target_section_id in id_to_alias:
        alias = id_to_alias[target_section_id]
    elif alias_to_id and target_section_id in alias_to_id:
        alias = target_section_id
    else:
        raise ValueError(
            f"Target section '{target_section_id}' does not have a registered alias in alias map."
        )

    if not alias or alias.startswith("sec_"):
        raise ValueError(
            f"Resolved target alias '{alias}' is invalid; canonical sec_xxxx strings are disallowed in V3 training."
        )
    return alias


def format_stair_prompt(
    question: str,
    toc_text: str,
    target_section_id: Optional[str] = None,
    target_section_title: Optional[str] = None,
    use_alias_format: bool = True,
) -> str:
    """
    Format query + complete Table of Contents into Qwen2.5 ChatML format.

    When `use_alias_format=True` (V3 alignment):
      - Instructs the model to return ONLY the compact section alias.
      - Targets `Target Section Alias: <alias>` without regenerating the title
        or generating canonical sec_xxxx strings.
    When `use_alias_format=False` (legacy V1/V2 compatibility):
      - Targets `Target Section ID: <id>\\nTarget Section Title: <title>`.
    """
    if use_alias_format:
        user_content = (
            f"Document Table of Contents:\n"
            f"{toc_text}\n\n"
            f"User Question: {question}\n\n"
            f"Select the exact leaf section and return its compact section alias. "
            f"Do not generate canonical section IDs.\n"
            f"Format your response as:\n"
            f"Target Section Alias: <alias>"
        )
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        if target_section_id:
            prompt += f"Target Section Alias: {target_section_id}<|im_end|>"
        return prompt

    user_content = (
        f"Document Table of Contents:\n"
        f"{toc_text}\n\n"
        f"User Question: {question}\n\n"
        f"Identify the exact leaf section that contains the answer. "
        f"Format your response as:\n"
        f"Target Section ID: <section_id>\n"
        f"Target Section Title: <section_title>"
    )

    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if target_section_id and target_section_title:
        prompt += (
            f"Target Section ID: {target_section_id}\n"
            f"Target Section Title: {target_section_title}<|im_end|>"
        )
    return prompt


def tokenize_with_assistant_masking(
    tokenizer: Any,
    question: str,
    toc_text: str,
    target_section_id: str,
    target_section_title: Optional[str] = None,
    max_seq_length: int = 12288,
    id_to_alias: Optional[dict[str, str]] = None,
    alias_to_id: Optional[dict[str, str]] = None,
    alias_map_path: str | Path = "data/datasets/section_alias_map.json",
    use_alias_targets: bool = True,
) -> dict[str, list[int]]:
    """
    Tokenize a single STAIR example and mask all prompt/ToC tokens with -100
    so that cross-entropy loss is computed strictly on assistant target tokens.

    In V3 (`use_alias_targets=True`):
    - Maps `target_section_id` to its validated compact alias via `section_alias_map.json`.
    - Formats completion strictly as `Target Section Alias: <alias><|im_end|>`.
    - Verifies `prompt_ids` is an exact prefix of `full_ids` and repairs any
      boundary BPE merge before constructing `-100` labels.
    - Raises ValueError if total length exceeds `max_seq_length`.
    """
    if use_alias_targets:
        target_alias = resolve_target_alias(
            target_section_id,
            id_to_alias=id_to_alias,
            alias_to_id=alias_to_id,
            alias_map_path=alias_map_path,
        )
        prompt_only = format_stair_prompt(question, toc_text, use_alias_format=True)
        completion_text = f"Target Section Alias: {target_alias}<|im_end|>"
        full_text = format_stair_prompt(
            question, toc_text, target_section_id=target_alias, use_alias_format=True
        )
    else:
        prompt_only = format_stair_prompt(question, toc_text, use_alias_format=False)
        completion_text = (
            f"Target Section ID: {target_section_id}\n"
            f"Target Section Title: {target_section_title or ''}<|im_end|>"
        )
        full_text = format_stair_prompt(
            question,
            toc_text,
            target_section_id=target_section_id,
            target_section_title=target_section_title,
            use_alias_format=False,
        )

    prompt_ids = tokenizer.encode(prompt_only, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    # Guarantee prompt_ids is an exact prefix of full_ids (handle boundary BPE merges)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        completion_ids = tokenizer.encode(completion_text, add_special_tokens=False)
        full_ids = prompt_ids + completion_ids

    if len(full_ids) > max_seq_length:
        raise ValueError(
            f"Sequence length {len(full_ids)} exceeds max_seq_length={max_seq_length}. "
            "Refusing to silently truncate the Table of Contents."
        )

    # Mask system + user/ToC + assistant header tokens with -100
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    attention_mask = [1] * len(full_ids)

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class STAIRDataCollator:
    """Pads input_ids, attention_mask, and -100-masked labels dynamically per batch."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def compute_assistant_only_loss(
    model: Any,
    input_ids: Any,
    attention_mask: Optional[Any],
    labels: Any,
    return_details: bool = False,
) -> Any:
    """
    Compute causal LM cross-entropy loss ONLY over non-masked assistant tokens.

    Avoids materializing the full [batch, seq_len, vocab_size] logits tensor
    (which would be ~13.63 GiB in FP32 at seq_len=24,077 for Qwen2.5-0.5B):
    1. Unwraps PEFT model via get_base_model() to access the transformer backbone
       and lm_head while keeping all LoRA layers active.
    2. Runs the transformer backbone to get last_hidden_state [B, L, H].
    3. Shifts causally: hidden_t predicts label_{t+1}.
    4. Selects only positions where shift_labels != -100.
    5. Projects only selected hidden states [N_target, H] through lm_head -> [N_target, V].
    6. Casts only [N_target, V] logits to FP32 for cross_entropy.
    """
    import torch
    import torch.nn.functional as F

    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(causal_lm, "model", None) or getattr(causal_lm, "transformer", None)
    if backbone is None:
        raise AttributeError("Could not locate transformer backbone (.model or .transformer) on causal LM.")

    backbone_out = backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        output_attentions=False,
        return_dict=True,
    )
    last_hidden_state = backbone_out.last_hidden_state  # [B, L, H]

    # Causal shift: position t in hidden state predicts token t+1 in labels
    shift_hidden = last_hidden_state[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    valid_mask = shift_labels != -100
    selected_hidden = shift_hidden[valid_mask]   # [N_target, H]
    selected_labels = shift_labels[valid_mask]   # [N_target]

    if selected_labels.numel() == 0:
        # Keep connected to computation graph with zero loss when no target tokens exist
        loss = last_hidden_state.sum() * 0.0
        if return_details:
            vocab_size = getattr(getattr(causal_lm, "config", None), "vocab_size", 0)
            return loss, {
                "seq_len": int(input_ids.shape[1]),
                "num_target_tokens": 0,
                "hidden_state_shape": tuple(last_hidden_state.shape),
                "hidden_state_bytes": int(last_hidden_state.numel() * last_hidden_state.element_size()),
                "selective_logits_shape": (0, vocab_size),
                "selective_logits_bytes": 0,
            }
        return loss

    selected_logits = causal_lm.lm_head(selected_hidden)  # [N_target, V]
    loss = F.cross_entropy(selected_logits.float(), selected_labels, reduction="mean")

    if return_details:
        return loss, {
            "seq_len": int(input_ids.shape[1]),
            "num_target_tokens": int(selected_labels.numel()),
            "hidden_state_shape": tuple(last_hidden_state.shape),
            "hidden_state_bytes": int(last_hidden_state.numel() * last_hidden_state.element_size()),
            "selective_logits_shape": tuple(selected_logits.shape),
            "selective_logits_bytes": int(selected_logits.numel() * 4),  # FP32 bytes
        }
    return loss


def build_training_arguments_kwargs(
    config: STAIRTrainerConfig,
    train_dataset_len: int,
    ta_params: Optional[Any] = None,
    transformers_version: Optional[str] = None,
) -> dict[str, Any]:
    """
    Build version-compatible TrainingArguments kwargs across Transformers 4.x and 5.x+.

    Handles:
    - eval_strategy (Transformers >= 4.46 / 5.x) vs evaluation_strategy (older)
    - warmup_ratio (older) vs warmup_steps=float(warmup_ratio) (Transformers 5.x)
      vs integer warmup_steps fallback.
    """
    if ta_params is None:
        from transformers import TrainingArguments

        ta_params = inspect.signature(TrainingArguments.__init__).parameters

    if transformers_version is None:
        try:
            import transformers

            transformers_version = getattr(transformers, "__version__", "4.0.0")
        except Exception:
            transformers_version = "4.0.0"

    try:
        major_ver = int(str(transformers_version).split(".")[0])
    except (ValueError, IndexError):
        major_ver = 4

    eval_kw = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"

    ta_kwargs: dict[str, Any] = {
        "output_dir": config.output_dir,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "gradient_checkpointing": config.gradient_checkpointing_mode == "full" and config.gradient_checkpointing,
        "weight_decay": config.weight_decay,
        "logging_steps": config.logging_steps,
        "save_strategy": config.save_strategy,
        eval_kw: config.evaluation_strategy,
        "load_best_model_at_end": config.load_best_model_at_end,
        "metric_for_best_model": config.metric_for_best_model,
        "greater_is_better": config.greater_is_better,
        "save_total_limit": config.save_total_limit,
        "fp16": config.fp16,
        "bf16": config.bf16,
        "prediction_loss_only": True,
        "seed": config.seed,
        "data_seed": config.seed,
        "report_to": "none",
    }
    if config.save_strategy == "steps":
        ta_kwargs["save_steps"] = config.save_steps
    if config.evaluation_strategy == "steps":
        ta_kwargs["eval_steps"] = config.eval_steps

    if "warmup_ratio" in ta_params:
        ta_kwargs["warmup_ratio"] = config.warmup_ratio
    elif "warmup_steps" in ta_params:
        if major_ver >= 5:
            # In Transformers 5.x, warmup_steps accepts float ratio (< 1.0)
            ta_kwargs["warmup_steps"] = float(config.warmup_ratio)
        else:
            effective_bs = max(
                1, config.per_device_train_batch_size * config.gradient_accumulation_steps
            )
            steps_per_epoch = max(1, math.ceil(max(1, train_dataset_len) / effective_bs))
            total_steps = steps_per_epoch * config.num_train_epochs
            ta_kwargs["warmup_steps"] = (
                max(1, round(total_steps * config.warmup_ratio))
                if config.warmup_ratio > 0
                else 0
            )

    return ta_kwargs


def build_selective_loss_trainer_class(base_trainer_cls: Optional[type] = None) -> type:
    """Build Hugging Face Trainer subclass that uses compute_assistant_only_loss."""
    import torch

    if base_trainer_cls is None:
        from transformers import Trainer as base_trainer_cls

    class _STAIRSelectiveLossTrainer(base_trainer_cls):
        """Custom Trainer computing loss exclusively on assistant target tokens."""

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Optional[int] = None,
        ) -> Any:
            loss = compute_assistant_only_loss(
                model=model,
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                labels=inputs["labels"],
            )
            return (loss, {"loss": loss}) if return_outputs else loss

        def prediction_step(
            self,
            model: Any,
            inputs: dict[str, Any],
            prediction_loss_only: bool,
            ignore_keys: Optional[list[str]] = None,
        ) -> tuple[Optional[Any], Optional[Any], Optional[Any]]:
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad():
                with self.compute_loss_context_manager():
                    loss = compute_assistant_only_loss(
                        model=model,
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                        labels=inputs["labels"],
                    )
            return (loss.detach(), None, None)

    return _STAIRSelectiveLossTrainer


# ---------------------------------------------------------------------------
# STAIR Trainer
# ---------------------------------------------------------------------------


def apply_gradient_checkpointing(base_model: Any, mode: str = "full") -> str:
    """
    Configure gradient checkpointing mode on a causal LM:
    - 'full': Enables standard HF gradient checkpointing across all layers.
    - 'partial': Wraps only the lower half of transformer decoder layers with
      torch.utils.checkpoint to trade modest VRAM for faster backward pass.
    - 'none' / 'disabled': Disables gradient checkpointing for maximum speed.
    """
    mode_norm = (mode or "full").strip().lower()
    if mode_norm in ("none", "disabled", "off", "false"):
        if hasattr(base_model, "gradient_checkpointing_disable"):
            base_model.gradient_checkpointing_disable()
        return "none"

    if mode_norm == "partial":
        if hasattr(base_model, "gradient_checkpointing_disable"):
            base_model.gradient_checkpointing_disable()
        backbone = getattr(base_model, "model", None) or getattr(base_model, "transformer", None)
        layers = getattr(backbone, "layers", None) if backbone is not None else None
        if layers is not None and len(layers) >= 2:
            import torch.utils.checkpoint as cp

            n_ckpt = max(1, len(layers) // 2)
            for layer in list(layers)[:n_ckpt]:
                orig_forward = layer.forward

                def _make_ckpt_forward(fn: Any) -> Any:
                    def _ckpt_forward(*f_args: Any, **f_kwargs: Any) -> Any:
                        def _custom_fn(*inputs: Any) -> Any:
                            return fn(*inputs, **f_kwargs)
                        return cp.checkpoint(_custom_fn, *f_args, use_reentrant=False)
                    return _ckpt_forward

                layer.forward = _make_ckpt_forward(orig_forward)
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
            logger.info(f"Applied partial gradient checkpointing to first {n_ckpt}/{len(layers)} layers.")
            return "partial"

    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    return "full"


def find_latest_checkpoint(
    output_dir: str | Path,
    drive_backup_dir: Optional[str | Path] = None,
) -> Optional[str]:
    """
    Locate the highest-step 'checkpoint-*' directory in `output_dir` (or fall back
    to restoring from `drive_backup_dir` if Colab runtime reset).
    """
    import shutil

    def _scan_dir(d: Path) -> list[tuple[int, Path]]:
        found: list[tuple[int, Path]] = []
        if d.exists():
            for p in d.iterdir():
                if p.is_dir() and p.name.startswith("checkpoint-"):
                    try:
                        step = int(p.name.split("-")[-1])
                        found.append((step, p))
                    except ValueError:
                        pass
        return sorted(found, key=lambda x: x[0])

    out_p = Path(output_dir)
    local_ckpts = _scan_dir(out_p)
    if local_ckpts:
        return str(local_ckpts[-1][1])

    if drive_backup_dir:
        drv_p = Path(drive_backup_dir)
        drv_ckpts = _scan_dir(drv_p)
        if drv_ckpts:
            latest_drv = drv_ckpts[-1][1]
            restored = out_p / latest_drv.name
            out_p.mkdir(parents=True, exist_ok=True)
            shutil.copytree(latest_drv, restored, dirs_exist_ok=True)
            logger.info(f"Restored interrupted checkpoint from Google Drive: {latest_drv} -> {restored}")
            return str(restored)

    return None


def build_drive_backup_callback(
    output_dir: str | Path,
    drive_backup_dir: Optional[str | Path],
    base_callback_cls: Optional[type] = None,
) -> Optional[Any]:
    """
    Build a TrainerCallback that copies checkpoints and loss history to Google Drive
    after every checkpoint save.
    """
    if not drive_backup_dir:
        return None

    import shutil

    if base_callback_cls is None:
        from transformers import TrainerCallback as base_callback_cls

    out_p = Path(output_dir)
    drv_p = Path(drive_backup_dir)

    class _DriveCheckpointCallback(base_callback_cls):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            drv_p.mkdir(parents=True, exist_ok=True)
            ckpt_name = f"checkpoint-{state.global_step}"
            src_ckpt = out_p / ckpt_name
            if src_ckpt.exists():
                dst_ckpt = drv_p / ckpt_name
                shutil.copytree(src_ckpt, dst_ckpt, dirs_exist_ok=True)
            hist_file = drv_p / "training_history.json"
            hist_file.write_text(
                json.dumps(
                    {
                        "global_step": state.global_step,
                        "train_loss_history": [
                            {"step": h.get("step"), "epoch": h.get("epoch"), "loss": h["loss"]}
                            for h in state.log_history
                            if "loss" in h
                        ],
                        "validation_loss_history": [
                            {"step": h.get("step"), "epoch": h.get("epoch"), "eval_loss": h["eval_loss"]}
                            for h in state.log_history
                            if "eval_loss" in h
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            logger.info(f"Backed up {ckpt_name} and loss history to Google Drive: {drv_p}")

    return _DriveCheckpointCallback()


class STAIRTrainer:
    """
    Orchestrates base model loading, LoRA adapter configuration,
    assistant-masked dataset formatting, and training.
    """

    def __init__(self, config: Optional[STAIRTrainerConfig] = None) -> None:
        self.config = config or STAIRTrainerConfig()
        self.tokenizer = None
        self.model = None
        self.train_dataset = None
        self.val_dataset = None
        self.history: list[dict[str, Any]] = []
        self.id_to_alias: dict[str, str] = {}
        self.alias_to_id: dict[str, str] = {}

    def _load_alias_map(self, reg_records: list[dict[str, Any]]) -> dict[str, Any]:
        """Load persistent leaf alias mapping or generate deterministically."""
        alias_p = Path(self.config.alias_map_path)
        if alias_p.exists():
            return json.loads(alias_p.read_text(encoding="utf-8"))
        if reg_records:
            return ToCSerializer.build_section_alias_map(
                registry_path=self.config.registry_path,
                output_path=None,
                tokenizer=self.tokenizer,
            )
        return {"alias_to_id": {}, "id_to_alias": {}, "aliases_in_order": []}

    def load_datasets(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        """Load training and validation records alongside complete serialized ToC."""
        train_p = Path(self.config.train_data_path)
        val_p = Path(self.config.val_data_path)
        toc_p = Path(self.config.toc_path)
        reg_p = Path(self.config.registry_path)

        if not train_p.exists():
            raise FileNotFoundError(f"Training dataset not found: {train_p}")
        if not val_p.exists():
            raise FileNotFoundError(f"Validation dataset not found: {val_p}")
        if not toc_p.exists():
            raise FileNotFoundError(f"TOC file not found: {toc_p}")

        train_records = json.loads(train_p.read_text(encoding="utf-8"))
        val_records = json.loads(val_p.read_text(encoding="utf-8"))
        toc_data = json.loads(toc_p.read_text(encoding="utf-8"))
        reg_records = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else []

        if self.config.use_compact_toc:
            alias_data = self._load_alias_map(reg_records)
            self.alias_to_id = dict(alias_data.get("alias_to_id", {}))
            self.id_to_alias = dict(alias_data.get("id_to_alias", {}))
            toc_text = ToCSerializer.to_compact_outline(
                toc_data,
                aliases_in_order=alias_data.get("aliases_in_order"),
                id_to_alias=self.id_to_alias,
                include_pages=True,
            )
            if self.config.use_alias_targets:
                for split_name, recs in (("train", train_records), ("validation", val_records)):
                    for r in recs:
                        raw_sid = r.get("target_section_id") or r.get("gold_section_id", "")
                        resolve_target_alias(
                            raw_sid,
                            id_to_alias=self.id_to_alias,
                            alias_to_id=self.alias_to_id,
                            alias_map_path=self.config.alias_map_path,
                        )
        else:
            sec_id_map: dict[Any, str] = {}
            for r in reg_records:
                if "title" in r and "section_id" in r:
                    sec_id_map[(r["title"], r.get("page", 0))] = r["section_id"]
                    sec_id_map.setdefault(r["title"], r["section_id"])
            toc_text = ToCSerializer.to_indented_outline(
                toc_data,
                include_pages=True,
                include_section_ids=True,
                section_id_map=sec_id_map,
            )

        return train_records, val_records, toc_text

    def _target_id_for_record(self, rec: dict[str, Any]) -> str:
        sid = rec.get("target_section_id") or rec.get("gold_section_id", "")
        if self.config.use_alias_targets:
            return resolve_target_alias(
                sid,
                id_to_alias=self.id_to_alias,
                alias_to_id=self.alias_to_id,
                alias_map_path=self.config.alias_map_path,
            )
        if self.config.use_compact_toc and sid in self.id_to_alias:
            return self.id_to_alias[sid]
        return sid

    def format_examples_for_training(
        self, records: list[dict[str, Any]], toc_text: str
    ) -> list[str]:
        """Convert dataset records into formatted prompt strings."""
        formatted = []
        for r in records:
            q = r.get("question") or r.get("query", "")
            target_id = self._target_id_for_record(r)
            title = r.get("target_section_title") or r.get("gold_section_title", "")
            prompt = format_stair_prompt(
                q,
                toc_text,
                target_section_id=target_id,
                target_section_title=title,
                use_alias_format=self.config.use_alias_targets,
            )
            formatted.append(prompt)
        return formatted

    def setup_model_and_tokenizer(self, device_map: str = "auto") -> Any:
        """
        Initialize Qwen tokenizer and wrap the base model with PEFT LoRA.
        Freezes base weights and enables gradient checkpointing if configured.
        """
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading tokenizer for base model: {self.config.base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model_name,
            trust_remote_code=True,
            padding_side="right",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info(f"Loading base model: {self.config.base_model_name}")
        if torch.cuda.is_available():
            rec_fp16, rec_bf16 = detect_gpu_precision()
            major, minor = torch.cuda.get_device_capability()
            if self.config.bf16 and not rec_bf16:
                logger.warning(
                    f"GPU compute capability {major}.{minor} (< 8.0) does not support native BF16. "
                    "Forcing FP16 (fp16=True, bf16=False) for T4 compatibility."
                )
                self.config.fp16 = True
                self.config.bf16 = False
            elif not self.config.fp16 and not self.config.bf16:
                self.config.fp16 = rec_fp16
                self.config.bf16 = rec_bf16

        dtype = torch.bfloat16 if self.config.bf16 else (torch.float16 if self.config.fp16 else torch.float32)
        attn_impl = "sdpa" if torch.cuda.is_available() else "eager"

        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model_name,
            torch_dtype=dtype,
            device_map=device_map,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )

        # Ensure actual loaded base parameters match target dtype (e.g. torch.float16 on T4)
        actual_dtype = next(base_model.parameters()).dtype
        if actual_dtype != dtype:
            logger.warning(f"Casting base model from {actual_dtype} to {dtype}.")
            base_model = base_model.to(dtype)

        base_model.config.use_cache = False
        base_model.config.output_attentions = False

        if self.config.gradient_checkpointing:
            applied_gc = apply_gradient_checkpointing(
                base_model, mode=self.config.gradient_checkpointing_mode
            )
            logger.info(f"Gradient checkpointing mode active: {applied_gc}")
        else:
            apply_gradient_checkpointing(base_model, mode="none")

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.target_modules,
            bias="none",
        )

        self.model = get_peft_model(base_model, lora_config)
        self.model.config.use_cache = False
        self.model.config.output_attentions = False
        self.model.print_trainable_parameters()
        return self.model

    def train(self, dry_run: bool = False) -> dict[str, Any]:
        """
        Run fine-tuning using Hugging Face Trainer with -100 prompt masking.
        If dry_run is True, verifies data pipeline and configs without training.
        """
        train_records, val_records, toc_text = self.load_datasets()
        train_texts = self.format_examples_for_training(train_records, toc_text)
        val_texts = self.format_examples_for_training(val_records, toc_text)

        logger.info(
            f"Prepared {len(train_texts)} train and {len(val_texts)} validation examples."
        )

        if dry_run:
            logger.info("Dry-run requested: skipping model weight training.")
            return {
                "status": "dry_run_completed",
                "train_samples": len(train_texts),
                "val_samples": len(val_texts),
                "toc_chars": len(toc_text),
                "config": self.config.to_dict(),
            }

        from datasets import Dataset
        from transformers import Trainer, TrainingArguments, set_seed

        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        logger.add(log_dir / "stair_training.log", rotation="10 MB", level="INFO")

        set_seed(self.config.seed)

        if self.model is None or self.tokenizer is None:
            self.setup_model_and_tokenizer()

        def _build_tokenized_records(records: list[dict[str, Any]]) -> dict[str, list[Any]]:
            input_ids_list, mask_list, labels_list = [], [], []
            for r in records:
                q = r.get("question") or r.get("query", "")
                raw_sid = r.get("target_section_id") or r.get("gold_section_id", "")
                title = r.get("target_section_title") or r.get("gold_section_title", "")
                tok_item = tokenize_with_assistant_masking(
                    self.tokenizer,
                    q,
                    toc_text,
                    target_section_id=raw_sid,
                    target_section_title=title,
                    max_seq_length=self.config.max_seq_length,
                    id_to_alias=self.id_to_alias or None,
                    alias_to_id=self.alias_to_id or None,
                    alias_map_path=self.config.alias_map_path,
                    use_alias_targets=self.config.use_alias_targets,
                )
                input_ids_list.append(tok_item["input_ids"])
                mask_list.append(tok_item["attention_mask"])
                labels_list.append(tok_item["labels"])
            return {
                "input_ids": input_ids_list,
                "attention_mask": mask_list,
                "labels": labels_list,
            }

        train_ds = Dataset.from_dict(_build_tokenized_records(train_records))
        val_ds = Dataset.from_dict(_build_tokenized_records(val_records))

        ta_kwargs = build_training_arguments_kwargs(
            config=self.config,
            train_dataset_len=len(train_ds),
        )
        training_args = TrainingArguments(**ta_kwargs)

        collator = STAIRDataCollator(pad_token_id=self.tokenizer.pad_token_id)
        trainer_params = inspect.signature(Trainer.__init__).parameters
        tok_kw = "processing_class" if "processing_class" in trainer_params else "tokenizer"
        SelectiveTrainerCls = build_selective_loss_trainer_class()

        callbacks = []
        backup_cb = build_drive_backup_callback(
            self.config.output_dir, self.config.drive_backup_dir
        )
        if backup_cb is not None:
            callbacks.append(backup_cb)

        trainer = SelectiveTrainerCls(
            model=self.model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            callbacks=callbacks or None,
            **{tok_kw: self.tokenizer},
        )

        resume_ckpt: Optional[str] = None
        if self.config.resume_from_checkpoint == "auto":
            resume_ckpt = find_latest_checkpoint(
                self.config.output_dir, self.config.drive_backup_dir
            )
            if resume_ckpt:
                logger.info(f"Resuming training from checkpoint: {resume_ckpt}")
        elif self.config.resume_from_checkpoint:
            resume_ckpt = self.config.resume_from_checkpoint

        train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
        self.history = list(trainer.state.log_history)
        self.save_adapter(self.config.output_dir)
        return train_result.metrics

    def save_adapter(self, output_dir: str | Path) -> Path:
        """Save fine-tuned LoRA adapter weights, training config, and loss history."""
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        if self.model is not None:
            self.model.save_pretrained(out_p)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(out_p)

        config_path = out_p / "stair_config.json"
        config_path.write_text(
            json.dumps(self.config.to_dict(), indent=2), encoding="utf-8"
        )

        if self.history:
            train_loss_hist = [
                {"step": h.get("step"), "epoch": h.get("epoch"), "loss": h["loss"]}
                for h in self.history
                if "loss" in h
            ]
            val_loss_hist = [
                {"step": h.get("step"), "epoch": h.get("epoch"), "eval_loss": h["eval_loss"]}
                for h in self.history
                if "eval_loss" in h
            ]
            history_path = out_p / "training_history.json"
            history_path.write_text(
                json.dumps(
                    {
                        "train_loss_history": train_loss_hist,
                        "validation_loss_history": val_loss_hist,
                        "full_log_history": self.history,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        logger.info(f"Saved STAIR LoRA adapter, config, and history to: {out_p}")
        return out_p


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="STAIR Qwen LoRA Trainer")
    parser.add_argument("--dry_run", action="store_true", help="Validate pipeline without model download/training")
    parser.add_argument("--train", action="store_true", help="Execute model training")
    parser.add_argument("--colab", action="store_true", help="Optimize settings for Google Colab GPU environment")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--train_data", type=str, default="data/datasets/stair_train.json")
    parser.add_argument("--val_data", type=str, default="data/datasets/stair_validation.json")
    parser.add_argument("--toc_path", type=str, default="data/processed/toc.json")
    parser.add_argument("--output_dir", type=str, default="models/stair-retriever-v3")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs (1 for pilot)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--max_seq_length", type=int, default=12288, help="Maximum sequence length")
    parser.add_argument("--gc_mode", type=str, default="partial", choices=["full", "partial", "none"])
    parser.add_argument("--save_steps", type=int, default=10, help="Checkpoint interval in optimizer steps")
    parser.add_argument("--drive_dir", type=str, default=None, help="Google Drive backup directory")
    parser.add_argument("--resume", type=str, default=None, help="'auto' or checkpoint path")
    parser.add_argument("--no_compact_toc", action="store_true", help="Disable compact ToC aliasing")
    args = parser.parse_args()

    use_compact = not args.no_compact_toc
    max_len = args.max_seq_length if args.no_compact_toc is False else max(args.max_seq_length, 24576)

    config = STAIRTrainerConfig(
        base_model_name=args.base_model,
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        toc_path=args.toc_path,
        output_dir=args.output_dir,
        use_compact_toc=use_compact,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_seq_length=max_len,
        gradient_checkpointing=args.gc_mode != "none",
        gradient_checkpointing_mode=args.gc_mode,
        save_steps=args.save_steps,
        eval_steps=args.save_steps,
        drive_backup_dir=args.drive_dir,
        resume_from_checkpoint=args.resume,
    )
    if args.colab:
        config.fp16, config.bf16 = detect_gpu_precision()

    trainer = STAIRTrainer(config)

    if args.train:
        trainer.train(dry_run=False)
    else:
        res = trainer.train(dry_run=True)
        print("STAIR Trainer Configuration & Pipeline Check:")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
