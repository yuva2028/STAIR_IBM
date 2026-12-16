"""
src/stair/benchmark.py
──────────────────────
GPU Memory & Step-Latency Benchmarking Utilities for STAIR T4 Optimization.

Supports:
1. Gradient checkpointing benchmark across:
   - 'full' (all layers checkpointed)
   - 'partial' (first half of layers checkpointed)
   - 'none' (gradient checkpointing disabled)
2. Effective batch-size=8 benchmark comparing:
   - (batch_size=1, grad_accum=8)
   - (batch_size=2, grad_accum=4)
"""

from __future__ import annotations

import gc
import time
from contextlib import nullcontext
from typing import Any, Callable

from src.stair.train import apply_gradient_checkpointing, compute_assistant_only_loss


def _get_sdpa_efficient_context() -> Any:
    import torch

    if not torch.cuda.is_available():
        return nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    except ImportError:
        return torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_math=False, enable_mem_efficient=True
        )


def _check_lora_grads(model: Any) -> bool:
    import torch

    grads = [
        p.grad
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    ]
    return len(grads) > 0 and all(bool(torch.isfinite(g).all()) for g in grads)


def run_timed_steps(
    model: Any,
    batch: dict[str, Any],
    amp_dtype: Any,
    steps: int = 3,
    warmup: int = 1,
) -> dict[str, Any]:
    """Run `warmup` + `steps` forward/backward passes and record timing + peak VRAM."""
    import torch

    model.train()
    device = model.device
    moved = {k: v.to(device) for k, v in batch.items()}

    def _one_step() -> float:
        with _get_sdpa_efficient_context():
            ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if torch.cuda.is_available()
                else nullcontext()
            )
            with ctx:
                loss = compute_assistant_only_loss(
                    model=model,
                    input_ids=moved["input_ids"],
                    attention_mask=moved.get("attention_mask"),
                    labels=moved["labels"],
                )
        loss_val = float(loss.detach().item())
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss encountered: {loss_val}")
        loss.backward()
        if not _check_lora_grads(model):
            raise RuntimeError("Missing or non-finite LoRA gradients.")
        model.zero_grad(set_to_none=True)
        return loss_val

    for _ in range(warmup):
        _one_step()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(steps):
        last_loss = _one_step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    peak_gb = (
        torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    )
    del moved
    return {
        "sec_per_step": round(elapsed / max(steps, 1), 4),
        "peak_vram_gb": round(peak_gb, 3),
        "loss": round(last_loss, 4),
        "loss_finite": True,
        "lora_grads_available": True,
    }


def benchmark_gradient_checkpointing(
    model_builder: Callable[[str], Any],
    collator: Any,
    sample_item: dict[str, list[int]],
    amp_dtype: Any,
    steps: int = 3,
    vram_headroom_gb: float = 1.5,
) -> dict[str, Any]:
    """
    Benchmark 'full', 'partial', and 'none' gradient checkpointing modes.
    Returns timing/VRAM metrics and recommends the fastest safe mode.
    """
    import torch

    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1e9
        if torch.cuda.is_available()
        else 16.0
    )
    safe_limit_gb = total_vram_gb - vram_headroom_gb
    batch = collator([sample_item])
    results: dict[str, dict[str, Any]] = {}

    for mode in ("full", "partial", "none"):
        model = None
        try:
            model = model_builder(mode)
            base_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
            apply_gradient_checkpointing(base_lm, mode=mode)
            res = run_timed_steps(model, batch, amp_dtype=amp_dtype, steps=steps, warmup=1)
            res["safe"] = res["peak_vram_gb"] <= safe_limit_gb
            results[mode] = res
        except Exception as exc:
            results[mode] = {
                "safe": False,
                "loss_finite": False,
                "lora_grads_available": False,
                "peak_vram_gb": total_vram_gb,
                "sec_per_step": float("inf"),
                "error": str(exc)[:200],
            }
        finally:
            if model is not None:
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    safe_modes = [
        (m, r["sec_per_step"])
        for m, r in results.items()
        if r.get("safe") and r.get("loss_finite") and r.get("lora_grads_available")
    ]
    best_mode = min(safe_modes, key=lambda x: x[1])[0] if safe_modes else "full"
    return {
        "total_vram_gb": round(total_vram_gb, 2),
        "safe_limit_gb": round(safe_limit_gb, 2),
        "results": results,
        "recommended_mode": best_mode,
    }


def benchmark_batch_sizes(
    model: Any,
    collator: Any,
    sample_items: list[dict[str, list[int]]],
    amp_dtype: Any,
    steps: int = 2,
    vram_headroom_gb: float = 1.5,
) -> dict[str, Any]:
    """
    Compare (batch_size=1, grad_accum=8) vs (batch_size=2, grad_accum=4) with
    effective batch size = 8. Selects batch_size=2 only if peak VRAM fits safely.
    """
    import torch

    total_vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1e9
        if torch.cuda.is_available()
        else 16.0
    )
    safe_limit_gb = total_vram_gb - vram_headroom_gb
    configs = [(1, 8), (2, 4)]
    results: dict[str, dict[str, Any]] = {}

    for bs, accum in configs:
        label = f"bs{bs}_accum{accum}"
        try:
            items = [sample_items[i % len(sample_items)] for i in range(bs)]
            batch = collator(items)
            res = run_timed_steps(model, batch, amp_dtype=amp_dtype, steps=steps, warmup=1)
            sec_opt_step = round(res["sec_per_step"] * accum, 4)
            res["batch_size"] = bs
            res["grad_accum"] = accum
            res["sec_per_optimizer_step"] = sec_opt_step
            res["safe"] = res["peak_vram_gb"] <= safe_limit_gb
            results[label] = res
        except Exception as exc:
            results[label] = {
                "batch_size": bs,
                "grad_accum": accum,
                "safe": False,
                "peak_vram_gb": total_vram_gb,
                "sec_per_optimizer_step": float("inf"),
                "error": str(exc)[:200],
            }
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    rec_bs, rec_accum = 1, 8
    bs2 = results.get("bs2_accum4", {})
    bs1 = results.get("bs1_accum8", {})
    if (
        bs2.get("safe")
        and bs2.get("sec_per_optimizer_step", float("inf"))
        <= bs1.get("sec_per_optimizer_step", float("inf"))
    ):
        rec_bs, rec_accum = 2, 4

    return {
        "total_vram_gb": round(total_vram_gb, 2),
        "safe_limit_gb": round(safe_limit_gb, 2),
        "results": results,
        "recommended_batch_size": rec_bs,
        "recommended_grad_accum": rec_accum,
    }
