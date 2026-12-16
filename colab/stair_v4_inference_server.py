"""
colab/stair_v4_inference_server.py
──────────────────────────────────
Read-only FastAPI inference server for the STAIR V4 Top-20 Shortlist + Qwen2.5-0.5B LoRA model.
Loads the V4 adapter from `/content/drive/MyDrive/STAIR_Artifacts_V4/adapters/stair-v4-final`
and uses the exact BM25Shortlister prompt format from `notebooks/stair_qwen_lora_colab_v4.ipynb`.

NO training code. Never overwrites adapters, datasets, or evaluation results.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.stair.shortlist import BM25Shortlister

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_V4_ADAPTER_PATH = "/content/drive/MyDrive/STAIR_Artifacts_V4/adapters/stair-v4-final"


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question for STAIR V4 retrieval")
    max_new_tokens: int = Field(default=32, ge=8, le=128)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    question: str
    predicted_alias: Optional[str] = None
    resolved_section_id: Optional[str] = None
    section_title: Optional[str] = None
    chapter: Optional[str] = None
    page: Optional[int] = None
    retrieved_content: Optional[str] = None
    raw_model_output: str
    status: str
    error: Optional[str] = None
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    base_model: str
    adapter_path: str
    adapter_exists: bool
    precision: str
    sections_indexed: int
    aliases_loaded: int


def parse_v4_alias(raw_output: str, alias_to_id: dict[str, str]) -> Optional[str]:
    """Extract compact 2-char alias from V4 model output."""
    m = re.search(r"(?:Target\s*)?Section\s*Alias\s*:\s*([A-Za-z0-9_\-]+)", raw_output, re.I)
    if m:
        return m.group(1).strip()
    m_bracket = re.search(r"\[([A-Za-z0-9]{2,4})\]", raw_output)
    if m_bracket and m_bracket.group(1) in alias_to_id:
        return m_bracket.group(1).strip()
    for tok in re.findall(r"\b([A-Za-z]{2,4})\b", raw_output):
        if tok in alias_to_id:
            return tok
    return None


class StairV4InferenceEngine:
    """Loads V4 BM25Shortlister, Qwen2.5-0.5B base model (FP16), and V4 LoRA adapter."""

    def __init__(
        self,
        adapter_path: str = DEFAULT_V4_ADAPTER_PATH,
        base_model_name: str = DEFAULT_BASE_MODEL,
        reconstructed_path: str = "data/processed/sections_reconstructed_v4.json",
        fallback_sections_path: str = "data/processed/sections.json",
        registry_path: str = "data/datasets/section_registry.json",
        alias_map_path: str = "data/datasets/section_alias_map.json",
    ) -> None:
        self.adapter_path = Path(adapter_path)
        self.base_model_name = base_model_name
        self.precision = "unknown"
        self.device = "cpu"
        self.model = None
        self.tokenizer = None

        if not self.adapter_path.exists():
            raise FileNotFoundError(
                f"V4 LoRA adapter directory not found at {self.adapter_path}. "
                "Run notebooks/stair_qwen_lora_colab_v4.ipynb first or verify Drive is mounted."
            )

        self.shortlister = BM25Shortlister(
            reconstructed_path=reconstructed_path,
            fallback_sections_path=fallback_sections_path,
            registry_path=registry_path,
            alias_map_path=alias_map_path,
        )
        self.alias_to_id = {v: k for k, v in self.shortlister.id_to_alias.items()}
        self._raw_text_by_id: dict[str, str] = {}
        recon_p = Path(reconstructed_path)
        if recon_p.exists():
            for rec in json.loads(recon_p.read_text(encoding="utf-8")):
                self._raw_text_by_id[rec["section_id"]] = (
                    rec.get("reconstructed_text") or rec.get("normalized_text") or ""
                )

        self._load_model()

    def _load_model(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.precision = "FP16" if self.device == "cuda" else "FP32"

        tok = AutoTokenizer.from_pretrained(self.base_model_name, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            attn_implementation="sdpa" if self.device == "cuda" else "eager",
            trust_remote_code=True,
        )
        peft_model = PeftModel.from_pretrained(
            base,
            str(self.adapter_path),
            is_trainable=False,
        )
        if self.device != "cuda":
            peft_model.to(self.device)
        peft_model.eval()

        self.tokenizer = tok
        self.model = peft_model

    def predict(
        self,
        question: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> PredictResponse:
        import torch

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("V4 inference model and tokenizer are not loaded.")

        started = time.perf_counter()
        cands = self.shortlister.shortlist(question, top_k=20)
        prompt = self.shortlister.format_shortlist_prompt(question, cands)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0.0 else None,
                do_sample=temperature > 0.0,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_tokens = outputs[0][inputs.input_ids.shape[1] :]
        raw_output = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        latency_ms = int((time.perf_counter() - started) * 1000)

        pred_alias = parse_v4_alias(raw_output, self.alias_to_id)
        resolved_id = self.alias_to_id.get(pred_alias) if pred_alias else None

        if not pred_alias or not resolved_id or resolved_id not in self.shortlister.by_id:
            return PredictResponse(
                question=question,
                predicted_alias=pred_alias,
                resolved_section_id=None,
                section_title=None,
                chapter=None,
                page=None,
                retrieved_content=None,
                raw_model_output=raw_output,
                status="alias_resolution_failed",
                error=(
                    f"V4 model output '{raw_output}' produced alias '{pred_alias}', "
                    "which could not be resolved against the 777-section registry."
                ),
                latency_ms=latency_ms,
            )

        sec = self.shortlister.by_id[resolved_id]
        retrieved_text = self._raw_text_by_id.get(resolved_id) or sec.get("text", "")
        return PredictResponse(
            question=question,
            predicted_alias=self.shortlister.id_to_alias.get(resolved_id, pred_alias),
            resolved_section_id=resolved_id,
            section_title=sec.get("title"),
            chapter=sec.get("chapter_title"),
            page=sec.get("page"),
            retrieved_content=retrieved_text,
            raw_model_output=raw_output,
            status="success",
            error=None,
            latency_ms=latency_ms,
        )


def verify_optional_api_key(x_stair_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.getenv("STAIR_COLAB_API_KEY", "").strip()
    if expected and x_stair_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-STAIR-API-Key header.")


def create_v4_inference_app(engine: StairV4InferenceEngine) -> FastAPI:
    app = FastAPI(
        title="STAIR V4 Colab Inference Server",
        description="Read-only BM25 Top-20 Shortlist + Qwen2.5-0.5B LoRA V4 inference service",
        version="4.0.0",
    )

    @app.get("/health", response_model=HealthResponse, dependencies=[Depends(verify_optional_api_key)])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=engine.model is not None and engine.tokenizer is not None,
            base_model=engine.base_model_name,
            adapter_path=str(engine.adapter_path),
            adapter_exists=engine.adapter_path.exists(),
            precision=engine.precision,
            sections_indexed=len(engine.shortlister.by_id),
            aliases_loaded=len(engine.alias_to_id),
        )

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_optional_api_key)])
    def predict(payload: PredictRequest) -> PredictResponse:
        return engine.predict(
            question=payload.question,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
        )

    return app
