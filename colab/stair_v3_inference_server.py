"""
colab/stair_v3_inference_server.py
──────────────────────────────────
Read-only FastAPI inference server for the trained STAIR V3 LoRA model.
Designed to run inside Google Colab (with Google Drive mounted) or any GPU host
with the trained adapter at `/content/drive/MyDrive/STAIR_Artifacts_V3/adapters/stair-v3-final`.

NO training code. Never modifies adapters, datasets, or evaluation artifacts.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.stair.retriever import STAIRRetriever
from src.stair.section_fetcher import SectionFetcher

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_ADAPTER_PATH = "/content/drive/MyDrive/STAIR_Artifacts_V3/adapters/stair-v3-final"


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question for STAIR V3 retrieval")
    max_new_tokens: int = Field(default=64, ge=8, le=256)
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


class StairV3InferenceEngine:
    """Loads the existing STAIR V3 base model, LoRA adapter, tokenizer, ToC, and section text."""

    def __init__(
        self,
        adapter_path: str = DEFAULT_ADAPTER_PATH,
        base_model_name: str = DEFAULT_BASE_MODEL,
        toc_path: str = "data/processed/toc.json",
        section_registry_path: str = "data/datasets/section_registry.json",
        alias_map_path: str = "data/datasets/section_alias_map.json",
        sections_path: str = "data/processed/sections.json",
        document_path: str = "data/processed/document.json",
    ) -> None:
        self.adapter_path = Path(adapter_path)
        self.base_model_name = base_model_name
        self.precision = "unknown"

        if not self.adapter_path.exists():
            raise FileNotFoundError(
                f"Existing LoRA adapter directory not found at {self.adapter_path}. "
                "Verify Google Drive is mounted."
            )

        has_adapter_files = any(
            (self.adapter_path / fname).exists()
            for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
        )
        if not has_adapter_files:
            raise FileNotFoundError(
                f"Adapter directory {self.adapter_path} does not contain adapter_config.json or weights."
            )

        self.retriever = STAIRRetriever(
            model_path=str(self.adapter_path),
            base_model_name=self.base_model_name,
            toc_path=toc_path,
            section_registry_path=section_registry_path,
            alias_map_path=alias_map_path,
            use_compact_toc=True,
            use_alias_format=True,
            load_model=False,
        )

        self.section_fetcher = SectionFetcher(
            sections_path=sections_path,
            registry_path=section_registry_path,
            document_path=document_path,
        )

        self._load_read_only_model()

    def _load_read_only_model(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.precision = "FP16" if device == "cuda" else "FP32"

        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
            attn_implementation="sdpa" if device == "cuda" else "eager",
            trust_remote_code=True,
        )

        # Load existing trained LoRA adapter strictly in non-trainable inference mode
        peft_model = PeftModel.from_pretrained(
            base_model,
            str(self.adapter_path),
            is_trainable=False,
        )
        if device != "cuda":
            peft_model.to(device)
        peft_model.eval()

        self.retriever.device = device
        self.retriever.tokenizer = tokenizer
        self.retriever.model = peft_model

    def predict(
        self,
        question: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> PredictResponse:
        import torch

        if self.retriever.model is None or self.retriever.tokenizer is None:
            raise RuntimeError("Inference model and tokenizer are not loaded.")

        started = time.perf_counter()
        prompt = self.retriever.format_prompt(question)
        inputs = self.retriever.tokenizer(prompt, return_tensors="pt").to(self.retriever.device)

        with torch.no_grad():
            outputs = self.retriever.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0.0 else None,
                do_sample=temperature > 0.0,
                pad_token_id=self.retriever.tokenizer.eos_token_id,
            )

        gen_tokens = outputs[0][inputs.input_ids.shape[1] :]
        raw_output = self.retriever.tokenizer.decode(
            gen_tokens, skip_special_tokens=True
        ).strip()

        raw_alias, _ = self.retriever.parse_model_output(raw_output)
        resolved_id = self.retriever.resolve_section_id(raw_alias)
        latency_ms = int((time.perf_counter() - started) * 1000)

        if not raw_alias or not resolved_id or resolved_id not in self.retriever.valid_section_ids:
            return PredictResponse(
                question=question,
                predicted_alias=raw_alias,
                resolved_section_id=None,
                section_title=None,
                chapter=None,
                page=None,
                retrieved_content=None,
                raw_model_output=raw_output,
                status="alias_resolution_failed",
                error=(
                    f"Model output '{raw_output}' produced alias '{raw_alias}', "
                    "which could not be resolved against the STAIR V3 section registry."
                ),
                latency_ms=latency_ms,
            )

        sec_meta = self.retriever.by_id[resolved_id]
        fetched = None
        try:
            fetched = self.section_fetcher.fetch_section(resolved_id)
        except KeyError:
            # Handle registry slugs >30 chars where SectionFetcher truncated default_id
            fetched = self.section_fetcher.fetch_by_title(
                sec_meta.get("title", ""),
                chapter_title=sec_meta.get("chapter_title"),
            )

        if fetched is not None:
            retrieved_text = fetched.text
            page_num = fetched.page
            chapter_name = fetched.chapter_title
            section_title = fetched.section_title
        else:
            retrieved_text = None
            page_num = sec_meta.get("page")
            chapter_name = sec_meta.get("chapter_title")
            section_title = sec_meta.get("title")

        canonical_alias = self.retriever.id_to_alias.get(resolved_id, raw_alias)

        return PredictResponse(
            question=question,
            predicted_alias=canonical_alias,
            resolved_section_id=resolved_id,
            section_title=section_title,
            chapter=chapter_name,
            page=page_num,
            retrieved_content=retrieved_text,
            raw_model_output=raw_output,
            status="success",
            error=None,
            latency_ms=latency_ms,
        )


def verify_optional_api_key(
    x_stair_api_key: Optional[str] = Header(default=None),
) -> None:
    expected = os.getenv("STAIR_COLAB_API_KEY", "").strip()
    if expected and x_stair_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-STAIR-API-Key header.")


def create_inference_app(engine: StairV3InferenceEngine) -> FastAPI:
    app = FastAPI(
        title="STAIR V3 Colab Inference Server",
        description="Read-only Qwen2.5-0.5B-Instruct + LoRA inference service",
        version="3.0.0",
    )

    @app.get("/health", response_model=HealthResponse, dependencies=[Depends(verify_optional_api_key)])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=engine.retriever.model is not None and engine.retriever.tokenizer is not None,
            base_model=engine.base_model_name,
            adapter_path=str(engine.adapter_path),
            adapter_exists=engine.adapter_path.exists(),
            precision=engine.precision,
            sections_indexed=len(engine.retriever.valid_section_ids),
            aliases_loaded=len(engine.retriever.alias_to_id),
        )

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_optional_api_key)])
    def predict(payload: PredictRequest) -> PredictResponse:
        return engine.predict(
            question=payload.question,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
        )

    return app
