"""
src/stair/retriever.py
──────────────────────
STAIR Inference Engine: Structure-Aware Information Retriever.

Accepts natural language user questions, formats them alongside the document's
complete hierarchical Table of Contents, and predicts the exact target leaf section.
Validates model predictions against the verified document hierarchy and handles
hallucinations or invalid IDs gracefully via structure-aware fallback.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from loguru import logger

from src.stair.dataset_builder import ToCSerializer
from src.stair.train import detect_gpu_precision, format_stair_prompt


# ---------------------------------------------------------------------------
# Prediction Result Data Class
# ---------------------------------------------------------------------------


@dataclass
class PredictionResult:
    """The structured prediction output of the STAIR retriever."""

    section_id: str
    section_title: str
    confidence: float = 1.0
    raw_output: str = ""
    is_valid: bool = True
    fallback_used: bool = False
    section_alias: Optional[str] = None
    chapter_title: Optional[str] = None
    page: Optional[int] = None
    end_page: Optional[int] = None
    hierarchy_path: list[str] = field(default_factory=list)
    reasoning: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert result to dictionary representation."""
        return asdict(self)


# ---------------------------------------------------------------------------
# STAIR Retriever Engine
# ---------------------------------------------------------------------------


class STAIRRetriever:
    """
    STAIR Inference Engine.

    Features:
    1. Loads fine-tuned Qwen2.5-0.5B-Instruct + LoRA adapter if available.
    2. Constructs structure-aware chat prompts using the complete Table of Contents.
    3. Predicts target leaf section ID and title.
    4. Validates output strictly against verified leaf sections.
    5. Falls back gracefully to lexical/structural matching if an invalid or
       hallucinated ID is produced.
    """

    def __init__(
        self,
        model_path: Optional[str] = "models/stair-retriever-v3",
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        toc_path: str = "data/processed/toc.json",
        section_registry_path: str = "data/datasets/section_registry.json",
        alias_map_path: str = "data/datasets/section_alias_map.json",
        use_compact_toc: bool = True,
        use_alias_format: Optional[bool] = None,
        device: Optional[str] = None,
        load_model: bool = False,
    ) -> None:
        self.model_path = model_path
        self.base_model_name = base_model_name
        self.toc_path = Path(toc_path)
        self.section_registry_path = Path(section_registry_path)
        self.alias_map_path = Path(alias_map_path)
        self.use_compact_toc = use_compact_toc
        self.use_alias_format = use_compact_toc if use_alias_format is None else use_alias_format
        self.device = device
        self.model = None
        self.tokenizer = None
        self.alias_to_id: dict[str, str] = {}
        self.id_to_alias: dict[str, str] = {}
        self.aliases_in_order: list[str] = []

        # Load section registry, alias map, and ToC outline
        self._load_registry()
        self._load_toc()

        if load_model:
            self.load()

    def _load_registry(self) -> None:
        """Load and index all valid leaf sections."""
        if not self.section_registry_path.exists():
            # Fallback to data/processed/sections.json if registry not yet generated
            alt_path = Path("data/processed/sections.json")
            if alt_path.exists():
                logger.info(f"Registry not found, loading from {alt_path}")
                raw_sections = json.loads(alt_path.read_text(encoding="utf-8"))
                self.sections = []
                for idx, s in enumerate(raw_sections):
                    clean = re.sub(r"[^\w\s-]", "", s.get("title", "").lower())
                    slug = re.sub(r"[-\s]+", "_", clean)[:30].strip("_")
                    sec_id = s.get("section_id") or f"sec_{idx + 1:04d}_{slug}"
                    s_copy = dict(s)
                    s_copy["section_id"] = sec_id
                    self.sections.append(s_copy)
            else:
                self.sections = []
        else:
            self.sections = json.loads(
                self.section_registry_path.read_text(encoding="utf-8")
            )

        # Indexing for O(1) lookups
        self.by_id: dict[str, dict[str, Any]] = {
            s["section_id"]: s for s in self.sections if "section_id" in s
        }
        self.by_title: dict[str, list[dict[str, Any]]] = {}
        for s in self.sections:
            title_norm = s.get("title", "").strip().lower()
            if title_norm not in self.by_title:
                self.by_title[title_norm] = []
            self.by_title[title_norm].append(s)

        self.valid_section_ids: set[str] = set(self.by_id.keys())

        loaded_alias_ok = False
        if self.alias_map_path.exists():
            alias_data = json.loads(self.alias_map_path.read_text(encoding="utf-8"))
            a2id = dict(alias_data.get("alias_to_id", {}))
            if len(a2id) == len(self.sections) and set(a2id.values()) == self.valid_section_ids:
                self.alias_to_id = a2id
                self.id_to_alias = dict(alias_data.get("id_to_alias", {}))
                self.aliases_in_order = list(alias_data.get("aliases_in_order", []))
                loaded_alias_ok = True

        if not loaded_alias_ok and self.sections:
            aliases = ToCSerializer.generate_compact_aliases(len(self.sections))
            self.aliases_in_order = aliases
            for alias, s in zip(aliases, self.sections):
                sid = s["section_id"]
                self.alias_to_id[alias] = sid
                self.id_to_alias[sid] = alias

        logger.debug(
            f"STAIRRetriever loaded {len(self.valid_section_ids)} valid section IDs "
            f"and {len(self.alias_to_id)} aliases."
        )

    def _load_toc(self) -> None:
        """Load and format the complete Table of Contents outline (identical to training)."""
        if self.toc_path.exists():
            toc_data = json.loads(self.toc_path.read_text(encoding="utf-8"))
            if self.use_compact_toc and self.aliases_in_order:
                self.toc_text = ToCSerializer.to_compact_outline(
                    toc_data,
                    aliases_in_order=self.aliases_in_order,
                    id_to_alias=self.id_to_alias,
                    include_pages=True,
                )
            else:
                sec_id_map: dict[Any, str] = {}
                for s in self.sections:
                    if "title" in s and "section_id" in s:
                        sec_id_map[(s["title"], s.get("page", 0))] = s["section_id"]
                        sec_id_map.setdefault(s["title"], s["section_id"])
                self.toc_text = ToCSerializer.to_indented_outline(
                    toc_data,
                    include_pages=True,
                    include_section_ids=True,
                    section_id_map=sec_id_map,
                )
        else:
            self.toc_text = ""
            logger.warning(f"ToC file not found at {self.toc_path}")

    def resolve_section_id(self, predicted_id: Optional[str]) -> Optional[str]:
        """Resolve a predicted alias (e.g. 'AF') or canonical ID ('sec_0005_data') to canonical ID."""
        if not predicted_id:
            return None
        pid = predicted_id.strip()
        if pid in self.valid_section_ids:
            return pid
        if pid in self.alias_to_id:
            return self.alias_to_id[pid]
        return pid

    def load(self) -> bool:
        """
        Lazily load the Qwen base model and LoRA fine-tuned adapter.
        Returns True if successfully loaded, False otherwise.
        """
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info(f"Loading tokenizer for {self.base_model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_name,
                trust_remote_code=True,
            )

            use_fp16, use_bf16 = detect_gpu_precision()
            dtype = (
                torch.bfloat16
                if use_bf16
                else (torch.float16 if use_fp16 else torch.float32)
            )
            attn_impl = "sdpa" if self.device == "cuda" else "eager"

            adapter_path = Path(self.model_path) if self.model_path else None
            has_adapter = (
                adapter_path
                and adapter_path.exists()
                and (
                    (adapter_path / "adapter_config.json").exists()
                    or (adapter_path / "adapter_model.safetensors").exists()
                    or (adapter_path / "adapter_model.bin").exists()
                )
            )

            if has_adapter:
                logger.info(f"Loading base model and LoRA adapter from {adapter_path}...")
                base_model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name,
                    torch_dtype=dtype,
                    device_map="auto" if self.device == "cuda" else None,
                    attn_implementation=attn_impl,
                    trust_remote_code=True,
                )
                self.model = PeftModel.from_pretrained(base_model, str(adapter_path))
            else:
                logger.warning(
                    f"No trained adapter found at {self.model_path}. "
                    "Loading base Qwen model for zero-shot inference/evaluation."
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name,
                    torch_dtype=dtype,
                    device_map="auto" if self.device == "cuda" else None,
                    attn_implementation=attn_impl,
                    trust_remote_code=True,
                )

            if self.device != "cuda" and hasattr(self.model, "to"):
                self.model.to(self.device)

            self.model.eval()
            logger.info("STAIR model successfully loaded.")
            return True
        except Exception as e:
            logger.warning(f"Could not load deep learning model ({e}). Retriever will use fallback matching.")
            self.model = None
            self.tokenizer = None
            return False

    def format_prompt(self, question: str) -> str:
        """Format user query and Table of Contents into standard Qwen ChatML prompt."""
        return format_stair_prompt(
            question=question,
            toc_text=self.toc_text,
            use_alias_format=self.use_alias_format,
        )

    def parse_model_output(self, raw_output: str) -> tuple[Optional[str], Optional[str]]:
        """
        Extract predicted section alias/ID and optional title from model output text.

        Supports:
        - V3 format: `Target Section Alias: AA`
        - Legacy V1/V2 format: `Target Section ID: sec_0005_data` (or alias)
        - Bracketed: `[sec_0005_data]` or `[AA]`
        - Bare canonical ID (`sec_0005_data`) or standalone registered alias (`AA`)
        """
        sec_id: Optional[str] = None
        title: Optional[str] = None

        # 1. V3 Target Section Alias
        alias_match = re.search(
            r"(?:Target\s*)?Section\s*Alias\s*:\s*([A-Za-z0-9_\-]+)",
            raw_output,
            re.IGNORECASE,
        )
        if alias_match:
            sec_id = alias_match.group(1).strip()
        else:
            # 2. Backward-compatible Target Section ID
            id_match = re.search(
                r"(?:Target\s*)?Section\s*ID\s*:\s*([a-zA-Z0-9_\-]+)",
                raw_output,
                re.IGNORECASE,
            )
            if id_match:
                sec_id = id_match.group(1).strip()
            else:
                # 3. Bracketed canonical or alias
                bracket_match = re.search(r"\[(sec_[0-9a-zA-Z_\-]+)\]", raw_output)
                if bracket_match:
                    sec_id = bracket_match.group(1).strip()
                else:
                    bracket_alias = re.search(r"\[([A-Za-z0-9]{2,4})\]", raw_output)
                    if bracket_alias and bracket_alias.group(1) in self.alias_to_id:
                        sec_id = bracket_alias.group(1).strip()
                    else:
                        # 4. Bare canonical sec_xxxx pattern
                        bare_match = re.search(r"\b(sec_\d{4}_[a-zA-Z0-9_\-]+)\b", raw_output)
                        if bare_match:
                            sec_id = bare_match.group(1).strip()
                        else:
                            # 5. Bare registered alias token
                            for tok in re.findall(r"\b([A-Za-z]{2,4})\b", raw_output):
                                if tok in self.alias_to_id:
                                    sec_id = tok
                                    break

        # Optional Target Section Title (legacy adapters)
        title_match = re.search(
            r"(?:Target\s*)?Section\s*Title\s*:\s*([^\n\r]+)",
            raw_output,
            re.IGNORECASE,
        )
        if title_match:
            raw_title = title_match.group(1).strip()
            raw_title = re.sub(r"[\*\[\]`]", "", raw_title).strip()
            title = raw_title

        return sec_id, title

    def validate_prediction(
        self, section_id: Optional[str], section_title: Optional[str] = None
    ) -> bool:
        """
        Validate whether the predicted section ID or alias maps to a verified leaf section.
        """
        resolved = self.resolve_section_id(section_id)
        if not resolved:
            return False
        return resolved in self.valid_section_ids

    def fallback_prediction(
        self, query: str, raw_output: str = "", reason: str = "Fallback matching applied"
    ) -> PredictionResult:
        """
        Structure-aware fallback matching when the model predicts an invalid ID or fails.
        Scores candidate sections using keyword overlap and hierarchy path alignment.
        """
        combined_text = f"{raw_output} {query}".lower()
        tokens = set(re.findall(r"\w+", combined_text)) - {
            "the", "a", "an", "is", "in", "to", "of", "and", "for", "with",
            "section", "target", "id", "title", "chapter", "what", "how"
        }

        # 1. Check if any valid section ID appears in raw_output
        for valid_id in self.valid_section_ids:
            if valid_id.lower() in raw_output.lower():
                sec = self.by_id[valid_id]
                return PredictionResult(
                    section_id=sec["section_id"],
                    section_title=sec.get("title", ""),
                    confidence=0.85,
                    raw_output=raw_output,
                    is_valid=False,
                    fallback_used=True,
                    chapter_title=sec.get("chapter_title"),
                    page=sec.get("page"),
                    end_page=sec.get("end_page"),
                    hierarchy_path=sec.get("hierarchy_path", []),
                    reasoning="Extracted valid section ID found embedded in raw model output.",
                )

        # 2. Check for exact title match
        for title_norm, secs in self.by_title.items():
            if len(title_norm) > 3 and title_norm in combined_text:
                sec = secs[0]
                return PredictionResult(
                    section_id=sec["section_id"],
                    section_title=sec.get("title", ""),
                    confidence=0.80,
                    raw_output=raw_output,
                    is_valid=False,
                    fallback_used=True,
                    chapter_title=sec.get("chapter_title"),
                    page=sec.get("page"),
                    end_page=sec.get("end_page"),
                    hierarchy_path=sec.get("hierarchy_path", []),
                    reasoning=f"Matched exact section title '{sec.get('title')}' in query/output text.",
                )

        # 3. Keyword scoring across title, chapter, and hierarchy
        best_score = -1.0
        best_section = self.sections[0] if self.sections else None

        for sec in self.sections:
            score = 0.0
            sec_title_tokens = set(re.findall(r"\w+", sec.get("title", "").lower()))
            sec_ch_tokens = set(re.findall(r"\w+", sec.get("chapter_title", "").lower()))
            path_tokens = set(
                re.findall(r"\w+", " ".join(sec.get("hierarchy_path", [])).lower())
            )

            # Weight overlaps: title > hierarchy > chapter
            score += len(tokens & sec_title_tokens) * 3.0
            score += len(tokens & path_tokens) * 1.5
            score += len(tokens & sec_ch_tokens) * 1.0

            if score > best_score:
                best_score = score
                best_section = sec

        if best_section:
            return PredictionResult(
                section_id=best_section["section_id"],
                section_title=best_section.get("title", ""),
                confidence=min(0.75, max(0.2, best_score / 10.0)),
                raw_output=raw_output,
                is_valid=False,
                fallback_used=True,
                chapter_title=best_section.get("chapter_title"),
                page=best_section.get("page"),
                end_page=best_section.get("end_page"),
                hierarchy_path=best_section.get("hierarchy_path", []),
                reasoning=f"{reason} (keyword score: {best_score:.1f}).",
            )

        # Ultimate default fallback
        return PredictionResult(
            section_id="sec_0001_preface",
            section_title="Preface",
            confidence=0.1,
            raw_output=raw_output,
            is_valid=False,
            fallback_used=True,
            reasoning="Default fallback to root section when no match found.",
        )

    def predict(
        self,
        question: str,
        max_new_tokens: int = 128,
        temperature: float = 0.1,
    ) -> PredictionResult:
        """
        Predict the target leaf section for a user question.

        1. Generates model prediction if weights are loaded.
        2. Parses output into section ID and title.
        3. Validates against verified leaf section IDs.
        4. If valid, returns confirmed PredictionResult.
        5. If invalid or missing, falls back to structure-aware heuristic.
        """
        raw_output = ""

        if self.model is not None and self.tokenizer is not None:
            import torch

            prompt = self.format_prompt(question)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0.0,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            # Decode generated portion only
            gen_tokens = outputs[0][inputs.input_ids.shape[1] :]
            raw_output = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        else:
            # Model not loaded: use structure-aware fallback directly
            return self.fallback_prediction(
                query=question,
                raw_output=raw_output,
                reason="Model not loaded; predicted via structural keyword alignment",
            )

        return self.finalize_prediction(raw_output=raw_output, question=question)

    def finalize_prediction(self, raw_output: str, question: str = "") -> PredictionResult:
        """
        Parse raw model text, resolve alias/ID to canonical section_id,
        validate against registry, and fall back gracefully if invalid.
        """
        raw_id, pred_title = self.parse_model_output(raw_output)
        resolved_id = self.resolve_section_id(raw_id)

        if resolved_id and resolved_id in self.valid_section_ids:
            sec_info = self.by_id[resolved_id]
            return PredictionResult(
                section_id=resolved_id,
                section_title=pred_title or sec_info.get("title", ""),
                confidence=0.95,
                raw_output=raw_output,
                is_valid=True,
                fallback_used=False,
                section_alias=self.id_to_alias.get(resolved_id, raw_id),
                chapter_title=sec_info.get("chapter_title"),
                page=sec_info.get("page"),
                end_page=sec_info.get("end_page"),
                hierarchy_path=sec_info.get("hierarchy_path", []),
                reasoning="Exact verified section ID/alias predicted by model.",
            )

        logger.warning(
            f"Invalid or hallucinated section ID/alias '{raw_id}' produced by model. "
            "Triggering graceful fallback."
        )
        return self.fallback_prediction(
            query=question,
            raw_output=raw_output,
            reason=f"Model outputted invalid ID '{raw_id}'",
        )
