"""
src/stair/text_normalizer.py
────────────────────────────
Source Text Validation & Separate Normalization for STAIR.

Preserves original pypdf extracted text untouched while producing a separate
normalized representation (`data/processed/sections_normalized.json`) and
auditing extraction artifacts:
- XeTeX missing-space word concatenation
- Hyphenated line breaks (-\\n)
- Page-continuation artifacts ((continuedfrompreviouspage))
- Non-ASCII Unicode characters (smart quotes, math symbols, ligatures)
- Broken sentence boundaries
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from loguru import logger


# Valid long English/ML words that should NOT be split
VALID_LONG_WORDS: set[str] = {
    "backpropagation", "differentiation", "hyperparameters", "hyperparameter",
    "representations", "representation", "classifications", "classification",
    "implementations", "implementation", "transformations", "transformation",
    "generalizations", "generalization", "recommendations", "recommendation",
    "approximations", "approximation", "initializations", "initialization",
    "regularizations", "regularization", "characteristics", "characteristic",
    "dimensionality", "parallelization", "experimentation", "interpretability",
    "architectures", "independently", "distributions", "multiplicative",
    "computational", "probabilistic", "normalization", "autoencoders",
    "convolutional", "bidirectional", "optimization", "nonlinearity",
    "nonlinearities", "differentiable", "interchangeably", "parameterization",
    "reparameterization", "autoregressive", "discriminator", "recommendation",
    "simultaneously", "correspondingly", "representation", "generalizability",
    "expressiveness", "preprocessing", "postprocessing", "hyperplanes",
    "multilayer", "backpropagated", "orthogonalization", "diagonalization",
    "factorization", "vectorization", "tokenization", "lemmatization",
    "regularized", "unsupervised", "semisupervised", "reinforcement",
    "concatenation", "initialization", "quantization", "discretization",
}

_SHORT_VALID_1 = {"a", "i"}
_SHORT_VALID_2 = {
    "of", "to", "in", "is", "it", "on", "at", "by", "as", "or", "an", "be",
    "we", "he", "do", "go", "if", "me", "my", "no", "so", "up", "us", "vs",
}


class TextNormalizer:
    """
    Audits raw PDF-extracted textbook text and produces a separately stored
    normalized representation without mutating the original source text.
    """

    def __init__(self, sections: list[dict[str, Any]]) -> None:
        self.vocab: dict[str, int] = {}
        self.total_vocab_count: int = 1
        self._build_vocab(sections)

    def _build_vocab(self, sections: list[dict[str, Any]]) -> None:
        """Build a clean English + ML vocabulary from properly spaced tokens."""
        freq: Counter[str] = Counter()
        for s in sections:
            for w in re.findall(r"[A-Za-z]+", s.get("text", "")):
                if 3 <= len(w) <= 15:
                    freq[w.lower()] += 1
        self.vocab = {
            w: c for w, c in freq.items()
            if c >= 3 and w not in {"ing", "tion", "ment", "ness", "able", "ible", "Pre", "pre"}
        }
        for w in _SHORT_VALID_1 | _SHORT_VALID_2:
            self.vocab[w] = max(self.vocab.get(w, 0), 500)
        for w in VALID_LONG_WORDS:
            self.vocab[w] = max(self.vocab.get(w, 0), 50)
        self.total_vocab_count = max(sum(self.vocab.values()), 1)

    def segment_glued_token(self, token: str) -> str:
        """
        Segment a concatenated XeTeX token (e.g. 'Justafewyearsago') into
        spaced words using DP log-probability over the textbook vocabulary.
        Returns original token if no clean segmentation is found.
        """
        low = token.lower()
        if len(token) <= 14 or low in self.vocab or low in VALID_LONG_WORDS:
            return token

        n = len(low)
        best: list[tuple[float, list[str]]] = [(-1e9, [])] * (n + 1)
        best[0] = (0.0, [])

        for i in range(1, n + 1):
            for j in range(max(0, i - 16), i):
                part = low[j:i]
                if part in self.vocab:
                    if len(part) == 1 and part not in _SHORT_VALID_1:
                        continue
                    if len(part) == 2 and part not in _SHORT_VALID_2:
                        continue
                    # Log probability minus split penalty to prefer longer whole words
                    prob = math.log(self.vocab[part] / self.total_vocab_count) - 3.2
                    score = best[j][0] + prob
                    if score > best[i][0]:
                        best[i] = (score, best[j][1] + [token[j:i]])

        if best[n][1] and len(best[n][1]) > 1:
            return " ".join(best[n][1])
        return token

    @staticmethod
    def audit_text(text: str) -> dict[str, Any]:
        """Audit raw extracted text for PDF extraction problems."""
        words = re.findall(r"[A-Za-z]+", text)
        glued = [
            w for w in words
            if len(w) >= 18 and w.lower() not in VALID_LONG_WORDS
        ]
        hyphen_breaks = len(re.findall(r"\w-\n\w", text))
        continued_artifacts = len(re.findall(r"\(continuedfrompreviouspage\)", text, re.I))
        non_ascii = sum(1 for c in text if ord(c) > 127)
        missing_punct_space = len(re.findall(r"[A-Za-z][,;][A-Za-z]", text))

        return {
            "total_alpha_tokens": len(words),
            "glued_tokens_count": len(glued),
            "glued_tokens_sample": glued[:5],
            "hyphen_breaks": hyphen_breaks,
            "continued_artifacts": continued_artifacts,
            "non_ascii_chars": non_ascii,
            "missing_punct_space": missing_punct_space,
        }

    def normalize_text(self, text: str) -> str:
        """
        Produce a normalized copy of `text` without mutating the input:
        1. Normalize Unicode ligatures & smart quotes.
        2. Remove `(continuedfrompreviouspage)` artifacts.
        3. Rejoin hyphenated line breaks.
        4. Fix missing spaces after punctuation where safe.
        5. Segment glued XeTeX alphabetic tokens >= 13 chars.
        """
        t = unicodedata.normalize("NFKC", text)
        t = (
            t.replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u2014", " - ")
            .replace("\u2013", "-")
        )
        t = re.sub(r"\(continuedfrompreviouspage\)", " ", t, flags=re.I)
        t = re.sub(r"(\w+)-\n(\w+)", r"\1\2", t)

        # Fix missing space after comma/semicolon between letters (e.g. 'ago,there' -> 'ago, there')
        t = re.sub(r"([A-Za-z])([,;])([A-Za-z])", r"\1\2 \3", t)

        # Segment glued long alphabetic runs (outside code/URLs)
        def _replace_long(m: re.Match[str]) -> str:
            tok = m.group(0)
            return self.segment_glued_token(tok)

        lines_out: list[str] = []
        for ln in t.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            # Do not segment inside URLs or code lines
            if "http" in ln_s or any(
                ln_s.startswith(p) for p in ("def ", "class ", "import ", "from ", ">>>", "@save")
            ):
                lines_out.append(ln_s)
            else:
                lines_out.append(re.sub(r"\b[A-Za-z]{15,}\b", _replace_long, ln_s))

        return re.sub(r"\s+", " ", " ".join(lines_out)).strip()


def build_normalized_sections_file(
    sections_path: str | Path = "data/processed/sections.json",
    output_path: str | Path = "data/processed/sections_normalized.json",
    registry_path: str | Path = "data/datasets/section_registry.json",
) -> dict[str, Any]:
    """
    Create `sections_normalized.json` alongside `sections.json` without
    altering the original extracted source text.
    """
    sec_p = Path(sections_path)
    out_p = Path(output_path)
    reg_p = Path(registry_path)

    sections = json.loads(sec_p.read_text(encoding="utf-8"))
    reg = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else []
    reg_map = {i: r.get("section_id") for i, r in enumerate(reg)}

    normalizer = TextNormalizer(sections)
    normalized_records: list[dict[str, Any]] = []

    aggregate_audit = Counter()

    for idx, s in enumerate(sections):
        raw_txt = s.get("text", "")
        audit = normalizer.audit_text(raw_txt)
        norm_txt = normalizer.normalize_text(raw_txt)
        norm_audit = normalizer.audit_text(norm_txt)

        aggregate_audit["sections_total"] += 1
        aggregate_audit["raw_glued_tokens"] += audit["glued_tokens_count"]
        aggregate_audit["norm_glued_tokens"] += norm_audit["glued_tokens_count"]
        aggregate_audit["hyphen_breaks"] += audit["hyphen_breaks"]
        aggregate_audit["continued_artifacts"] += audit["continued_artifacts"]
        aggregate_audit["non_ascii_chars"] += audit["non_ascii_chars"]

        normalized_records.append({
            "section_id": reg_map.get(idx) or s.get("section_id") or f"sec_{idx + 1:04d}",
            "title": s.get("title", ""),
            "page": s.get("page", 1),
            "end_page": s.get("end_page", s.get("page", 1)),
            "original_text": raw_txt,
            "normalized_text": norm_txt,
            "raw_audit": audit,
            "normalized_glued_remaining": norm_audit["glued_tokens_count"],
        })

    out_p.write_text(
        json.dumps(normalized_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Saved separately normalized sections to {out_p}")
    return dict(aggregate_audit)
