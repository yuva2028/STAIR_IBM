"""
rag/embeddings.py
─────────────────
Dense embedding generation for Traditional RAG and STAIR Hybrid Retrieval.

Uses `sentence-transformers/all-MiniLM-L6-v2` via PyTorch + `transformers`
(avoiding `scipy`/`sklearn` native DLL dependencies where restricted by OS
Application Control policies) and falls back cleanly to a deterministic
384-dimensional TF-IDF + char-ngram hashed projection if offline.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

import numpy as np
from loguru import logger


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class EmbeddingEngine:
    """Generates L2-normalized dense embeddings for chunks, sections, and queries."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dim: int = 384,
        allow_download: bool = False,
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self.backend_name = "hashed-subword-projection"
        self._tokenizer = None
        self._model = None
        self._device = "cpu"

        self._try_load_transformer(allow_download=allow_download)

    def _try_load_transformer(self, allow_download: bool) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=not allow_download
            )
            mdl = AutoModel.from_pretrained(
                self.model_name, local_files_only=not allow_download
            )
            mdl.eval()
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            mdl.to(self._device)
            self._tokenizer = tok
            self._model = mdl
            self.dim = int(getattr(mdl.config, "hidden_size", self.dim))
            self.backend_name = f"transformers:{self.model_name}"
            logger.info(f"EmbeddingEngine loaded {self.backend_name} on {self._device}")
        except Exception as exc:
            logger.info(
                f"Using deterministic offline {self.dim}d projection fallback "
                f"(transformer not cached/available: {type(exc).__name__})."
            )

    def _encode_projection(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            low = text.lower()
            tokens = re.findall(r"[a-z0-9]+", low)
            # Combine unigrams, bigrams, and 4-char subwords for lexical + morphological similarity
            features: list[tuple[str, float]] = [(f"w:{t}", 1.5) for t in tokens]
            for i in range(len(tokens) - 1):
                features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.2))
            for t in tokens:
                if len(t) >= 4:
                    for k in range(len(t) - 3):
                        features.append((f"c:{t[k:k+4]}", 0.5))

            for feat, weight in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 17) & 1) else -1.0
                mat[row_idx, bucket] += sign * weight
        return _l2_normalize(mat)

    def encode(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        items = [t if t else " " for t in texts]
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self._model is not None and self._tokenizer is not None:
            import torch

            all_vecs: list[np.ndarray] = []
            for start in range(0, len(items), batch_size):
                batch = items[start : start + batch_size]
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to(self._device)
                with torch.no_grad():
                    out = self._model(**enc)
                    mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                    summed = torch.sum(out.last_hidden_state * mask, dim=1)
                    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                    pooled = (summed / counts).cpu().numpy()
                all_vecs.append(pooled)
            return _l2_normalize(np.vstack(all_vecs))

        return self._encode_projection(items)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query])[0]
