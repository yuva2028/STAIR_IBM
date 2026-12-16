"""
rag/indexing.py
───────────────
Vector index for Traditional Flat-Chunk RAG (`Chunk` objects from `rag.chunking`).

Uses `faiss.IndexFlatIP` (cosine similarity on L2-normalized embeddings) when
FAISS native bindings are permitted by OS policy, and automatically falls back
to an exact NumPy cosine similarity index with identical API and persistence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from loguru import logger

from rag.chunking import Chunk
from rag.embeddings import EmbeddingEngine


@dataclass
class IndexedHit:
    chunk_id: str
    text: str
    start_page: int
    end_page: int
    score: float


class FAISSChunkIndex:
    """Build, save, load, and search dense chunk vectors."""

    def __init__(self, embedder: Optional[EmbeddingEngine] = None) -> None:
        self.embedder = embedder or EmbeddingEngine()
        self.chunks: list[dict[str, Any]] = []
        self.vectors: np.ndarray = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._faiss_index = None
        self.backend_name = "numpy-cosine"

    def build(self, chunks: list[Chunk | dict[str, Any]]) -> None:
        self.chunks = [
            c.to_dict() if isinstance(c, Chunk) else dict(c)
            for c in chunks
        ]
        if not self.chunks:
            self.vectors = np.zeros((0, self.embedder.dim), dtype=np.float32)
            self._faiss_index = None
            return

        texts = [c["text"] for c in self.chunks]
        self.vectors = self.embedder.encode(texts)
        self._build_native_index()

    def _build_native_index(self) -> None:
        if len(self.vectors) == 0:
            self._faiss_index = None
            return
        try:
            import faiss  # type: ignore

            idx = faiss.IndexFlatIP(self.vectors.shape[1])
            idx.add(self.vectors)
            self._faiss_index = idx
            self.backend_name = "faiss-IndexFlatIP"
        except Exception:
            self._faiss_index = None
            self.backend_name = "numpy-cosine"

    def search(self, query: str, top_k: int = 5) -> list[IndexedHit]:
        if not self.chunks or len(self.vectors) == 0:
            return []

        k = min(top_k, len(self.chunks))
        q_vec = self.embedder.encode_query(query).reshape(1, -1)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, k)
            ranked = list(zip(indices[0].tolist(), scores[0].tolist()))
        else:
            sims = (self.vectors @ q_vec[0]).astype(float)
            top_indices = np.argsort(-sims)[:k].tolist()
            ranked = [(i, float(sims[i])) for i in top_indices]

        hits: list[IndexedHit] = []
        for idx, score in ranked:
            if idx < 0 or idx >= len(self.chunks):
                continue
            ch = self.chunks[idx]
            hits.append(
                IndexedHit(
                    chunk_id=str(ch["chunk_id"]),
                    text=str(ch["text"]),
                    start_page=int(ch["start_page"]),
                    end_page=int(ch["end_page"]),
                    score=round(float(score), 4),
                )
            )
        return hits

    def save(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8"
        )
        np.save(out_dir / "vectors.npy", self.vectors)
        logger.info(f"Saved {len(self.chunks)} indexed chunks to {out_dir}")
        return out_dir

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedder: Optional[EmbeddingEngine] = None,
    ) -> "FAISSChunkIndex":
        in_dir = Path(directory)
        inst = cls(embedder=embedder)
        inst.chunks = json.loads((in_dir / "chunks.json").read_text(encoding="utf-8"))
        inst.vectors = np.load(in_dir / "vectors.npy").astype(np.float32)
        inst._build_native_index()
        return inst
