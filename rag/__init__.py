"""
rag package — Traditional Retrieval-Augmented Generation pipeline.

Modules:
  rag.chunking    — text splitting into overlapping chunks
  rag.embeddings  — embedding generation with SentenceTransformers
  rag.indexing    — FAISS index build / save / load / search
  rag.generation  — answer generation via local LLM (Ollama)
"""

__version__ = "0.1.0"
