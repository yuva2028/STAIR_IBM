"""
STAIR package — Structure-Aware Information Retriever.

Sub-packages:
  stair.pdf       — PDF loading, text extraction, ToC parsing
  stair.structure — Hierarchical document tree builder
  stair.retrieval — BM25 + dense hybrid retriever
  stair.generation — LLM answer generation with citations
"""

__version__ = "0.1.0"
__author__ = "STAIR Mini-Project Team"

# Re-export modern STAIR core components
try:
    from src.stair import (
        FetchedSection,
        PredictionResult,
        SectionFetcher,
        STAIRDatasetBuilder,
        STAIRRetriever,
        STAIRTrainer,
        STAIRTrainerConfig,
        ToCSerializer,
    )
except ImportError:
    pass

