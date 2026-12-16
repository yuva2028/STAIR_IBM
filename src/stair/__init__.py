"""
src/stair — Structure-Aware Information Retriever (STAIR).

Core Modules:
- dataset_builder: Table of Contents serialization and query-to-leaf-section dataset generation.
- train: Parameter-efficient LoRA fine-tuning pipeline for Qwen2.5-0.5B-Instruct.
- retriever: STAIR inference engine for section prediction with validation & graceful fallback.
- section_fetcher: Retrieves section text, page numbers, chapter context, and citation metadata.
"""

from src.stair.dataset_builder import STAIRDatasetBuilder, ToCSerializer
from src.stair.retriever import PredictionResult, STAIRRetriever
from src.stair.section_fetcher import FetchedSection, SectionFetcher
from src.stair.train import STAIRTrainer, STAIRTrainerConfig

__all__ = [
    "STAIRDatasetBuilder",
    "ToCSerializer",
    "STAIRTrainer",
    "STAIRTrainerConfig",
    "STAIRRetriever",
    "PredictionResult",
    "SectionFetcher",
    "FetchedSection",
]
