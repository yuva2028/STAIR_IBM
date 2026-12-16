"""stair.dataset — Milestone 3 validation and dataset generation sub-package."""

from stair.dataset.generator import (
    DEFAULT_CATEGORY_QUOTAS,
    DEFAULT_SPLIT_QUOTAS,
    REQUIRED_RECORD_FIELDS,
    DatasetGenerator,
    DatasetRecord,
    ExtractiveQuestionGenerator,
    OllamaQuestionGenerator,
    detect_local_ollama,
    extract_clean_sentences,
    split_dataset_section_aware,
    verify_dataset_quality,
)
from stair.dataset.validator import (
    SectionRecord,
    ValidationReport,
    load_and_validate_corpus,
    make_section_id,
)

__all__ = [
    "DEFAULT_CATEGORY_QUOTAS",
    "DEFAULT_SPLIT_QUOTAS",
    "REQUIRED_RECORD_FIELDS",
    "DatasetGenerator",
    "DatasetRecord",
    "ExtractiveQuestionGenerator",
    "OllamaQuestionGenerator",
    "SectionRecord",
    "ValidationReport",
    "detect_local_ollama",
    "extract_clean_sentences",
    "load_and_validate_corpus",
    "make_section_id",
    "split_dataset_section_aware",
    "verify_dataset_quality",
]
