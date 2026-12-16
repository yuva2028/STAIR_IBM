"""
tests/test_phase4_improvements.py
────────────────────────────────
Verifies V4 batch reconstruction, SectionFetcher exact ID matching, V4 dataset
splits, BM25 Top-20 shortlist prompt formatting, and new backend endpoints.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import RetrievalRequest  # noqa: E402
from app.services.stair_service import MockStairService  # noqa: E402
from src.stair.section_fetcher import SectionFetcher  # noqa: E402
from src.stair.shortlist import BM25Shortlister  # noqa: E402


def test_section_fetcher_resolves_long_registry_ids_directly() -> None:
    fetcher = SectionFetcher()
    fetched = fetcher.fetch_section("sec_0042_derivatives_and_differentiation")
    assert fetched.section_title == "Derivatives and Differentiation"
    assert fetched.page == 85
    assert fetched.end_page == 88


def test_v4_reconstruction_and_dataset_artifacts_exist_and_clean() -> None:
    audit = json.loads(
        (REPO_ROOT / "data/processed/reconstruction_audit_v4.json").read_text(encoding="utf-8")
    )
    assert audit["total_sections"] == 777
    assert audit["before_duplicate_groups"] == 105
    assert audit["after_duplicate_groups"] <= 2
    assert audit["sections_trimmed"] > 500

    v4_stats = json.loads(
        (REPO_ROOT / "data/datasets/v4/dataset_v4_stats.json").read_text(encoding="utf-8")
    )
    assert v4_stats["train_samples"] >= 1500
    assert v4_stats["covered_leaf_sections"] >= 770


def test_bm25_shortlister_ranks_and_formats_compact_prompt() -> None:
    sl = BM25Shortlister()
    cands = sl.shortlist("How is the derivative of a scalar function defined?", top_k=20)
    assert len(cands) == 20
    assert any(c.section_id == "sec_0042_derivatives_and_differentiation" for c in cands)

    prompt = sl.format_shortlist_prompt(
        "How is the derivative of a scalar function defined?",
        cands,
        target_alias="Bi",
    )
    assert "Candidate Textbook Sections:" in prompt
    assert "Target Section Alias: Bi" in prompt
    assert len(prompt) < 8000


def test_backend_section_content_compare_and_v4_audit() -> None:
    svc = MockStairService(mode="mock")

    sec = svc.get_section_content("sec_0042_derivatives_and_differentiation")
    assert sec is not None
    assert sec.title == "Derivatives and Differentiation"
    assert sec.reconstructedText is not None
    assert sec.removedChars and sec.removedChars > 1000

    cmp_res = svc.compare_with_bm25(RetrievalRequest(question="Explain derivatives and differentiation"))
    assert cmp_res.stairResult.sectionAlias == "Bi"
    assert cmp_res.bm25TopHit is not None
    assert len(cmp_res.bm25Candidates) == 3

    dq = svc.get_data_quality()
    assert dq.v4Audit is not None
    assert dq.v4Audit["after_duplicate_groups"] <= 2
