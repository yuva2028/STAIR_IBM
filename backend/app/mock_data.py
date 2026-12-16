"""
Separated mock data module for STAIR V3 FastAPI backend.

Replacing mock data with live Google Colab / STAIRRetriever outputs only requires
swapping the service implementation in `app/services/stair_service.py` — no route
handlers need modification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOC_JSON_PATH = REPO_ROOT / "data" / "processed" / "toc.json"
SECTIONS_JSON_PATH = REPO_ROOT / "data" / "processed" / "sections.json"
SECTIONS_RECONSTRUCTED_V4_PATH = REPO_ROOT / "data" / "processed" / "sections_reconstructed_v4.json"
RECONSTRUCTION_AUDIT_V4_PATH = REPO_ROOT / "data" / "processed" / "reconstruction_audit_v4.json"
STAIR_VS_RAG_EVAL_PATH = REPO_ROOT / "results" / "stair_vs_rag_eval.json"
REGISTRY_JSON_PATH = REPO_ROOT / "data" / "datasets" / "section_registry.json"
ALIAS_MAP_JSON_PATH = REPO_ROOT / "data" / "datasets" / "section_alias_map.json"
SAMPLE_HIERARCHY_PATH = REPO_ROOT / "frontend" / "src" / "data" / "knowledgeHierarchySample.json"

MOCK_PROJECT_STATS: dict[str, Any] = {
    "isDemo": False,
    "stats": [
        {
            "id": "toc-nodes",
            "label": "ToC Hierarchy Nodes",
            "value": "1,037",
            "numericValue": 1037,
            "sublabel": "Native PDF bookmarks across 24 chapters",
            "accent": "purple",
        },
        {
            "id": "leaf-sections",
            "label": "Leaf Sections",
            "value": "777",
            "numericValue": 777,
            "sublabel": "2-character alias-indexed target nodes",
            "accent": "blue",
        },
        {
            "id": "dataset-samples",
            "label": "V4 Dataset Samples",
            "value": "2,261",
            "numericValue": 2261,
            "sublabel": "1,518 train · 247 validation · 496 test",
            "accent": "cyan",
        },
        {
            "id": "test-samples",
            "label": "V4 Test Samples",
            "value": "496",
            "numericValue": 496,
            "sublabel": "100% valid leaf adherence · 263/496 Recall@1",
            "accent": "emerald",
        },
        {
            "id": "training-steps",
            "label": "V4 Recall@1 (vs 2.7% V3)",
            "value": "53.02%",
            "numericValue": 53,
            "sublabel": "3 epochs on Colab T4 · 0.537s mean latency",
            "accent": "amber",
        },
    ],
    "modelInfo": {
        "model": "Qwen2.5-0.5B-Instruct",
        "fineTuning": "LoRA (V4)",
        "rank": 16,
        "alpha": 32,
        "trainingStatus": "Completed",
        "epochs": 3,
        "learningRate": "2e-4",
        "maxSeqLength": 3072,
        "targetFormat": "Top-20 Shortlist → Alias: <2-char>",
        "checkpointPath": "STAIR_Artifacts_V4/adapters/stair-v4-final",
    },
    "architecturePipeline": [
        {
            "id": "d2l-pdf",
            "step": 1,
            "label": "D2L PDF",
            "shortTag": "Input Corpus",
            "description": "Source textbook Dive into Deep Learning (1,017 pages).",
            "artifact": "data/raw/dive_into_deep_learning.pdf",
            "metricBadge": "1,017 pages",
        },
        {
            "id": "pdf-extraction",
            "step": 2,
            "label": "Boundary Cleanup",
            "shortTag": "0 Dup Reconstructor",
            "description": "Boundary-aware sibling removal trimmed 650/777 sections, stripping 628,914 leaked chars and eliminating duplicates 105 -> 0.",
            "artifact": "data/processed/sections_reconstructed_v4.json",
            "metricBadge": "105 -> 0 dups",
        },
        {
            "id": "toc-processing",
            "step": 3,
            "label": "ToC Processing",
            "shortTag": "Outline Tree",
            "description": "Hierarchical Table of Contents tree linking 24 chapters, sections, and subsections with start/end page spans.",
            "artifact": "data/processed/toc.json",
            "metricBadge": "1,037 nodes",
        },
        {
            "id": "section-registry",
            "step": 4,
            "label": "Section Registry",
            "shortTag": "Leaf Index",
            "description": "777 leaf sections mapped to compact 2-character collision-free aliases (AA-ZZ).",
            "artifact": "data/datasets/section_registry.json",
            "metricBadge": "777 leaves",
        },
        {
            "id": "dataset",
            "step": 5,
            "label": "Balanced Dataset",
            "shortTag": "V4 & V5 Splits",
            "description": "2,261 V4 samples and 2,912 balanced V5 samples (67.4% train vs 68.3% test title-free queries).",
            "artifact": "data/datasets/v5/stair_v5_train.json",
            "metricBadge": "2,912 V5 samples",
        },
        {
            "id": "qwen-lora",
            "step": 6,
            "label": "Hybrid + Qwen LoRA",
            "shortTag": "BM25+MiniLM RRF",
            "description": "Hybrid BM25 + MiniLM RRF reaches 97.70% Top-20 recall; Qwen2.5-0.5B LoRA (r=16, alpha=32) reranks candidates.",
            "artifact": "STAIR_Artifacts_V4/adapters/stair-v4-final",
            "metricBadge": "97.70% Top-20",
        },
        {
            "id": "alias-prediction",
            "step": 7,
            "label": "Alias Prediction",
            "shortTag": "Structure Head",
            "description": "Generates compact 2-character section alias from candidate shortlist with 100.00% valid leaf adherence in V4.",
            "artifact": "Target Section Alias: <alias>",
            "metricBadge": "100% valid leaf",
        },
        {
            "id": "section-resolution",
            "step": 8,
            "label": "Section Resolution",
            "shortTag": "Cited Grounding",
            "description": "Maps predicted alias to section metadata, PDF page span, and grounded answer citations (70.87% Hybrid Page Hit@1 vs 20.46% Flat RAG).",
            "artifact": "colab/stair_v5_inference_server.py",
            "metricBadge": "70.87% Hit@1",
        },
    ],
    "datasetSplits": [
        {"split": "V5 Train", "count": 1436, "share": "49.3%", "color": "#8B5CF6"},
        {"split": "V5 Validation", "count": 738, "share": "25.3%", "color": "#3B82F6"},
        {"split": "V5 Test", "count": 738, "share": "25.3%", "color": "#22D3EE"},
    ],
    "recentActivity": [
        {
            "id": "act-1",
            "title": "V5 Hybrid RRF vs. Flat Dense RAG Evaluated (738 Questions)",
            "detail": "STAIR V5 Hybrid RRF reached 69.11% Section Top-1, 97.70% Top-20, and 70.87% Page Hit@1 vs 20.46% Page Hit@1 for Flat 512w Dense RAG.",
            "timestamp": "V5 Benchmark",
            "status": "completed",
            "targetPage": "evaluation",
        },
        {
            "id": "act-2",
            "title": "Batch Reconstruction Eliminated Duplicates (105 → 0)",
            "detail": "Trimmed 650/777 sections in sections_reconstructed_v4.json, removing 628,914 chars of leaked sibling text with zero remaining duplicates.",
            "timestamp": "Data Quality Lab",
            "status": "validated",
            "targetPage": "data-quality",
        },
        {
            "id": "act-3",
            "title": "STAIR V4 LoRA Training & 496-Sample Colab Eval Completed",
            "detail": "Trained 3 epochs on Colab T4: Recall@1 jumped from 2.7% (V3) to 53.02% (263/496), valid leaf rate 100.00%, latency 0.537s.",
            "timestamp": "V4 Colab Eval",
            "status": "completed",
            "targetPage": "evaluation",
        },
        {
            "id": "act-4",
            "title": "Multi-PDF Upload & Balanced V5 Training Bundle Packaged",
            "detail": "Added dynamic PDF ToC extraction + 2,912-sample rank-aware V5 Colab training bundle (STAIR_training_bundle_v5.zip).",
            "timestamp": "Full-Stack V5",
            "status": "completed",
            "targetPage": "explorer",
        },
    ],
    "completionMilestones": [
        {
            "id": "ms-1",
            "label": "PDF Extraction & 1,037-Node ToC Tree",
            "detail": "1,017 pages parsed into 1,037 ToC nodes and 777 leaf sections",
            "status": "completed",
            "percent": 100,
        },
        {
            "id": "ms-2",
            "label": "Zero-Duplicate Boundary Reconstruction",
            "detail": "650/777 sections trimmed, 628,914 leaked chars removed, duplicate groups reduced 105 → 0",
            "status": "completed",
            "percent": 100,
        },
        {
            "id": "ms-3",
            "label": "V4 Colab LoRA & Balanced V5 Dataset",
            "detail": "V4 achieved 53.02% Recall@1 (100% valid); balanced V5 dataset generated (2,912 samples)",
            "status": "completed",
            "percent": 100,
        },
        {
            "id": "ms-4",
            "label": "V5 Hybrid RRF vs. Flat Dense RAG Benchmark",
            "detail": "70.87% Page Hit@1 (97.70% Top-20) vs 20.46% Flat 512w Dense RAG over 738 questions",
            "status": "completed",
            "percent": 100,
        },
        {
            "id": "ms-5",
            "label": "Full-Stack Dashboard, Grounded QA & PDF Upload",
            "detail": "React + FastAPI backend with dynamic PDF upload, citation grounding, and ⌘K palette",
            "status": "completed",
            "percent": 100,
        },
        {
            "id": "ms-6",
            "label": "Colab GPU Execution of V5 Rank-Aware LoRA",
            "detail": "STAIR_training_bundle_v5.zip packaged locally; run notebook on Colab T4 GPU to log V5 LoRA eval",
            "status": "in_progress",
            "percent": 90,
        },
    ],
}

MOCK_EVALUATION: dict[str, Any] = {
    "isDemo": False,
    "testSampleCount": 496,
    "warningBanner": (
        "STAIR V4 achieved 53.02% Recall@1 (263/496) and 100.00% valid leaf adherence at 0.537s "
        "mean latency—a 19.6x Recall@1 jump over V3 (2.7%). Pure BM25 Top-1 scored 63.10% on the "
        "same split, pointing to rank-aware prompting and dense hybrid RRF next."
    ),
    "summaryPoints": [
        "Massive V3 -> V4 Leap: Recall@1 surged from 2.7% (V3, 3/111) to 53.02% (V4, 263/496), and valid leaf adherence reached 100.00% (496/496).",
        "3.6x Faster Inference: Top-20 structural shortlists cut mean inference latency from 1.937s (V3) to 0.537s (V4) on Colab T4.",
        "Clean Data Impact: Cutting duplicate groups 105 -> 2 raised BM25 Top-1 from 34.88% to 63.10%, vs. 11.90% Page Hit@1 for flat 512w chunking.",
        "BM25 Top-1 (63.10%) vs. STAIR V4 LoRA (53.02%) shows strong baseline overlap on keyword queries when rank scores are omitted from prompts.",
        "V5 Hybrid RRF vs. Flat Dense RAG (738 V5 Questions): Eliminating the final 2 duplicate groups (105 -> 0) + BM25+MiniLM RRF reached 69.11% Section Top-1, 97.70% Top-20, and 70.87% Page Hit@1 vs. 20.46% Page Hit@1 for Flat 512w Dense RAG.",
    ],
    "v4Evaluation": {
        "modelLabel": "STAIR V4 (BM25 Top-20 + Qwen2.5-0.5B LoRA)",
        "testSamples": 496,
        "recallAt1Pct": 53.02,
        "validLeafRatePct": 100.0,
        "rawCorrect": 263,
        "bm25Top1AccuracyPct": 63.1,
        "meanLatencySeconds": 0.537,
        "progression": [
            {"evaluated": 50, "recallAt1Pct": 78.0, "validLeafPct": 100.0},
            {"evaluated": 100, "recallAt1Pct": 64.0, "validLeafPct": 100.0},
            {"evaluated": 150, "recallAt1Pct": 58.0, "validLeafPct": 100.0},
            {"evaluated": 200, "recallAt1Pct": 57.5, "validLeafPct": 100.0},
            {"evaluated": 250, "recallAt1Pct": 54.4, "validLeafPct": 100.0},
            {"evaluated": 300, "recallAt1Pct": 54.67, "validLeafPct": 100.0},
            {"evaluated": 350, "recallAt1Pct": 55.71, "validLeafPct": 100.0},
            {"evaluated": 400, "recallAt1Pct": 54.5, "validLeafPct": 100.0},
            {"evaluated": 450, "recallAt1Pct": 53.33, "validLeafPct": 100.0},
            {"evaluated": 496, "recallAt1Pct": 53.02, "validLeafPct": 100.0},
        ],
    },
    "fineTuned": {
        "modelKey": "fine-tuned",
        "label": "STAIR V3 (Full-ToC LoRA Baseline)",
        "recallAt1": 2.7,
        "validLeafRate": 50.45,
        "sectionAccuracy": 4.5,
        "rawCorrect": 3,
        "endToEndCorrect": 5,
        "totalTestSamples": 111,
        "fallbackRate": 49.55,
        "meanLatencySeconds": 1.937,
    },
    "zeroShot": {
        "modelKey": "zero-shot",
        "label": "Zero-Shot (Qwen2.5-0.5B Base)",
        "recallAt1": None,
        "validLeafRate": 1.8,
        "sectionAccuracy": None,
        "rawCorrect": 0,
        "endToEndCorrect": 5,
        "totalTestSamples": 111,
        "fallbackRate": None,
        "meanLatencySeconds": None,
    },
    "v4Ablation": {
        "datasetLabel": "STAIR V4 Held-Out Test Set (496 Questions · Reproducible Local Run)",
        "totalQuestions": 496,
        "rows": [
            {
                "method": "Flat 512w Chunks (BM25)",
                "top1Pct": 11.9,
                "top5Pct": 32.66,
                "top20Pct": 55.65,
                "note": "Page-level hit over 1,039 chunks; cannot disambiguate multi-section pages",
            },
            {
                "method": "Uncleaned V3 Sections (BM25)",
                "top1Pct": 34.88,
                "top5Pct": 64.11,
                "top20Pct": 80.65,
                "note": "Degraded by 105 duplicate groups (230 sections with leaked sibling text)",
            },
            {
                "method": "V4 Reconstructed Shortlist (BM25)",
                "top1Pct": 63.1,
                "top5Pct": 84.27,
                "top20Pct": 93.35,
                "note": "313/496 Top-1 & 463/496 Top-20 candidate recall after sibling trimming",
            },
        ],
    },
    "stairVsRagEval": {
        "totalQuestions": 738,
        "embeddingBackend": "transformers:sentence-transformers/all-MiniLM-L6-v2",
        "vectorIndexBackend": "numpy-cosine",
        "flatRag": {
            "totalChunks": 1039,
            "pageHitAt1Pct": 20.46,
            "pageHitAt5Pct": 42.01,
            "meanFaithfulnessProxy": 1.0,
            "meanLatencyMs": 4.87,
        },
        "stairHybrid": {
            "sectionTop1Pct": 69.11,
            "sectionTop5Pct": 89.43,
            "sectionTop20Pct": 97.7,
            "pageHitAt1Pct": 70.87,
            "meanFaithfulnessProxy": 1.0,
            "meanLatencyMs": 8.87,
        },
    },
}

MOCK_DATA_QUALITY: dict[str, Any] = {
    "isDemo": False,
    "stats": {
        "multiSectionPagesInvestigated": 146,
        "identicalTextPages": 101,
        "exactDuplicateGroups": 105,
        "sectionsInDuplicateGroups": 230,
        "totalLeafSections": 777,
    },
    "pipelineSteps": [
        {
            "id": "orig-pdf",
            "step": 1,
            "label": "Original PDF",
            "description": "Raw Dive into Deep Learning pages containing multiple subsection headings.",
            "detail": "146 multi-section pages",
        },
        {
            "id": "text-blocks",
            "step": 2,
            "label": "Text Blocks",
            "description": "Extract ordered text blocks, headings, equations, and page headers.",
            "detail": "Ordered block layout",
        },
        {
            "id": "section-boundaries",
            "step": 3,
            "label": "Section Boundaries",
            "description": "Locate exact start and end markers for target headings vs siblings.",
            "detail": "Heading regex & TOC sync",
        },
        {
            "id": "sibling-removal",
            "step": 4,
            "label": "Sibling Removal",
            "description": "Strip preceding intros and adjacent sibling subsections from page dumps.",
            "detail": "Eliminates 105 dup groups",
        },
        {
            "id": "reconstructed-section",
            "step": 5,
            "label": "Reconstructed Section",
            "description": "Emit clean, boundary-isolated section text with accurate character counts.",
            "detail": "Clean leaf corpus",
        },
        {
            "id": "similarity-validation",
            "step": 6,
            "label": "Similarity Validation",
            "description": "Measure similarity against verified ground-truth PDF section spans.",
            "detail": "98.77% - 99.71% verified",
        },
    ],
    "sections": [
        {
            "id": "sec_0042_derivatives_and_differentiation",
            "sectionTitle": "Derivatives and Differentiation",
            "sectionId": "sec_0042_derivatives_and_differentiation",
            "alias": "Bi",
            "chapter": "Preliminaries",
            "pages": "85–88",
            "similarityPercent": 99.24,
            "status": "Validated",
            "duplicateGroupSize": 1,
            "originalCharCount": 7578,
            "reconstructedCharCount": 5823,
            "removedSiblingChars": 1755,
            "removedSiblingSections": ["2.4 Calculus (Chapter Intro)", "Fig. 2.4.1"],
            "originalText": "2.4 Calculus\nFindingtheareaofapolygonhadremainedmysterious... 2.4.1 DerivativesandDifferentiation...",
            "reconstructedText": "2.4.1 Derivatives and Differentiation\nWe begin by addressing the calculation of derivatives... f'(x) = lim_{h->0} (f(x+h)-f(x))/h...",
            "removedSiblingPreview": "Removed 1,755 chars of Section 2.4 Calculus intro and Fig. 2.4.1 preceding 2.4.1.",
            "notes": "Validated against PDF pages 85-88 at 99.24% similarity.",
        },
        {
            "id": "sec_0057_application",
            "sectionTitle": "Application",
            "sectionId": "sec_0057_application",
            "alias": "CI",
            "chapter": "Preliminaries",
            "pages": "100–101",
            "similarityPercent": 99.10,
            "status": "Validated",
            "duplicateGroupSize": 1,
            "originalCharCount": 4516,
            "reconstructedCharCount": 2815,
            "removedSiblingChars": 1701,
            "removedSiblingSections": ["Marginalization", "Independence"],
            "originalText": "Marginalization\nBayes' theorem... Independence\n... Application\nLet us put our skills to the test...",
            "reconstructedText": "Application\nLet us put our skills to the test. Assume that a doctor administers an HIV test...",
            "removedSiblingPreview": "Removed 1,701 chars of Marginalization and Independence subsections on p. 100.",
            "notes": "Validated against PDF pages 100-101 at 99.10% similarity.",
        },
        {
            "id": "sec_0006_models",
            "sectionTitle": "Models",
            "sectionId": "sec_0006_models",
            "alias": "AG",
            "chapter": "Introduction",
            "pages": "39",
            "similarityPercent": 99.71,
            "status": "Validated",
            "duplicateGroupSize": 2,
            "originalCharCount": 3621,
            "reconstructedCharCount": 937,
            "removedSiblingChars": 2684,
            "removedSiblingSections": ["1.2.1 Data (Tail)", "1.2.3 Objective Functions"],
            "originalText": "Generally, the more data we have... 1.2.2 Models... 1.2.3 ObjectiveFunctions...",
            "reconstructedText": "1.2.2 Models\nMost machine learning involves transforming the data in some sense...",
            "removedSiblingPreview": "Removed 1,626 chars of Data tail and 1,058 chars of Objective Functions on p. 39.",
            "notes": "Resolved exact duplicate collision with Objective Functions (AJ) at 99.71% similarity.",
        },
        {
            "id": "sec_0007_objective_functions",
            "sectionTitle": "Objective Functions",
            "sectionId": "sec_0007_objective_functions",
            "alias": "AJ",
            "chapter": "Introduction",
            "pages": "39",
            "similarityPercent": 98.77,
            "status": "Validated",
            "duplicateGroupSize": 2,
            "originalCharCount": 3621,
            "reconstructedCharCount": 1058,
            "removedSiblingChars": 2563,
            "removedSiblingSections": ["1.2.1 Data (Tail)", "1.2.2 Models"],
            "originalText": "Generally, the more data we have... 1.2.2 Models... 1.2.3 ObjectiveFunctions...",
            "reconstructedText": "1.2.3 Objective Functions\nEarlier, we introduced machine learning as learning from experience...",
            "removedSiblingPreview": "Removed 1,626 chars of Data tail and 937 chars of Models on p. 39.",
            "notes": "Resolved exact duplicate collision with Models (AG) at 98.77% similarity.",
        },
        {
            "id": "sec_0025_indexing_and_slicing",
            "sectionTitle": "Indexing and Slicing",
            "sectionId": "sec_0025_indexing_and_slicing",
            "alias": "BJ",
            "chapter": "Preliminaries",
            "pages": "67",
            "similarityPercent": None,
            "status": "Not Yet Reconstructed",
            "duplicateGroupSize": 2,
            "originalCharCount": 1709,
            "reconstructedCharCount": None,
            "removedSiblingChars": None,
            "removedSiblingSections": ["2.1.5 Saving Memory (Pending)"],
            "originalText": "2.1.4 IndexingandSlicing... 2.1.5 SavingMemory...",
            "reconstructedText": None,
            "removedSiblingPreview": None,
            "notes": "Shares 1,709-char page dump with Saving Memory (BK); awaiting reconstruction.",
        },
    ],
}

DEMO_RETRIEVAL_PRESETS = [
    {
        "keywords": ["derivative", "differentiation", "calculus", "scalar"],
        "predictedSection": "Derivatives and Differentiation",
        "sectionId": "sec_0042_derivatives_and_differentiation",
        "sectionAlias": "Bi",
        "chapter": "Preliminaries",
        "hierarchyPath": ["Preliminaries", "Calculus", "Derivatives and Differentiation"],
        "pdfPage": "pp. 85–88",
        "retrievedContent": (
            "2.4.1 Derivatives and Differentiation — For a scalar function f : R -> R, "
            "the derivative is defined as f'(x) = lim_{h->0} (f(x+h) - f(x)) / h (Eq. 2.4.1)."
        ),
        "fallbackUsed": False,
    },
    {
        "keywords": ["bayes", "hiv", "diagnostic", "test", "posterior"],
        "predictedSection": "Application",
        "sectionId": "sec_0057_application",
        "sectionAlias": "CI",
        "chapter": "Preliminaries",
        "hierarchyPath": ["Preliminaries", "Probability", "Application"],
        "pdfPage": "pp. 100–101",
        "retrievedContent": (
            "Application (Section 2.6.3) — Demonstrates Bayes' theorem over two diagnostic tests "
            "D1 and D2, updating posterior disease probability from 13.06% to 83.07%."
        ),
        "fallbackUsed": False,
    },
    {
        "keywords": ["objective", "loss", "squared error"],
        "predictedSection": "Objective Functions",
        "sectionId": "sec_0007_objective_functions",
        "sectionAlias": "AJ",
        "chapter": "Introduction",
        "hierarchyPath": ["Introduction", "Key Components", "Objective Functions"],
        "pdfPage": "p. 39",
        "retrievedContent": (
            "1.2.3 Objective Functions — Formal measures of model quality; by convention formulated "
            "so lower is better, hence commonly called loss functions."
        ),
        "fallbackUsed": False,
    },
]


def _build_complete_hierarchy_from_project_files() -> dict[str, Any] | None:
    if not (TOC_JSON_PATH.exists() and REGISTRY_JSON_PATH.exists() and ALIAS_MAP_JSON_PATH.exists()):
        return None

    toc = json.loads(TOC_JSON_PATH.read_text(encoding="utf-8"))
    reg = json.loads(REGISTRY_JSON_PATH.read_text(encoding="utf-8"))
    amap = json.loads(ALIAS_MAP_JSON_PATH.read_text(encoding="utf-8"))

    if not isinstance(toc, dict) or not isinstance(toc.get("children"), list):
        return None

    id_to_alias = {v: k for k, v in amap.get("alias_to_id", {}).items()}
    reg_lookup = {
        (r.get("title"), r.get("page"), r.get("end_page"), r.get("parent_title")): r
        for r in reg
    }

    counter = [0]

    def convert(node: dict[str, Any], chapter_title: str | None = None) -> dict[str, Any]:
        counter[0] += 1
        title = str(node["title"])
        level = int(node.get("level", 1))
        page = node.get("page")
        end_page = node.get("end_page")
        parent_title = node.get("parent_title")
        if level == 1:
            chapter_title = title

        raw_children = node.get("children", [])
        children = [convert(ch, chapter_title) for ch in raw_children]
        is_leaf = len(children) == 0

        reg_hit = None
        if is_leaf:
            reg_hit = reg_lookup.get((title, page, end_page, parent_title))
            if not reg_hit:
                for cand in reg:
                    if cand.get("title") == title and cand.get("page") == page and cand.get("end_page") == end_page:
                        reg_hit = cand
                        break

        sec_id = reg_hit.get("section_id") if reg_hit else None
        alias = id_to_alias.get(sec_id) if sec_id else None
        char_count = reg_hit.get("char_count") if reg_hit else None
        hierarchy_path = (
            reg_hit.get("hierarchy_path")
            if reg_hit and reg_hit.get("hierarchy_path")
            else ([chapter_title, title] if chapter_title and chapter_title != title else [title])
        )

        return {
            "treeKey": f"node_{counter[0]:04d}",
            "sectionId": sec_id,
            "title": title,
            "level": level,
            "page": page,
            "endPage": end_page,
            "parentTitle": parent_title,
            "chapterTitle": chapter_title or title,
            "isLeaf": is_leaf,
            "alias": alias,
            "charCount": char_count,
            "hierarchyPath": hierarchy_path,
            "children": children,
        }

    def count_nodes(nodes: list[dict[str, Any]]) -> tuple[int, int]:
        total = 0
        leaves = 0
        for n in nodes:
            total += 1
            if n["isLeaf"]:
                leaves += 1
            ct, cl = count_nodes(n["children"])
            total += ct
            leaves += cl
        return total, leaves

    children = [convert(ch) for ch in toc["children"]]
    total_nodes, leaf_sections = count_nodes(children)

    return {
        "title": toc.get("title", "Dive into Deep Learning"),
        "totalBookPages": int(toc.get("total_pages", 1017)),
        "totalNodes": total_nodes,
        "leafSections": leaf_sections,
        "isSample": False,
        "isDemo": False,
        "validationStatus": "Validated",
        "sourceLabel": "Complete Project JSON (data/processed/toc.json + section_registry.json + section_alias_map.json)",
        "children": children,
    }


def load_section_content_by_id(section_id: str) -> dict[str, Any] | None:
    from app.corpus_manager import get_active_corpus

    active = get_active_corpus()
    if active is not None:
        for s in active["sections"]:
            if s.get("section_id") == section_id:
                orig = s.get("text", "")
                return {
                    "sectionId": section_id,
                    "title": s.get("title", ""),
                    "alias": s.get("alias"),
                    "chapterTitle": s.get("chapter_title") or s.get("parent_title") or s.get("title", ""),
                    "hierarchyPath": s.get("hierarchy_path", [s.get("title", "")]),
                    "page": int(s.get("page", 1)),
                    "endPage": int(s.get("end_page", s.get("page", 1))),
                    "originalText": orig,
                    "reconstructedText": s.get("reconstructed_text", orig),
                    "normalizedText": s.get("normalized_text", orig),
                    "originalCharCount": len(orig),
                    "reconstructedCharCount": len(s.get("reconstructed_text", orig)),
                    "removedChars": 0,
                    "reconstructionStatus": f"Uploaded PDF ({active['filename']})",
                }
        return None

    if not SECTIONS_JSON_PATH.exists():
        return None

    raw_sections = json.loads(SECTIONS_JSON_PATH.read_text(encoding="utf-8"))
    reg = json.loads(REGISTRY_JSON_PATH.read_text(encoding="utf-8")) if REGISTRY_JSON_PATH.exists() else []
    amap = json.loads(ALIAS_MAP_JSON_PATH.read_text(encoding="utf-8")) if ALIAS_MAP_JSON_PATH.exists() else {}
    id_to_alias = {v: k for k, v in amap.get("alias_to_id", {}).items()}

    recon_by_id: dict[str, dict[str, Any]] = {}
    if SECTIONS_RECONSTRUCTED_V4_PATH.exists():
        for r in json.loads(SECTIONS_RECONSTRUCTED_V4_PATH.read_text(encoding="utf-8")):
            recon_by_id[r["section_id"]] = r

    reg_by_idx = {r.get("index", i): r for i, r in enumerate(reg)}
    for idx, s in enumerate(raw_sections):
        reg_hit = reg_by_idx.get(idx, {})
        sid = reg_hit.get("section_id") or s.get("section_id")
        if sid == section_id:
            rec = recon_by_id.get(sid, {})
            orig_text = s.get("text", "")
            return {
                "sectionId": sid,
                "title": s.get("title", ""),
                "alias": id_to_alias.get(sid),
                "chapterTitle": reg_hit.get("chapter_title") or s.get("parent_title") or s.get("title", ""),
                "hierarchyPath": reg_hit.get("hierarchy_path", [s.get("title", "")]),
                "page": int(s.get("page", 1)),
                "endPage": int(s.get("end_page", s.get("page", 1))),
                "originalText": orig_text,
                "reconstructedText": rec.get("reconstructed_text"),
                "normalizedText": rec.get("normalized_text"),
                "originalCharCount": len(orig_text),
                "reconstructedCharCount": rec.get("reconstructed_char_count"),
                "removedChars": rec.get("removed_chars"),
                "reconstructionStatus": rec.get("reconstruction_status", "Original Extraction Only"),
            }
    return None


def load_evaluation_with_rag_benchmark() -> dict[str, Any]:
    payload = json.loads(json.dumps(MOCK_EVALUATION))
    if STAIR_VS_RAG_EVAL_PATH.exists():
        raw = json.loads(STAIR_VS_RAG_EVAL_PATH.read_text(encoding="utf-8"))
        flat = raw.get("flat_rag", {})
        hybrid = raw.get("stair_hybrid", {})
        payload["stairVsRagEval"] = {
            "totalQuestions": int(raw.get("total_questions", 738)),
            "embeddingBackend": str(raw.get("embedding_backend", "transformers:sentence-transformers/all-MiniLM-L6-v2")),
            "vectorIndexBackend": str(raw.get("vector_index_backend", "numpy-cosine")),
            "flatRag": {
                "totalChunks": int(flat.get("total_chunks", 1039)),
                "pageHitAt1Pct": float(flat.get("page_hit_at_1_pct", 20.46)),
                "pageHitAt5Pct": float(flat.get("page_hit_at_5_pct", 42.01)),
                "meanFaithfulnessProxy": float(flat.get("mean_faithfulness_proxy", 1.0)),
                "meanLatencyMs": float(flat.get("mean_latency_ms", 4.87)),
            },
            "stairHybrid": {
                "sectionTop1Pct": float(hybrid.get("section_top1_pct", 69.11)),
                "sectionTop5Pct": float(hybrid.get("section_top5_pct", 89.43)),
                "sectionTop20Pct": float(hybrid.get("section_top20_pct", 97.7)),
                "pageHitAt1Pct": float(hybrid.get("page_hit_at_1_pct", 70.87)),
                "meanFaithfulnessProxy": float(hybrid.get("mean_faithfulness_proxy", 1.0)),
                "meanLatencyMs": float(hybrid.get("mean_latency_ms", 8.87)),
            },
        }
    return payload


def load_data_quality_with_v4_audit() -> dict[str, Any]:
    payload = json.loads(json.dumps(MOCK_DATA_QUALITY))
    if RECONSTRUCTION_AUDIT_V4_PATH.exists():
        payload["v4Audit"] = json.loads(RECONSTRUCTION_AUDIT_V4_PATH.read_text(encoding="utf-8"))
    else:
        payload["v4Audit"] = None
    return payload


def load_mock_sections() -> dict[str, Any]:
    from app.corpus_manager import get_active_corpus

    active = get_active_corpus()
    if active is not None:
        return active["tocTree"]

    complete = _build_complete_hierarchy_from_project_files()
    if complete is not None:
        return complete

    if SAMPLE_HIERARCHY_PATH.exists():
        data = json.loads(SAMPLE_HIERARCHY_PATH.read_text(encoding="utf-8"))
        data["isDemo"] = True
        data["isSample"] = True
        data["validationStatus"] = "Fallback Sample"
        data["sourceLabel"] = "Backend Sample Fallback (Complete project JSON files unavailable)"
        return data

    return {
        "title": "Dive into Deep Learning",
        "totalBookPages": 1017,
        "totalNodes": 3,
        "leafSections": 2,
        "isSample": True,
        "isDemo": True,
        "validationStatus": "Fallback Sample",
        "sourceLabel": "Backend Minimal Fallback Sample",
        "children": [
            {
                "treeKey": "node_0001",
                "sectionId": None,
                "title": "Introduction",
                "level": 1,
                "page": 35,
                "endPage": 60,
                "parentTitle": None,
                "chapterTitle": "Introduction",
                "isLeaf": False,
                "alias": None,
                "charCount": None,
                "hierarchyPath": ["Introduction"],
                "children": [
                    {
                        "treeKey": "node_0002",
                        "sectionId": "sec_0006_models",
                        "title": "Models",
                        "level": 3,
                        "page": 39,
                        "endPage": 39,
                        "parentTitle": "Key Components",
                        "chapterTitle": "Introduction",
                        "isLeaf": True,
                        "alias": "AG",
                        "charCount": 3621,
                        "hierarchyPath": ["Introduction", "Key Components", "Models"],
                        "children": [],
                    },
                    {
                        "treeKey": "node_0003",
                        "sectionId": "sec_0007_objective_functions",
                        "title": "Objective Functions",
                        "level": 3,
                        "page": 39,
                        "endPage": 39,
                        "parentTitle": "Key Components",
                        "chapterTitle": "Introduction",
                        "isLeaf": True,
                        "alias": "AJ",
                        "charCount": 3621,
                        "hierarchyPath": ["Introduction", "Key Components", "Objective Functions"],
                        "children": [],
                    },
                ],
            }
        ],
    }
