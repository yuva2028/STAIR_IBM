# STAIR: Structure-Aware Intelligent Retrieval System
## Comprehensive Technical & Project Report

**Repository:** https://github.com/yuva2028/STAIR_IBM  
**Live Deployed Application:** https://stair-v4-frontend.vercel.app  
**Live Backend API:** https://web-production-9830f03f.up.railway.app/api/health  

---

## 1. Abstract

Traditional Retrieval-Augmented Generation (RAG) pipelines split documents into fixed-size token or word windows (e.g., 512 words with 64-word overlap). In structured technical textbooks such as *Dive into Deep Learning* (`1,017` pages), fixed-size chunking breaks logical section boundaries, collapses multiple short subsections that share a single page, and strips hierarchical Table-of-Contents (ToC) context—yielding only **`20.46%` Page Hit@1** under dense retrieval (`all-MiniLM-L6-v2`).

**STAIR (Structure-Aware Intelligent Retrieval System)** replaces flat chunking with **hierarchical ToC leaf-section retrieval** across `1,037` outline nodes and `777` alias-indexed leaf sections (`AA`–`ZZ`). Through a three-stage progression (V3 → V4 → V5), we:
1. Diagnosed and eliminated multi-section PDF page leakage via boundary-aware sibling trimming, reducing exact duplicate section groups from **`105 → 0`** (`650 / 777` sections trimmed, `628,914` leaked characters removed).
2. Improved fine-tuned `Qwen2.5-0.5B-Instruct` LoRA retrieval from **`2.7%` Recall@1 (`50.45%` valid leaf rate, V3)** to **`53.02%` Recall@1 (`100.00%` valid leaf rate, V4)** at `0.537s` mean latency.
3. Built a self-hosted **Hybrid BM25 + Dense Reciprocal Rank Fusion (RRF)** engine in **STAIR V5**, achieving **`69.11%` Section Top-1**, **`97.70%` Top-20 shortlist recall**, and **`70.87%` Page Hit@1** across `738` held-out questions—a **`3.46×` improvement** over Flat 512-word Dense RAG (`20.46%`).
4. Deployed a full-stack **React + FastAPI** web application on **Vercel + Railway** that serves live, page-cited grounded answers and supports custom PDF uploads directly on the server with **zero Google Colab runtime dependency**.

---

## 2. Problem Statement & Motivation

Standard textbook and technical-manual RAG systems suffer from three structural failure modes:

1. **Boundary Destruction:** Fixed-width 512-word chunks routinely cut across theorem proofs, equations, and code blocks, separating explanations from their section titles and chapter context.
2. **Multi-Section Page Collisions:** In *Dive into Deep Learning*, `146` pages contain multiple subsections. Naive page-range extraction copies the full page text into every sibling subsection on that page, causing **`101` pages** to produce **`105` exact duplicate groups** affecting **`230 / 777` leaf sections**.
3. **Unverifiable Flat Citations:** Returning raw chunks without section IDs or hierarchical paths weakens source attribution and makes it difficult for learners to locate exact concepts in a book.

STAIR addresses all three issues by anchoring retrieval, ranking, and answer synthesis directly to verified **ToC leaf sections**.

---

## 3. System Architecture

STAIR is organized as an 8-stage modular pipeline spanning PDF ingestion, boundary cleanup, dataset generation, hybrid/neural retrieval, grounded synthesis, and cloud deployment:

```text
┌──────────────────────┐     ┌──────────────────────────┐     ┌─────────────────────────────┐
│  1. PDF & ToC Parser │ ──▶ │ 2. Hierarchy & Mapper    │ ──▶ │ 3. Boundary Reconstruction  │
│  (pypdf / PyMuPDF)   │     │ (1,037 nodes / 777 leaves)│     │ (105 → 0 duplicate groups)  │
└──────────────────────┘     └──────────────────────────┘     └─────────────────────────────┘
                                                                             │
┌──────────────────────┐     ┌──────────────────────────┐     ┌──────────────▼──────────────┐
│ 6. Grounded Answer & │ ◀── │ 5. Hybrid RRF / Optional │ ◀── │ 4. Alias Registry & V4/V5   │
│    Page Citation     │     │    Qwen2.5 LoRA Reranker │     │    Balanced Q&A Datasets    │
└──────────────────────┘     └──────────────────────────┘     └─────────────────────────────┘
         │
         ▼
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│  7–8. Self-Hosted Deployment: FastAPI (Railway · LiveHybridServerService) + React (Vercel)│
│  Supports 777 D2L Sections + Live Custom PDF Upload (/api/upload-pdf) · Zero Colab Needed │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Core Modules
- **PDF Ingestion & Structure Extraction (`stair/pdf/extractor.py`, `stair/structure/builder.py`):** Extracts per-page text and embedded PDF outline bookmarks (with heuristic heading and page-span fallbacks for unbookmarked PDFs), producing a nested `DocumentTree` (`1,037` nodes, `24` chapters, `777` leaf sections).
- **Boundary-Aware Reconstructor & Text Normalizer (`src/stair/reconstructor.py`, `src/stair/text_normalizer.py`):** Strips preceding and trailing sibling section text from shared pages using heading boundary matching, while preserving raw text separately from normalized text (fixing XeTeX word-concatenation and hyphenation artifacts).
- **Hybrid BM25 + Dense RRF Retriever (`stair/retrieval/hybrid.py`):** Combines lexical `BM25Okapi` (weighted toward section titles, hierarchy paths, and reconstructed body text) with dense cosine similarity (`EmbeddingEngine` using `sentence-transformers/all-MiniLM-L6-v2` when available, or deterministic 384-dimensional hashed subword projection in lightweight CPU environments) via Reciprocal Rank Fusion (`rrf_k = 60`).
- **Grounded Answer Synthesizer (`stair/generation/answer.py`):** Extracts clean, ordered prose sentences strictly from the retrieved section text, filters code/equation fragments, computes a lexical `faithfulness_proxy` score (`1.0` for verbatim grounding), and attaches chapter, section title, 2-char alias, and exact PDF page span citations.
- **Full-Stack Web Application (`backend/`, `frontend/`):**
  - **Backend (`backend/app/services/stair_service.py`):** FastAPI service defaulting to `LiveHybridServerService` (`mode="server"`), warming up the hybrid and flat-RAG comparison indices in a background thread at startup (`backend/app/main.py`) and supporting custom PDF ingestion (`backend/app/corpus_manager.py`).
  - **Frontend (`frontend/src/`):** React 18 + TypeScript + Vite + Tailwind CSS + Recharts dashboard with **Overview** (KPIs + quick-ask bar), **Retrieval Playground** (direct grounded answer card, section metadata, and side-by-side BM25 & Flat Dense RAG comparisons), **Knowledge Explorer** (1,037-node ToC tree + custom PDF upload), **Model Evaluation**, **Data Quality Lab**, and **Settings**.

---

## 4. Data Quality Investigation & Reconstruction (V4)

Auditing the initial V3 extraction revealed severe multi-section contamination. Boundary-aware sibling trimming was executed across all `777` leaf sections (`data/processed/reconstruction_audit_v4.json`):

| Metric | Before Reconstruction (V3) | After Reconstruction (V4) | Impact |
|---|---:|---:|---|
| Total Leaf Sections | 777 | 777 | Full corpus preserved |
| Sections Trimmed | 0 | **650** | 573 leading · 169 trailing trims |
| Exact Duplicate Groups | 105 | **0** | **100% duplicate elimination** |
| Sections in Duplicate Groups | 230 | **0** | Zero sibling collisions |
| Total Corpus Characters | 1,968,580 | **1,339,666** | **628,914 leaked chars removed** |

Four landmark sections were also manually validated against ground-truth PDF spans in the Data Quality Lab:
- *Models* (`AG`): `99.71%` similarity
- *Derivatives and Differentiation* (`AX`): `99.24%` similarity
- *Application* (`CI`): `99.10%` similarity
- *Objective Functions* (`AJ`): `98.77%` similarity

---

## 5. Dataset Engineering (V4 & V5)

To evaluate both lexical and semantic generalization without train/test leakage:
- **STAIR V4 Dataset (`data/datasets/v4/`):** `2,261` samples (`1,518` train / `247` validation / `496` test) across `775` leaf sections.
- **STAIR V5 Balanced Dataset (`data/datasets/v5/dataset_v5_stats.json`):** **`2,912` samples** (`1,436` train / `738` validation / `738` test across `775` leaf sections), balancing query styles (`661` reasoning, `580` factual, `738` semantic clue, `775` conceptual, `158` definition) and enforcing matched **title-free query proportions** (`67.41%` train vs. `68.29%` test, `504` title-free test questions) to prevent shortcut memorization of section headings.

---

## 6. Experimental Evaluation & Benchmarks

### 6.1 V3 vs. V4 Fine-Tuned Qwen2.5-0.5B LoRA (`results/stair_eval_v4.json`)

| Model / Version | Test Samples | Recall@1 | Valid Leaf Rate | Mean Latency |
|---|---:|---:|---:|---:|
| Zero-Shot (`Qwen2.5-0.5B-Instruct`) | 111 | — | 1.80% | — |
| STAIR V3 (Full-ToC LoRA Baseline) | 111 | 2.70% (3/111) | 50.45% | 1.937s |
| **STAIR V4 (BM25 Top-20 + LoRA `r=16, α=32`)** | **496** | **53.02% (263/496)** | **100.00% (496/496)** | **0.537s** |

- **19.6× Recall@1 jump** from V3 (`2.70%`) to V4 (`53.02%`) and **3.6× latency reduction** (`1.937s → 0.537s` on Colab T4).

### 6.2 V4 Local Retrieval Ablation (`results/local_ablation_v4.json`, 496 Test Questions)

| Retrieval Method | Top-1 | Top-5 | Top-20 |
|---|---:|---:|---:|
| Flat 512-Word Chunks (BM25, `1,039` chunks) | 11.90% (Page Hit@1) | 32.66% | 55.65% |
| Uncleaned V3 Sections (BM25) | 34.88% | 64.11% | 80.65% |
| **V4 Reconstructed Shortlist (BM25)** | **63.10% (313/496)** | **84.27%** | **93.35% (463/496)** |

### 6.3 V5 Hybrid RRF vs. Flat Dense RAG (`results/stair_vs_rag_eval.json`, 738 Test Questions)

Evaluated with `transformers:sentence-transformers/all-MiniLM-L6-v2` and `numpy-cosine` indexing:

| System | Section Top-1 | Section Top-5 | Section Top-20 | Page Hit@1 | Page Hit@5 | Faithfulness Proxy | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat 512w Dense RAG (`1,039` chunks) | — | — | — | 20.46% | 42.01% | 1.00 | 4.87 ms |
| **STAIR V5 Hybrid (BM25 + MiniLM RRF)** | **69.11%** | **89.43%** | **97.70%** | **70.87%** | — | **1.00** | **8.87 ms** |

- **Key Finding:** Anchoring retrieval to boundary-cleaned ToC leaf sections and combining lexical BM25 with dense semantic similarity via RRF improves **Page Hit@1 by +50.41 percentage points** (`70.87%` vs. `20.46%`) while achieving **`97.70%` Top-20 shortlist recall**.

---

## 7. Production Deployment & Verification

To eliminate runtime dependency on temporary Google Colab tunnels, the production stack is deployed across two cloud services:
- **Frontend (Vercel):** React/Vite SPA hosted at https://stair-v4-frontend.vercel.app (`VITE_API_BASE_URL` configured for the Railway API, `50s` cold-start tolerant request timeout).
- **Backend (Railway):** FastAPI service hosted at https://web-production-9830f03f.up.railway.app (`railway.json`, `Procfile`), running `LiveHybridServerService` over the `777` reconstructed sections with startup index warmup (`<50 ms` warm query latency, `0` Colab dependencies).
- **Automated Verification:** All `197` pytest unit and integration tests (`tests/`) pass locally, and live end-to-end browser verification confirmed direct grounded answers, page citations, and side-by-side BM25 / Flat Dense RAG comparisons on the production URL.

---

## 8. Limitations & Future Work

1. **V5 Rank-Aware LoRA GPU Training:** The balanced `2,912`-sample V5 training bundle and notebook (`notebooks/stair_qwen_lora_colab_v5.ipynb`) are prepared and validated; executing GPU fine-tuning (e.g., scaling from `Qwen2.5-0.5B` to `1.5B`) is the next step for neural reranking to surpass the `69.11%` Hybrid RRF Top-1 baseline.
2. **NLI / LLM-as-Judge Faithfulness Evaluation:** Current faithfulness scoring uses a deterministic lexical grounding proxy (`1.0` verbatim overlap); integrating an NLI model (e.g., DeBERTa NLI / RAGAS) would measure semantic entailment beyond lexical overlap.
3. **Persistent Custom PDF Vector Caching:** Uploaded PDF corpora are currently indexed in memory and `data/uploads/active_corpus.json`; persisting dense vectors across worker restarts would speed up repeated queries on large user-uploaded textbooks.
