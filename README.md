# STAIR — Structure-Aware Intelligent Retrieval System

> **AI Research & Mini-Project** | Structure-aware textbook retrieval grounded in Table of Contents hierarchy, Qwen2.5 + LoRA, and boundary-aware PDF reconstruction.

STAIR replaces arbitrary flat text chunking with **hierarchical ToC leaf-section retrieval** over *Dive into Deep Learning* (`1,017` PDF pages, `1,037` ToC nodes, `777` alias-indexed leaf sections).

---

## Key Project Contributions & Verified Findings

1. **Structure-Aware Retrieval (STAIR V3):**
   - Base model `Qwen/Qwen2.5-0.5B-Instruct` fine-tuned with **LoRA (`r=16`, `alpha=32`, FP16)** on Google Colab T4 (`50/50` steps).
   - Compact 2-character section alias targeting (`AA`–`ZZ`) lifted structural valid leaf adherence from **`1.8%` (zero-shot)** to **`50.45%` (fine-tuned)**, with **`2.7%` Recall@1 (`3/111` raw)**, **`4.5%` end-to-end (`5/111`)**, `49.55%` fallback rate, and `1.937s` mean latency.
2. **Root-Cause Extraction Investigation (`Data Quality Lab`):**
   - Audited `146` multi-section PDF pages and discovered `101` pages had identical page-level text assigned to all sibling sections—creating **`105` exact duplicate groups** affecting **`230 / 777` leaf sections**.
   - Validated 4 boundary-aware reconstructions against ground-truth PDF spans: *Models* (`99.71%`), *Derivatives and Differentiation* (`99.24%`), *Application* (`99.10%`), and *Objective Functions* (`98.77%`).
3. **STAIR V4 Full-Corpus Reconstruction, Shortlist Training & Results:**
   - Scaled boundary-aware sibling trimming ([reconstructor.py](src/stair/reconstructor.py)) across all `777` sections: trimmed `643` sections, removed `619,237` chars of sibling/intro leakage, and reduced duplicate groups **`105 → 2`**.
   - Generated **`2,261` clean V4 Q&A samples** (`1,518` train / `247` validation / `496` test covering `775` sections) and built a fast **BM25 Top-20 shortlist** (`93.35%` Top-20 recall).
   - **Trained V4 LoRA Results (`results/stair_eval_v4.json`, `496` test questions, Colab T4):**
     - **Recall@1:** **`53.02%` (`263/496`)** — up `19.6×` from V3 (`2.7%`)
     - **Valid Leaf Rate:** **`100.00%` (`496/496`)** — zero hallucinations / fallbacks
     - **Mean Latency:** **`0.537s`** per query (`3.6×` faster than V3's `1.937s`)
     - **BM25 Top-1 Baseline (`496` questions):** `63.10%` (`313/496`) vs. Flat 512-word chunking `11.90%` Page Hit@1 (`results/local_ablation_v4.json`).
4. **Production Dashboard & Colab Integration:**
   - **React + TypeScript + Tailwind + Recharts** research dashboard (`frontend/`)
   - **FastAPI** backend (`backend/`) supporting **DEMO**, **MOCK BACKEND**, and **LIVE COLAB** modes
   - Dedicated read-only Colab inference server (`colab/stair_v3_inference_server.py`, `notebooks/stair_v3_colab_inference.ipynb`) and V4 shortlist training notebook (`notebooks/stair_qwen_lora_colab_v4.ipynb`).

---

## Project Layout

```text
STAIR/
├── frontend/                   # React + TypeScript + Tailwind + Recharts dashboard
├── backend/                    # FastAPI 3-mode backend (DEMO / MOCK / LIVE COLAB)
├── colab/                      # Read-only Colab inference server (GET /health, POST /predict)
├── notebooks/
│   ├── stair_qwen_lora_colab_v3.ipynb     # V3 full-ToC LoRA training notebook
│   ├── stair_v3_colab_inference.ipynb     # Live Colab inference & tunnel server
│   └── stair_qwen_lora_colab_v4.ipynb     # V4 Top-20 shortlist LoRA training notebook
├── src/stair/                  # Core STAIR retrieval, training, shortlist & reconstruction
├── stair/                      # PDF ingestion, ToC parsing, dataset pipeline
├── rag/                        # Flat chunking baseline (TextChunker)
├── scripts/                    # V4 reconstruction, dataset generation & ablation scripts
├── data/                       # ToC, section registry, alias map, V3 & V4 dataset splits
├── results/                    # Reproducible local ablation outputs
└── tests/                      # 192 pytest tests
```

---

## Quick Start (Presentation / Demo)

### 1. Run the Dashboard Frontend (Standalone Demo Mode)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 2. Run the FastAPI Backend (Mock Backend or Live Colab Proxy)
```powershell
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Copy `backend/.env.example` to `backend/.env` and set `STAIR_SERVICE_MODE=live` + `STAIR_COLAB_URL=<tunnel-url>` when connecting Colab.

### 3. Run Tests & Local Ablation
```powershell
.venv\Scripts\python.exe -m pytest tests/ -q
.venv\Scripts\python.exe scripts/benchmark_retrieval_baselines.py
```
