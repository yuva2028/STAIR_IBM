# STAIR — Structure-Aware Intelligent Retrieval System

> **Structure-Aware Textbook Retrieval & Grounded Question Answering** | Hierarchical Table-of-Contents leaf retrieval, zero-duplicate PDF boundary reconstruction, Hybrid BM25 + Dense RRF, and Qwen2.5 LoRA reranking — deployed live with zero Google Colab runtime dependency.

- **Live Web App (Vercel):** [https://stair-v4-frontend.vercel.app](https://stair-v4-frontend.vercel.app)
- **Live API (Railway):** [https://web-production-9830f03f.up.railway.app/api/health](https://web-production-9830f03f.up.railway.app/api/health)
- **GitHub Repository:** [https://github.com/yuva2028/STAIR-V4-Deployment.](https://github.com/yuva2028/STAIR-V4-Deployment.)

STAIR replaces arbitrary flat fixed-size chunking with **hierarchical ToC leaf-section retrieval** over *Dive into Deep Learning* (`1,017` PDF pages, `1,037` ToC nodes, `777` alias-indexed leaf sections) — and supports uploading any custom PDF textbook or paper directly in the browser.

---

## Key Capabilities & Verified Results

1. **Self-Hosted Live Server Mode (Zero Colab Dependency):**
   - Deployed FastAPI backend runs `LiveHybridServerService` (`STAIR_SERVICE_MODE=server`, default) directly on Railway.
   - Answers any natural language question across all `777` boundary-reconstructed D2L sections (or a custom uploaded PDF) with **Direct Grounded Answers**, explicit chapter/section/page citations, and side-by-side **BM25** and **Flat 512-word Dense RAG** comparisons.
2. **Zero-Duplicate Boundary Reconstruction (`105 → 0` Duplicate Groups):**
   - Audited `146` multi-section PDF pages and eliminated sibling text leakage across all `777` sections (`data/processed/reconstruction_audit_v4.json`).
   - Trimmed **`650 / 777` sections** (`573` leading trims, `169` trailing trims), removing **`628,914` leaked sibling characters** and cutting exact duplicate groups **`105 → 0`** (`230 → 0` duplicated sections).
3. **STAIR V5 Hybrid Retrieval vs. Flat Dense RAG (`results/stair_vs_rag_eval.json`, `738` Held-Out Questions):**
   - **STAIR V5 Hybrid (BM25 + Dense RRF):** **`69.11%`** Section Top-1 · **`89.43%`** Top-5 · **`97.70%`** Top-20 · **`70.87%`** Page Hit@1 (`1.0` faithfulness proxy, `8.87 ms` mean latency).
   - **Flat 512-word Dense RAG (`1,039` chunks):** `20.46%` Page Hit@1 · `42.01%` Page Hit@5 (`3.46×` lower Page Hit@1 than STAIR V5 Hybrid).
4. **Balanced V5 Dataset & Qwen2.5-0.5B LoRA Progression:**
   - **V5 Dataset (`data/datasets/v5/dataset_v5_stats.json`):** **`2,912`** samples (`1,436` train / `738` validation / `738` test across `775` leaf sections), balanced for title-free queries (`67.41%` train vs. `68.29%` test).
   - **V4 LoRA (`results/stair_eval_v4.json`, `496` test questions, Colab T4):** **`53.02%`** Recall@1 (`263/496`, `19.6×` over V3's `2.7%`), **`100.00%`** valid leaf rate, **`0.537s`** mean latency.
5. **Custom PDF Upload & Interactive Research Dashboard (`frontend/`):**
   - Built with **React + TypeScript + Tailwind + Recharts**.
   - Includes Overview quick-ask bar, Retrieval Playground (with Direct Grounded Answer first + BM25/Flat-RAG comparison), Knowledge Explorer (with live PDF upload/reset), Model Evaluation, and Data Quality Lab.

---

## Project Layout

```text
STAIR/
├── frontend/                   # React + TypeScript + Tailwind + Recharts dashboard (Vercel)
├── backend/                    # FastAPI 4-mode backend (server / demo / mock / live Colab) (Railway)
├── stair/
│   ├── retrieval/hybrid.py     # HybridSectionRetriever (BM25Okapi + Dense RRF)
│   ├── generation/answer.py    # GroundedAnswerGenerator with section & page citations
│   ├── pdf/                    # pypdf / optional PyMuPDF ToC & page extraction
│   ├── structure/              # Hierarchical DocumentTree builder & SectionMapper
│   └── dataset/                # Dataset generation & validation pipeline
├── rag/                        # Flat 512w chunking, EmbeddingEngine (MiniLM / hashed projection), FAISS/NumPy index
├── src/stair/                  # TextNormalizer, V4/V5 reconstructor, shortlister & LoRA training
├── colab/ & notebooks/         # Optional Colab T4 LoRA training & inference notebooks (V3–V5)
├── data/                       # ToC, section registry, alias map, reconstructed sections, V4 & V5 splits
├── results/                    # Benchmark outputs (stair_vs_rag_eval.json, stair_eval_v4.json, local_ablation_v4.json)
├── tests/                      # 197 pytest tests
├── railway.json & Procfile     # Railway deployment configuration
```

---

## Quick Start (Local Development)

### 1. Run the FastAPI Backend
```powershell
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Default mode is `server` (self-hosted Hybrid BM25 + Dense RRF with zero Colab dependency). Optionally copy `backend/.env.example` to `backend/.env` to customize settings.

### 2. Run the Dashboard Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Set `VITE_API_BASE_URL` if pointing to a non-default backend URL.

### 3. Run Tests & Benchmarks
```powershell
.venv\Scripts\python.exe -m pytest tests/ -q
.venv\Scripts\python.exe scripts/benchmark_retrieval_baselines.py
```
