# STAIR V3 FastAPI Backend

Clean API integration layer for the **STAIR V3 — Structure-Aware Intelligent Retrieval System** dashboard, supporting **DEMO**, **MOCK BACKEND**, and **LIVE COLAB** modes.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, active mode (`demo`/`mock`/`live`), and Colab model connection state |
| `GET` | `/api/project/stats` | Overview KPIs, LoRA config, dataset splits, milestones, and 8-stage pipeline |
| `POST` | `/api/retrieve` | Textbook question retrieval (`mode`: `demo`, `mock`, or `live` forwarding to Colab `/predict`) |
| `GET` | `/api/sections` | Dive into Deep Learning complete 1,037-node ToC hierarchy (with fallback sample) |
| `GET` | `/api/evaluation` | Reported V3 fine-tuned vs zero-shot evaluation metrics (111 samples) |
| `GET` | `/api/data-quality` | Multi-section page extraction audit and validated reconstructions |

## Environment Variables (`backend/.env`)

Copy `backend/.env.example` to `backend/.env`:

```env
STAIR_SERVICE_MODE=live
STAIR_COLAB_URL=https://your-colab-tunnel-url
STAIR_COLAB_API_KEY=optional-shared-secret
STAIR_COLAB_TIMEOUT_SECONDS=45
```

Never place tunnel tokens or Colab API keys in frontend files.

## Running Locally

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
