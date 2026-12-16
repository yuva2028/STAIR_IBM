# STAIR V5 FastAPI Backend

Production API service for **STAIR — Structure-Aware Intelligent Retrieval System**, running self-hosted Hybrid BM25 + Dense RRF retrieval and grounded answer synthesis directly on the server (`server` mode by default, zero Google Colab dependency).

## Operating Modes

| Mode | Description |
|---|---|
| `server` *(default)* | Self-hosted `LiveHybridServerService`: Hybrid BM25 + Dense RRF retrieval + grounded page-cited answers over 777 reconstructed D2L sections or an uploaded PDF. |
| `demo` | Browser-side demonstration mode (handled in frontend). |
| `mock` | Isolated FastAPI mock presets (automatically switches to local Hybrid RRF when a custom PDF is uploaded). |
| `live` | Optional proxy forwarding `/api/retrieve` to an external Google Colab tunnel (`STAIR_COLAB_URL`). |

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Root service health summary and docs links |
| `GET` | `/api/health` | Service status, active mode (`server`/`demo`/`mock`/`live`), and engine status |
| `GET` | `/api/project/stats` | Overview KPIs, LoRA config, dataset splits, milestones, and 8-stage pipeline |
| `POST` | `/api/retrieve` | Question retrieval + grounded answer synthesis with section/page citation |
| `POST` | `/api/compare` | Side-by-side STAIR Hybrid vs. BM25 & Flat 512-word Dense RAG comparison |
| `GET` | `/api/sections` | Active textbook ToC hierarchy (D2L 1,037 nodes or uploaded PDF) |
| `GET` | `/api/sections/{section_id}` | Raw, reconstructed, and normalized text for a section |
| `POST` | `/api/upload-pdf` | Upload a custom PDF textbook/paper to extract ToC and index live |
| `POST` | `/api/reset-corpus` | Restore the canonical *Dive into Deep Learning* 1,037-node corpus |
| `GET` | `/api/evaluation` | V3, V4 LoRA, and V5 Hybrid vs. Flat Dense RAG benchmark metrics |
| `GET` | `/api/data-quality` | Multi-section page audit (`105 → 0` duplicates) and reconstructions |

## Environment Variables (`backend/.env`)

Copy `backend/.env.example` to `backend/.env` if overriding defaults:

```env
STAIR_SERVICE_MODE=server
STAIR_COLAB_URL=
STAIR_COLAB_API_KEY=
STAIR_COLAB_TIMEOUT_SECONDS=45
```

Never commit real secrets or tunnel tokens in `.env` or frontend files.

## Running Locally

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Deployment (Railway)

Configured via root `railway.json` and `Procfile`:
- **Build:** `pip install -r backend/requirements.txt`
- **Start:** `sh -c 'cd backend && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1'`
- **Healthcheck:** `/api/health`
