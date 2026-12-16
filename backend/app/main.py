"""FastAPI application entry point for STAIR."""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import corpus_manager
from app.routers.api import router as api_router

_DEFAULT_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "https://stair-v4-frontend.vercel.app",
    "https://frontend-six-gamma-6m2v9ikhn9.vercel.app",
]


def _get_allowed_origins() -> list[str]:
    extra = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    return list(dict.fromkeys([*_DEFAULT_ORIGINS, *extra]))


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    def _warmup() -> None:
        try:
            corpus_manager.get_active_hybrid_and_flat_indices()
        except Exception:
            pass

    threading.Thread(target=_warmup, daemon=True).start()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="STAIR API",
        description="Structure-Aware Intelligent Retrieval System backend service",
        version="5.0.0",
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_get_allowed_origins(),
        allow_origin_regex=r"https://.*\.vercel\.app",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    @app.get("/")
    def root_status() -> dict[str, str]:
        return {
            "service": "STAIR Live API",
            "status": "ok",
            "health": "/api/health",
            "docs": "/docs",
        }

    return app


app = create_app()
