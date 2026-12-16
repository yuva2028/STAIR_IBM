"""Environment configuration loader for STAIR V3 FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = BACKEND_DIR / ".env"


def _load_dotenv_if_present() -> None:
    """Minimal zero-dependency .env parser that never overrides existing env vars."""
    if not ENV_FILE.exists():
        return
    for raw_line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_if_present()


@dataclass(frozen=True)
class BackendSettings:
    service_mode: str
    colab_url: str
    colab_api_key: str
    colab_timeout_seconds: float


def get_backend_settings() -> BackendSettings:
    mode = os.getenv("STAIR_SERVICE_MODE", "server").strip().lower()
    if mode not in {"server", "demo", "mock", "live"}:
        mode = "server"

    raw_timeout = os.getenv("STAIR_COLAB_TIMEOUT_SECONDS", "45").strip()
    try:
        timeout = max(5.0, float(raw_timeout))
    except ValueError:
        timeout = 45.0

    return BackendSettings(
        service_mode=mode,
        colab_url=os.getenv("STAIR_COLAB_URL", "").strip().rstrip("/"),
        colab_api_key=os.getenv("STAIR_COLAB_API_KEY", "").strip(),
        colab_timeout_seconds=timeout,
    )
