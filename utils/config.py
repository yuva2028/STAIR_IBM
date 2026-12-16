"""
utils/config.py
───────────────
Centralised configuration loader.

Loads config/config.yaml relative to the project root and exposes it as
a typed dot-access object so other modules can do:

    from utils.config import CFG
    model_name = CFG.stair.retriever_model_name

No global singletons — `load_config()` reads the file fresh on first call
and caches the result.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


# ---------------------------------------------------------------------------
# DotDict — simple dot-access wrapper over a plain dict
# ---------------------------------------------------------------------------


class DotDict:
    """Recursively wraps a dict for attribute-style access."""

    def __init__(self, data: dict) -> None:
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, DotDict(value))
            elif isinstance(value, list):
                setattr(self, key, [DotDict(v) if isinstance(v, dict) else v for v in value])
            else:
                setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __repr__(self) -> str:
        return f"DotDict({self.__dict__})"


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def _find_project_root() -> Path:
    """Walk up from this file until we find config/config.yaml."""
    candidate = Path(__file__).resolve().parent
    for _ in range(6):  # max 6 levels up
        if (candidate / "config" / "config.yaml").exists():
            return candidate
        candidate = candidate.parent
    raise FileNotFoundError(
        "Could not locate config/config.yaml. "
        "Make sure you are running from inside the STAIR project."
    )


@lru_cache(maxsize=1)
def load_config() -> DotDict:
    """
    Load and return the project configuration as a DotDict.

    The result is cached after the first call.

    Returns
    -------
    DotDict
        Root configuration object.
    """
    # Allow overriding the config path via environment variable
    config_path_env = os.environ.get("STAIR_CONFIG_PATH")
    if config_path_env:
        config_path = Path(config_path_env)
    else:
        root = _find_project_root()
        config_path = root / "config" / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found at: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    logger.debug(f"Loaded configuration from: {config_path}")
    return DotDict(raw)


# Public singleton
CFG: DotDict = load_config()
