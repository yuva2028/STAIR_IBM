"""Run STAIR V4 batch boundary-aware section reconstruction without modifying V3 files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stair.reconstructor import reconstruct_sections_corpus  # noqa: E402

if __name__ == "__main__":
    summary = reconstruct_sections_corpus()
    print(json.dumps(summary, indent=2))
