"""
finetune/train.py
─────────────────
Fine-tuning entry point for STAIR: Structure-Aware Information Retriever.
Delegates to src/stair/train.py for Qwen2.5-0.5B-Instruct LoRA fine-tuning.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.stair.train import STAIRTrainer, STAIRTrainerConfig, main

__all__ = ["STAIRTrainer", "STAIRTrainerConfig", "main"]

if __name__ == "__main__":
    main()
