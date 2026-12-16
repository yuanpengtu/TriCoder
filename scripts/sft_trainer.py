"""Plan-only or gated execution of the SFT trainer on a resolved runtime config.

Thin entry point: runs `python -m tricoder.training.sft.cli` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.training.sft.cli", run_name="__main__", alter_sys=True)
