"""Frozen VLM judge for ChartMimic high-level and FigCodeBench MMOS.

Thin entry point: runs `python -m tricoder.eval.judge` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.eval.judge", run_name="__main__", alter_sys=True)
