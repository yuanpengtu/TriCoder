"""Case-paired bootstrap tables for the 2D suite and FigCodeBench.

Thin entry point: runs `python -m tricoder.eval.tables_2d_fcb` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.eval.tables_2d_fcb", run_name="__main__", alter_sys=True)
