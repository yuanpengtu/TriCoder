"""Case-paired bootstrap / McNemar tables for 3DCodeBench.

Thin entry point: runs `python -m tricoder.eval.tables_3dcb` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.eval.tables_3dcb", run_name="__main__", alter_sys=True)
