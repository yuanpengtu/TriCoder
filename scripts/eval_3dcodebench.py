"""3DCodeBench text-to-3D / image-to-3D evaluation with the official evaluator.

Thin entry point: runs `python -m tricoder.eval.threedcb` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.eval.threedcb", run_name="__main__", alter_sys=True)
