"""ChartMimic / Design2Code / Image2Struct / ChemDraw / UniSVG / FigCodeBench evaluation.

Thin entry point: runs `python -m tricoder.eval.run_eval` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.eval.run_eval", run_name="__main__", alter_sys=True)
