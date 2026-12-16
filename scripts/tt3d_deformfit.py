"""DeformFit ablation (dropped by Rule L).

Thin entry point: runs `python -m testtime3d.sim_deform` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("testtime3d.sim_deform", run_name="__main__", alter_sys=True)
