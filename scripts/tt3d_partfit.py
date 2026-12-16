"""Part-level silhouette fit on top of the global fit.

Thin entry point: runs `python -m testtime3d.sim_partfit` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("testtime3d.sim_partfit", run_name="__main__", alter_sys=True)
