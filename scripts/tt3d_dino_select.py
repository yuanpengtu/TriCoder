"""DINO render-similarity selection among K samples.

Thin entry point: runs `python -m testtime3d.dino_select` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("testtime3d.dino_select", run_name="__main__", alter_sys=True)
