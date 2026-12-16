"""Build the stage-2 RL supplement (R, TikZ, Python plot and 3D rows).

Thin entry point: runs `python -m tricoder.data.stage2_supplement` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.data.stage2_supplement", run_name="__main__", alter_sys=True)
