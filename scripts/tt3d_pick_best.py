"""Reference-free pick among fit arms by executed silhouette IoU.

Thin entry point: runs `python -m testtime3d.pick_best` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("testtime3d.pick_best", run_name="__main__", alter_sys=True)
