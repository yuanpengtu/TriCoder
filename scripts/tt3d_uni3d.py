"""Official Uni3D 3D-3D similarity for GLB pairs.

Thin entry point: runs `python -m testtime3d.uni3d_score` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("testtime3d.uni3d_score", run_name="__main__", alter_sys=True)
