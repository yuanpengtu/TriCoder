"""Build the 2D/3D/plot = 50/30/20 RL task mix (237 steps x 256 prompts).

Thin entry point: runs `python -m tricoder.data.rl_mix` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.data.rl_mix", run_name="__main__", alter_sys=True)
