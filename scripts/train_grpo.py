"""Gate and launch multi-task GRPO (EasyR1); previews unless --execute.

Thin entry point: runs `python -m tricoder.training.grpo` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.training.grpo", run_name="__main__", alter_sys=True)
