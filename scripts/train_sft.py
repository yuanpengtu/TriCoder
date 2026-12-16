"""One LoRA/Full-FT SFT job (writes the runtime config, runs the trainer under torchrun).

Thin entry point: runs `python -m tricoder.training.sft.run_job` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.training.sft.run_job", run_name="__main__", alter_sys=True)
