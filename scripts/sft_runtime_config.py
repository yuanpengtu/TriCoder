"""Write the strict SFT runtime config for one run of configs/experiments.json.

Thin entry point: runs `python -m tricoder.training.sft.runtime_config_builder` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.training.sft.runtime_config_builder", run_name="__main__", alter_sys=True)
