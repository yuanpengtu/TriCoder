"""Apply the decontamination drop list and replay repairs to SFT manifests.

Thin entry point: runs `python -m tricoder.data.sft_decontam_manifest` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.data.sft_decontam_manifest", run_name="__main__", alter_sys=True)
