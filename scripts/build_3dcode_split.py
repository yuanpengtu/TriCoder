"""Lineage-grouped train/validation/test split of 3DCodeData.

Thin entry point: runs `python -m tricoder.data.build_3dcode_split` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.data.build_3dcode_split", run_name="__main__", alter_sys=True)
