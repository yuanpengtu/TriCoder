"""Normalized 3D SFT manifests from the split and row evidence.

Thin entry point: runs `python -m tricoder.data.build_3dcode_manifests` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.data.build_3dcode_manifests", run_name="__main__", alter_sys=True)
