"""Build the read-only Blender 5.0.1 squashfs runtime for the sandbox.

Thin entry point: runs `python -m tricoder.sandbox.blender_runtime` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.sandbox.blender_runtime", run_name="__main__", alter_sys=True)
