"""Reference local executor for the sandbox JSONL protocol.

Thin entry point: runs `python -m tricoder.sandbox.local_executor` with the repository root on sys.path.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
runpy.run_module("tricoder.sandbox.local_executor", run_name="__main__", alter_sys=True)
