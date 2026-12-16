"""Filesystem layout of the test-time 3D pipeline (all configurable).

TRICODER_TT3D_WORKDIR  workspace holding the inputs and outputs below
                       (default: the current directory):
                         dev/       dev split: images/, out/ (model generations), oracle/
                         test/      test split: out/, references/, split.json
                         a2/        program-admission data (simulate_a2)
                         runs/      every simulation / scoring output
TRICODER_3DCB_EVALUATOR  extracted official 3DCodeBench evaluator (core/, metrics/)
                         (default: $WORKDIR/assets/evaluator)
TRICODER_ASSETS        model weights: dinov2-large/, dinov3/, uni3d/ (default: $WORKDIR/assets)
TRICODER_BLENDER       Blender 5.0 executable (default: $WORKDIR/blender/root/blender/blender)
TRICODER_PAPER_DIR     output directory of the LaTeX tables (paper_tables/; default: $WORKDIR/paper_out)
TRICODER_FIG_OUT       output directory of the figures (figures/; default: $WORKDIR/paper_out/figs)
TRICODER_FIG_RENDERS   cache of clay renders for the galleries (default: $WORKDIR/runs/fig_renders)
"""

from __future__ import annotations

import os
from pathlib import Path

WORK = Path(os.environ.get("TRICODER_TT3D_WORKDIR", os.getcwd())).resolve()
EVALUATOR = Path(os.environ.get("TRICODER_3DCB_EVALUATOR", WORK / "assets/evaluator")).resolve()
ASSETS = Path(os.environ.get("TRICODER_ASSETS", WORK / "assets")).resolve()
BLENDER = Path(os.environ.get("TRICODER_BLENDER", WORK / "blender/root/blender/blender"))
PAPER = Path(os.environ.get("TRICODER_PAPER_DIR", WORK / "paper_out")).resolve()
FIG_OUT = Path(os.environ.get("TRICODER_FIG_OUT", PAPER / "figs")).resolve()
FIG_RENDERS = Path(os.environ.get("TRICODER_FIG_RENDERS", WORK / "runs/fig_renders")).resolve()
