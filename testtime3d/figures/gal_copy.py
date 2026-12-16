"""Appendix gallery: TriCoder seed 1 programs as generated (no fit) for 24 random dev problems (seed 3; generators
absent from training), input view next to the program's render at the same azimuth."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import random
import matplotlib.pyplot as plt
from testtime3d.figures.gal_common import *
from testtime3d.figures.render_batch import run
from testtime3d.figures.style import *

RUN = next(r for r in SIM.iterdir() if "tricoder_seed1" in r.name)
U = uni3d(["runs/sim_dev/uni3d_*.jsonl"])
cases = [c for c in sorted(x for x in RUN.iterdir() if x.is_dir())]
random.Random(3).shuffle(cases)
pick = cases[:24]
jobs = [job(c / "base/glb/program.glb", f"fit_{c.name}_base", "prog") for c in pick if (c / "base/glb/program.glb").is_file()]
run(jobs)
setup(6.4)
fig = plt.figure(figsize=(7.0, 6.2))
tw = 0.118; th = tw * 7.0 / 6.2
for i, c in enumerate(pick):
    col, row = i % 4, i // 4
    x0 = 0.005 + col * 0.25
    y0 = 0.96 - (row + 1) * th - row * 0.035
    ax = fig.add_axes([x0, y0, tw - 0.004, th]); tile(ax, input_view(c.name), c.name.rsplit("_", 1)[0][:18], fs=5.2)
    ax = fig.add_axes([x0 + tw, y0, tw - 0.004, th])
    p = RND / f"fit_{c.name}_base.png"
    d = cd(c, "base")
    if d is None or not p.exists():
        tile(ax, Image.new("RGB", (256, 256), BG), "does not run", fs=5.2, ink=RED)
    else:
        u = U.get(f"{RUN.name}/{c.name}/base")
        tile(ax, crop(Image.open(p)), f"CD {d:.3f} | U {u:.2f}" if u is not None else f"CD {d:.3f}", fs=5.2)
    if row == 0:
        fig.text(x0 + tw / 2, 0.985, "input", ha="center", fontsize=6.4, fontweight="bold")
        fig.text(x0 + 1.5 * tw, 0.985, "program", ha="center", fontsize=6.4, fontweight="bold")
save(fig, "supp_gal_copy")
print([c.name for c in pick])
