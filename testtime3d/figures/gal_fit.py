"""Appendix gallery: the frozen fit on dev (TriCoder seed 1). Problems are drawn at random (seed 0), at most one per
generator, among executable programs with at least one accepted fit level: 6 with Uni3D >= 0.33 after fitting and 6
with Uni3D < 0.33.  Columns: input view, program, + global, + parts, reference (all at the input's azimuth)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import random
import matplotlib.pyplot as plt
from testtime3d.figures.gal_common import *
from testtime3d.figures.render_batch import run
from testtime3d.figures.style import *

RUN = next(r for r in SIM.iterdir() if "tricoder_seed1" in r.name)
U = uni3d(["runs/sim_dev/uni3d_*.jsonl", "runs/u3/*.jsonl"])
u = lambda c, a: U.get(f"{c.parent.name}/{c.name}/{a}")
rows = []
for c in sorted(x for x in RUN.iterdir() if x.is_dir()):
    b = cd(c, "base")
    if b is None or not (c / "base/glb/program.glb").is_file():
        continue
    g = "v2yaw" if cd(c, "v2yaw") is not None else "base"
    f = best_arm(c)
    if f == "base":
        continue
    rows.append(dict(c=c, arms=["base", g, f], cds=[b, cd(c, g), cd(c, f)], us=[u(c, "base"), u(c, g), u(c, f) or u(c, "v2best")]))
rng = random.Random(0)
rng.shuffle(rows)
seen, good, bad = set(), [], []
for r in rows:
    fac = r["c"].name.rsplit("_", 1)[0]
    if fac in seen or r["us"][2] is None:
        continue
    if r["us"][2] < 0.33 and len(bad) < 6:
        bad.append(r); seen.add(fac)
    elif r["us"][2] >= 0.33 and len(good) < 6:
        good.append(r); seen.add(fac)
pick = good + bad
jobs = []
for r in pick:
    c = r["c"]
    for a in r["arms"]:
        jobs.append(job(c / a / "glb/program.glb", f"fit_{c.name}_{a}", "prog" if a == "base" else "fit"))
    jobs.append(job(REF / c.name / "glb" / f"{c.name}.glb", f"ref_{c.name}", "ref"))
run(jobs)

setup(6.4)
nrow, tw, th = 6, 0.094, 0.094 * 7.0 / 7.3
fig = plt.figure(figsize=(7.0, 7.3))
heads = ["input", "program", "+ global", "+ parts", "reference"]
for i, r in enumerate(pick):
    c = r["c"]
    col, row = i // nrow, i % nrow
    x0 = 0.005 + col * 0.505
    y0 = 0.945 - (row + 1) * th - row * 0.036
    ims = [input_view(c.name)] + [crop(Image.open(RND / f"fit_{c.name}_{a}.png")) for a in r["arms"]] + [crop(Image.open(RND / f"ref_{c.name}.png"))]
    labs = [c.name.rsplit("_", 1)[0][:18]] + [f"CD {d:.3f} | U {x:.2f}" if x is not None else f"CD {d:.3f}" for d, x in zip(r["cds"], r["us"])] + [""]
    for j, (im, lab) in enumerate(zip(ims, labs)):
        ax = fig.add_axes([x0 + j * tw, y0, tw - 0.005, th])
        tile(ax, im, lab, fs=5.2)
        if row == 0:
            ax.set_title(heads[j], fontsize=6.4, loc="center", fontweight="bold", pad=2)
fig.text(0.005, 0.995, "(a) Uni3D $\\geq$ 0.33 after the fit", fontweight="bold", fontsize=7.2, va="top")
fig.text(0.51, 0.995, "(b) Uni3D < 0.33 after the fit", fontweight="bold", fontsize=7.2, va="top")
save(fig, "supp_gal_fit")
print([r["c"].name for r in pick])
