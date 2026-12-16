"""Appendix gallery: visual hull vs. TriCoder seed 1 (program + frozen fit) on dev. Random problems (seed 2), one per
generator, where TriCoder's program executes."""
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
VHC = {json.loads(l)["case"]: json.loads(l)["cd"] for l in (ROOT / "runs/visual_hull_dev.jsonl").read_text().splitlines()}
cases = [c for c in sorted(x for x in RUN.iterdir() if x.is_dir()) if cd(c, "base") is not None and c.name in VHC]
random.Random(2).shuffle(cases)
seen, pick = set(), []
for c in cases:
    fac = c.name.rsplit("_", 1)[0]
    if fac in seen:
        continue
    seen.add(fac); pick.append(c)
    if len(pick) == 10:
        break
jobs = []
for c in pick:
    a = best_arm(c)
    vh = next((ROOT / "runs/visual_hull_dev" / c.name / "glb").glob("*.glb"))
    jobs += [job(vh, f"vh_{c.name}", "vh"), job(c / a / "glb/program.glb", f"fit_{c.name}_{a}", "fit"),
             job(REF / c.name / "glb" / f"{c.name}.glb", f"ref_{c.name}", "ref")]
run(jobs)
setup(6.4)
fig = plt.figure(figsize=(7.0, 5.3))
tw = 0.122; th = tw * 7.0 / 5.3; nrow = 5
heads = ["input", "visual hull", "TriCoder + fit", "reference"]
for i, c in enumerate(pick):
    a = best_arm(c)
    col, row = i // nrow, i % nrow
    x0 = 0.005 + col * 0.505
    y0 = 0.94 - (row + 1) * th - row * 0.04
    uv, um = U.get(f"visual_hull_dev/{c.name}/vh"), U.get(f"{RUN.name}/{c.name}/{a}") or U.get(f"{RUN.name}/{c.name}/v2best")
    ims = [input_view(c.name), crop(Image.open(RND / f"vh_{c.name}.png")), crop(Image.open(RND / f"fit_{c.name}_{a}.png")),
           crop(Image.open(RND / f"ref_{c.name}.png"))]
    fmt = lambda d, x: f"CD {d:.3f} | U {x:.2f}" if x is not None else f"CD {d:.3f}"
    labs = [c.name.rsplit("_", 1)[0][:18], fmt(VHC[c.name], uv), fmt(cd(c, a), um), ""]
    for j, (im, lab) in enumerate(zip(ims, labs)):
        ax = fig.add_axes([x0 + j * tw, y0, tw - 0.006, th])
        tile(ax, im, lab, fs=5.2)
        if row == 0:
            ax.set_title(heads[j], fontsize=6.4, loc="center", fontweight="bold", pad=2)
save(fig, "supp_gal_vh")
print([c.name for c in pick])
