"""Appendix gallery: Rule S on dev (SFT-clean, 8 samples per problem). Random problems (seed 1), one per generator, with
at least 6 executable samples. Each sample is shown with its own official render at the input's azimuth; frames mark the
DINOv3 pick (blue, used on test), the IoU-after-fit pick (orange, dashed) and the reference oracle (star)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import random
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from testtime3d.figures.gal_common import *
from testtime3d.figures.style import *
import testtime3d.rule_s as RS
DK = (58, 62, 72)

runs, rows = RS.table("v2best")
U = uni3d(["runs/sim_dev/uni3d_devk*.jsonl"])
rng = random.Random(1)
idx = list(range(len(rows)))
rng.shuffle(idx)
seen, pick = set(), []
for i in idx:
    case, samp = rows[i]
    fac = case.rsplit("_", 1)[0]
    ok = [s for s in samp if s and (s["cd"] / "base/renders/Image_015.png").is_file()]
    if fac in seen or len(ok) < 6:
        continue
    seen.add(fac); pick.append((case, samp))
    if len(pick) == 7:
        break

def ro(s):
    c = s["lv"][0]["cd_yawmin"]
    u = U.get(RS.ukey(s["cd"], "v2best"))
    return int(c <= 0.05 and (u or 0) >= 0.33), -c

setup(6.4)
fig = plt.figure(figsize=(7.0, 6.9))
tw = 0.108; th = tw * 7.0 / 6.9
for r, (case, samp) in enumerate(pick):
    p = RS.picks(samp, case)
    ok = [s for s in samp if s]
    orc = max(ok, key=ro)
    y0 = 0.955 - (r + 1) * th - r * 0.03
    ax = fig.add_axes([0.005, y0, tw - 0.006, th])
    tile(ax, crop(Image.open(SD.images(case) / "Image_015.png"), bg=DK), case.rsplit("_", 1)[0][:16], fs=5.2)
    if r == 0:
        ax.set_title("input", fontsize=6.4, loc="center", fontweight="bold", pad=2)
    for k, s in enumerate(samp):
        ax = fig.add_axes([0.005 + (k + 1) * tw + 0.012, y0, tw - 0.006, th])
        if s is None or not (s["cd"] / "base/renders/Image_015.png").is_file():
            tile(ax, Image.new("RGB", (256, 256), DK), "does not run", fs=5.2, ink=RED)
        else:
            lab = f"D {s['dino']:.2f} | CD {s['lv'][0]['cd_yawmin']:.3f}" if s["dino"] is not None else f"CD {s['lv'][0]['cd_yawmin']:.3f}"
            tile(ax, crop(Image.open(s["cd"] / "base/renders/Image_015.png"), bg=DK), lab, fs=5.0)
            if s is p["dino"]:
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=C3D, lw=2.0))
            if s is p["iou"]:
                ax.add_patch(Rectangle((0.03, 0.03), 0.94, 0.94, transform=ax.transAxes, fill=False, ec=CPL, lw=1.4, ls=(0, (3, 1.5))))
            if s is orc and ro(s)[0]:
                ax.plot([0.9], [0.9], marker="*", ms=7, color=AMBER, mec="white", mew=0.4, transform=ax.transAxes)
        if r == 0:
            ax.set_title(f"sample {k + 1}", fontsize=6.4, loc="center", fontweight="bold", pad=2)
fig.text(0.13, 0.997, "D: DINOv3 similarity to the input views; CD: Chamfer after the frozen fit.   "
         "Blue: DINOv3 pick (used on test).   Orange dashed: IoU pick.   star: counted as right object by RO after the fit.",
         fontsize=5.8, va="top", color=MUTED)
save(fig, "supp_gal_select")
print([c for c, _ in pick])
