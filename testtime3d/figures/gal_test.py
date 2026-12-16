"""Appendix gallery: the frozen test run. Random test problems (seed 4): 5 from seen and 4 from unseen generators.
Columns: input, TriCoder seed 1 (first sampling seed) program and + fit, SFT-clean DINOv3 select@8 and + fit, visual hull,
reference. Labels: official Chamfer | Uni3D, as scored in the single report run."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import json, random
import matplotlib.pyplot as plt
from testtime3d.figures.gal_common import *
from testtime3d.figures.render_batch import run
from testtime3d.figures.style import *
import testtime3d.test_eval as TE

R = json.loads((ROOT / "runs/test_report.json").read_text())
U = TE.load_u3()
REFT = ROOT / "test/references/references"
RUNT = next(r for r in (ROOT / "runs/sim_test").iterdir() if r.name.startswith("eval_3dcbimage_tricoder_seed1_"))
VHC = {json.loads(l)["case"]: json.loads(l)["cd"] for l in (ROOT / "runs/visual_hull_test.jsonl").read_text().splitlines()}
VHU = {}
for f in (ROOT / "runs/u3").glob("uni3d_vh_[ab].jsonl"):
    for l in f.read_text().splitlines():
        r = json.loads(l); VHU[r["key"].split("/")[1]] = r.get("uni3d")
un = set(R["unseen"])
cases = [c for c in R["cases"] if VHC.get(c) is not None]
rng = random.Random(4)
seen_c = rng.sample([c for c in cases if c not in un], 5)
un_c = rng.sample([c for c in cases if c in un], 4)
pick = seen_c + un_c

def k8path(key):  # k8/<arm>/<case>/<level>
    _, arm, case, lv = key.split("/")
    return ROOT / "runs/k8_score" / arm / f"test__{case}" / lv / "glb/program.glb"

cols = []
jobs = []
for c in pick:
    lv = TE.sim_levels(RUNT / c) if (RUNT / c).is_dir() else None
    p = R["picks"][c]["dino"]
    row = {"case": c}
    if lv:
        row["p"] = (lv["raw"][1], lv["raw"][0]["cd_yawmin"], U.get(lv["raw"][2]))
        row["pf"] = (lv["fit"][1], lv["fit"][0]["cd_yawmin"], U.get(lv["fit"][2]))
    if p:
        rk, fk = p
        rr = TE.jl(k8path(rk).parent.parent / "result.json"); fr = TE.jl(k8path(fk).parent.parent / "result.json")
        row["d"] = (k8path(rk), rr["cd_yawmin"], U.get(rk)); row["df"] = (k8path(fk), fr["cd_yawmin"], U.get(fk))
    vh = ROOT / "runs/visual_hull_test" / c / "glb/program.glb"
    row["vh"] = (vh, VHC[c], VHU.get(c))
    for k, kind in (("p", "prog"), ("pf", "fit"), ("d", "prog"), ("df", "fit"), ("vh", "vh")):
        if k in row:
            jobs.append(job(row[k][0], f"test_{c}_{k}", kind))
    jobs.append(job(REFT / c / "glb" / f"{c}.glb", f"testref_{c}", "ref"))
    cols.append(row)
run(jobs)
setup(6.4)
fig = plt.figure(figsize=(7.0, 8.4))
tw = 0.141; th = tw * 7.0 / 8.4
heads = ["input", "TriCoder", "+ fit", "select@8", "+ fit", "visual hull", "reference"]
for i, row in enumerate(cols):
    c = row["case"]
    y0 = 0.955 - (i + 1) * th - i * 0.0245 - (0.02 if i >= 5 else 0)
    ims = [input_view(c, split="test")]
    labs = [c.replace("_seed0", "")[:20] + (" (unseen)" if c in un else "")]
    for k in ("p", "pf", "d", "df", "vh"):
        if k in row and (RND / f"test_{c}_{k}.png").exists():
            ims.append(crop(Image.open(RND / f"test_{c}_{k}.png")))
            _, d, u = row[k]
            labs.append(f"CD {d:.3f} | U {u:.2f}" if u is not None else f"CD {d:.3f}")
        else:
            ims.append(Image.new("RGB", (256, 256), BG)); labs.append("does not run")
    ims.append(crop(Image.open(RND / f"testref_{c}.png"))); labs.append("")
    for j, (im, lab) in enumerate(zip(ims, labs)):
        ax = fig.add_axes([0.005 + j * tw, y0, tw - 0.006, th])
        tile(ax, im, lab, fs=5.2, ink=RED if lab == "does not run" else "#333333")
        if i == 0:
            ax.set_title(heads[j], fontsize=6.6, loc="center", fontweight="bold", pad=2)
save(fig, "supp_gal_test")
print(pick)
