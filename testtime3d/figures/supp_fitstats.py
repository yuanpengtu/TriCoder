"""Appendix: what the frozen fit changes on dev (two RL checkpoints, executable programs): (a) silhouette IoU before vs.
after, (b) fitted axis scales, (c) which level is finally kept, (d) change in Chamfer vs. change in Uni3D."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import json
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from testtime3d.figures.gal_common import ROOT, SIM, jl, uni3d, cd
from testtime3d.figures.style import *

F = jl(SIM / "fits.json", {})
U = uni3d(["runs/sim_dev/uni3d_*.jsonl"])
iou0, iou1, scales, yaws, arms, dcd, du, right = [], [], [], [], Counter(), [], [], []
for run in sorted(SIM.iterdir()):
    if not (run.is_dir() and ("tricoder_seed1" in run.name or "tricoder_dev_s80" in run.name)):
        continue
    for c in sorted(x for x in run.iterdir() if x.is_dir()):
        b = cd(c, "base")
        if b is None:
            continue
        info = F.get(f"{run.name}/{c.name}", {}).get("v2yaw", {}).get("info", {})
        ch = jl(c / "v2best/choice.json")
        if not info or "iou_base" not in info:
            arms["program"] += 1
            continue
        g_ok = cd(c, "v2yaw") is not None
        final = ch["arm"] if ch and cd(c, ch["arm"]) is not None else ("v2yaw" if g_ok else "base")
        name = {"base": "program", "v2yaw": "+ global", "part": "+ parts (8)", "part16": "+ parts (16)", "pbox": "+ parts (box)"}.get(final, final)
        arms[name] += 1
        iou0.append(info["iou_base"]); iou1.append(ch["iou"] if ch and ch.get("iou", -1) >= 0 else info.get("iou", info["iou_base"]))
        if g_ok:
            scales.append(info["s"]); yaws.append(info.get("yaw", 0))
        ub, uf = U.get(f"{run.name}/{c.name}/base"), U.get(f"{run.name}/{c.name}/v2best")
        f = cd(c, "v2best") or cd(c, "v2yaw") or b
        if ub is not None and uf is not None:
            dcd.append(f - b); du.append(uf - ub); right.append(ub >= 0.5)
iou0, iou1, scales = np.array(iou0), np.array(iou1), np.array(scales)
setup(6.6)
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.85), gridspec_kw=dict(wspace=0.55, width_ratios=[1, 1, 1.1, 1]))
ax = axs[0]
ax.scatter(iou0, iou1, s=4, color=C3D, alpha=0.6, lw=0)
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=(0, (2, 2)))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("IoU of the program", labelpad=1); ax.set_ylabel("IoU after the fit")
ax.set_title("(a) Silhouette IoU", fontsize=6.6)
clean(ax, None)
ax = axs[1]
bins = np.linspace(-1.6, 1.6, 33)
for j, (lab, c) in enumerate((("x", C3D), ("y", C2D), ("z", CPL))):
    ax.hist(np.log2(scales[:, j]), bins=bins, histtype="step", lw=1.2, color=c, label=lab)
ax.axvline(0, color=MUTED, lw=0.6)
ax.set_xlabel("log$_2$ fitted scale", labelpad=1); ax.set_ylabel("programs"); ax.legend(frameon=False, loc="upper right", handlelength=1)
ax.set_title("(b) Global scale per axis", fontsize=6.6); clean(ax)
ax = axs[2]
order = ["program", "+ global", "+ parts (8)", "+ parts (16)", "+ parts (box)"]
vals = [arms.get(k, 0) for k in order]
ax.barh(range(len(order))[::-1], vals, color=[MUTED, C3D, C2D, C2D, C2D], height=0.6)
for i, v in enumerate(vals):
    ax.text(v + 3, len(order) - 1 - i, str(v), va="center", fontsize=5.8)
ax.set_yticks(range(len(order))[::-1]); ax.set_yticklabels(order); ax.set_xlabel("programs", labelpad=1)
yc = Counter(yaws)
ax.set_title("(c) Level kept", fontsize=6.6)
clean(ax, "x"); ax.set_xlim(0, max(vals) * 1.2)
ax = axs[3]
dcd, du, right = np.array(dcd), np.array(du), np.array(right)
ax.scatter(dcd[~right], du[~right], s=4, color=MUTED, alpha=0.5, lw=0, label=f"Uni3D<0.5 before ({(~right).sum()})")
ax.scatter(dcd[right], du[right], s=7, color=RED, alpha=0.9, lw=0, label=f"Uni3D$\\geq$0.5 before ({right.sum()})")
ax.axhline(0, color=MUTED, lw=0.5); ax.axvline(0, color=MUTED, lw=0.5)
ax.set_xlim(-0.2, 0.1); ax.set_xlabel("$\\Delta$ Chamfer (fit $-$ program)", labelpad=1); ax.set_ylabel("$\\Delta$ Uni3D")
ax.legend(frameon=False, fontsize=5.2, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
ax.set_title("(d) Change after the fit", fontsize=6.6); clean(ax, None)
save(fig, "supp_fitstats")
print(len(iou0), np.median(iou0), np.median(iou1), dict(arms), dict(yc), "dcd<0:", (dcd < 0).mean(), "du>0:", (du > 0).mean(), "med du", np.median(du), "n", len(dcd))
print("scales median abs log2:", np.median(np.abs(np.log2(scales)), 0))
