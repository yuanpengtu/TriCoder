"""Appendix: sensitivity of the toy simulation of Eq. (2) (main paper Fig. collapse b). Final tail mass after 400 updates
for the four sampler/learner pairings while one parameter is varied and the others stay at their defaults."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import numpy as np
import matplotlib.pyplot as plt
from testtime3d.figures.style import *

def simulate(mode, steps=400, V=40, top=8, tau=0.7, eta=2.0, abar=-0.05, bonus=0.3):
    rng = np.random.default_rng(0)
    z = np.log(1 / np.arange(1, V + 1) ** 1.25) + rng.normal(0, 0.02, V)
    init_top = np.argsort(-z)[:top]; tail = np.ones(V, bool); tail[init_top] = False
    out = []
    for _ in range(steps):
        pi = np.exp(z - z.max()); pi /= pi.sum()
        out.append(pi[tail].sum())
        if mode == "ours":
            q = pi
        else:
            q = pi ** (1 / tau) if mode != "trunc_q" or True else pi
            q = pi ** (1 / tau)
            if mode in ("trunc_full", "trunc_q"):
                s = np.zeros(V, bool); s[np.argsort(-q)[:top]] = True; q = q * s
            q /= q.sum()
        g = np.zeros(V); g[init_top[0]] = 1
        A = abar + bonus * (g - q[init_top[0]])                 # mean advantage under q is exactly abar (< 0)
        Ab = (q * A).sum()
        if mode == "trunc_q":                                    # gradient of log q: support-restricted update
            dz = (q * A - Ab * q) / tau
        else:                                                    # full-softmax gradient (Eq. 2)
            dz = q * A - Ab * pi
        z = z + eta * dz
    return np.array(out)


curves = [("trunc_full", RED, "-", "truncated sampler, full-softmax gradient"), ("temp", AMBER, "--", "temperature mismatch only"),
          ("trunc_q", PURPLE, ":", "truncated, gradient of $\\log q$"), ("ours", C2D, "-", "one distribution (ours)")]
sweeps = [("abar", np.linspace(-0.2, 0.1, 13), "mean advantage $\\bar A$ under the sampler", "(a)"),
          ("top", np.array([2, 4, 6, 8, 12, 16, 24, 32]), "sampler support (top-$k$)", "(b)"),
          ("tau", np.linspace(0.5, 1.0, 11), "sampling temperature $\\tau$", "(c)"),
          ("eta", np.array([0.5, 1, 2, 4, 8]), "step size $\\eta$", "(d)")]
setup(6.6)
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.75), gridspec_kw=dict(wspace=0.38))
for ax, (k, xs, lab, tag) in zip(axs, sweeps):
    for mode, c, ls, name in curves:
        ys = [simulate(mode, **{k: (int(x) if k == "top" else float(x))})[-1] for x in xs]
        ax.plot(xs, ys, color=c, ls=ls, lw=1.3, marker="o", ms=2, label=name)
    d = dict(abar=-0.05, top=8, tau=0.7, eta=2.0)[k]
    ax.axvline(d, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    if k == "abar":
        ax.axvline(0, color=INK, lw=0.5)
    ax.set_xlabel(lab, labelpad=1); clean(ax); ax.set_title(f"{tag} vary {lab.split(' (')[0].split(' $')[0]}", fontsize=6.6)
axs[0].set_ylabel("tail mass after 400 updates")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False, fontsize=6.2)
save(fig, "supp_sim")
for k, xs, _, _ in sweeps:
    for mode, *_ in curves:
        print(k, mode, [round(float(simulate(mode, **{k: (int(x) if k == "top" else float(x))})[-1]), 3) for x in xs])
