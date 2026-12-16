"""Fig. collapse: (a) schematic of Eq. 2, (b) expected-update simulation, (c-f) logged statistics of the first RL run.
Logged values recovered from the original vector figure and the supplementary table."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from testtime3d.figures.style import *

setup(6.8)
fig = plt.figure(figsize=(7.0, 2.62))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1], hspace=0.95, wspace=0.42, left=0.05, right=0.995, top=0.93, bottom=0.11)

# (a) schematic
ax = fig.add_subplot(gs[0, 0:2])
p = np.array([0.34, 0.17, 0.11, 0.075, 0.055, 0.042, 0.033, 0.028, 0.024, 0.021, 0.019, 0.017, 0.015, 0.014])
x = np.arange(len(p)); k = 6
ax.add_patch(Rectangle((-0.6, 0), k + 0.2, 0.39, color=BG2D, zorder=0, lw=0))
ax.bar(x[:k], p[:k], color=C2D, width=0.72)
ax.bar(x[k:], p[k:], color="#d8d7d2", width=0.72)
ax.bar(x[k:], p[k:] * 0.55, bottom=p[k:], color="white", edgecolor=RED, hatch="/////", lw=0.6, width=0.72)
for xi, pi in zip(x[k:], p[k:]):
    ax.annotate("", (xi, pi * 1.55 + 0.03), (xi, pi * 1.55 + 0.005), arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.7, mutation_scale=5))
ax.text(0.9, 0.33, "$S_h$: tokens the sampler can emit", color="#0e7a52", fontsize=6.4)
ax.text(5.9, 0.215, "never sampled $\\Rightarrow$ never penalized:\nlogit drifts by $-\\eta\\bar A_h\\pi_\\theta(b)$, up when $\\bar A_h<0$", color=RED, fontsize=6.2, va="bottom")
ax.set_xticks([]); ax.set_ylim(0, 0.39); ax.set_xlim(-0.7, len(p) - 0.3)
ax.set_xlabel("next tokens, sorted by $\\pi_\\theta$", labelpad=2); ax.set_ylabel("probability")
clean(ax, None); ax.set_title("(a) Why a truncated sampler lets the tail grow")

# (b) simulation of Eq. 2 for one context with free logits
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

ax = fig.add_subplot(gs[0, 2:4])
curves = [("trunc_full", RED, "-", "truncated sampler, full-softmax gradient"), ("temp", AMBER, "--", "temperature mismatch only"),
          ("trunc_q", PURPLE, ":", "truncated, gradient of $\\log q$"), ("ours", C2D, "-", "one distribution (ours)")]
finals = []
for mode, c, ls, lab in curves:
    y = simulate(mode)
    ax.plot(y, color=c, ls=ls, lw=1.5)
    finals.append((y[-1], lab, c))
ymax = max(f[0] for f in finals) * 1.0
ax.set_xlim(0, 400); ax.set_ylim(0, None)
lo_, hi_ = ax.get_ylim(); gap = (hi_ - lo_) * 0.12; placed = []
for yv, lab, c in sorted(finals):
    yy = yv if not placed else max(yv, placed[-1] + gap); placed.append(yy)
    ax.text(406, yy, lab, color=c, fontsize=6.2, va="center")
ax.set_xlabel("update", labelpad=1); ax.set_ylabel("tail mass")
clean(ax); ax.set_title("(b) Simulated tail mass under four sampler/learner pairings")

# (c-f) logged statistics of the first run (steps; band = min-max over steps 31-80; dashed = alarm at step 90)
runs = {
    "(c) Entropy  0.30 → 1.02": dict(c=C3D, pre=[(3, .51), (18, .40), (33, .30), (38, .31)], band=(.27, .34),
                                     post=[(86, .30), (89, .32), (90, .37), (91, .35)], res=[(95, .47), (99, .58), (103, 1.02)], ylim=(0, 1.1)),
    "(d) Gradient norm  0.06 → 1.25": dict(c=PURPLE, pre=[], band=(.05, .09), post=[(86, .11), (89, .14), (90, .14), (91, .17)],
                                           res=[(95, .36), (99, .66), (103, 1.25)], ylim=(0, 1.35)),
    "(e) Truncated (%)  0.4 → 15.5": dict(c=RED, pre=[(3, 4.5), (18, 3.1), (33, 1.4), (38, 1.4)], band=(.3, 1.4),
                                                    post=[(86, .4), (89, 1.5), (90, 1.2), (91, 1.4)], res=[(95, 5.4), (99, 12.2), (103, 15.5)], ylim=(0, 17), ref=(1.0, 3.5)),
    "(f) Mean reward  0.67 → 0.50": dict(c=MUTED, pre=[(3, .62), (18, .64), (33, .66), (38, .66)], band=(.65, .69),
                                         post=[(86, .66), (89, .67), (90, .66), (91, .65)], res=[(95, .58), (99, .51), (103, .50)], ylim=(.47, .72)),
}
for j, (title, r) in enumerate(runs.items()):
    ax = fig.add_subplot(gs[1, j])
    lo, hi = r["ylim"]
    ax.axvspan(31, 80, color=FAINT, lw=0, zorder=0)
    ax.add_patch(Rectangle((31, r["band"][0]), 49, r["band"][1] - r["band"][0], color=r["c"], alpha=0.35, lw=0))
    if "ref" in r:
        ax.axhspan(*r["ref"], color=C2D, alpha=0.12, lw=0)
        ax.text(40, r["ref"][1] + 6.5, "restarted run\n(steps 1–148)", color="#0e7a52", fontsize=5.6, ha="center")
    for seg, mk in ((r["pre"], "o"), (r["post"], "o"), (r["res"], "o")):
        if seg:
            sx, sy = zip(*seg); ax.plot(sx, sy, color=r["c"], lw=1.3, marker=mk, ms=2.6)
    ax.axvline(90, color=INK, ls=(0, (2.5, 2)), lw=0.8)
    ax.set_xlim(0, 106); ax.set_ylim(lo, hi); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("RL step", labelpad=1); clean(ax); ax.set_title(title, fontsize=6.6)
fig.text(0.05, 0.505, "First RL run: 3D and plot rollouts truncated (top-$p$ 0.8, top-$k$ 20), learner at temperature 1 over the full vocabulary. "
         "Shaded: steps 31–80 (only min–max logged); dashed: collapse alarm.", fontsize=6.2, color=MUTED)
save(fig, "fig_collapse")
