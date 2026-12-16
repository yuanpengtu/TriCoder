"""Shared figure style for the TriCoder paper (all figures)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from testtime3d.paths import FIG_OUT  # noqa: E402

C3D, C2D, CPL = "#2a78d6", "#1baf7a", "#eb6834"      # family colors: 3D / 2D / plots
INK, MUTED, GRID, FAINT = "#1d1d1b", "#6b6a66", "#e6e5e1", "#f4f3f0"
RED, PURPLE, AMBER = "#d9473f", "#6250d6", "#e8a100"
BG3D, BG2D, BGPL = "#eaf2fc", "#e6f6ef", "#fdeee6"


def setup(fs=7.0):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "font.size": fs, "axes.titlesize": fs + 0.6, "axes.labelsize": fs, "xtick.labelsize": fs - 0.6,
        "ytick.labelsize": fs - 0.6, "legend.fontsize": fs - 0.6, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
        "text.color": INK, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def clean(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def save(fig, name, out=None):
    out = out or str(FIG_OUT)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{out}/{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    print("saved", name)
