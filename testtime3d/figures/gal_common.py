"""Shared helpers for the appendix galleries (dev split unless noted)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

from testtime3d.paths import FIG_RENDERS, WORK as ROOT  # noqa: E402
import testtime3d.simulate_dev as SD  # noqa: E402
HERE = Path(__file__).resolve().parent
RND = FIG_RENDERS
SIM = ROOT / "runs/sim_dev"
REF = ROOT / "dev/oracle/qwen3vl8b"
COL = {"prog": (0.70, 0.80, 0.95), "fit": (0.62, 0.86, 0.76), "ref": (0.86, 0.82, 0.76), "vh": (0.78, 0.78, 0.78)}


def jl(p, d=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return d


def uni3d(globs):
    U = {}
    for g in globs:
        for f in sorted(ROOT.glob(g)):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r.get("uni3d") is not None:
                    U[r["key"]] = r["uni3d"]
    return U


def cd(c, arm):
    r = jl(c / arm / "result.json", {})
    return r.get("cd_yawmin")


def best_arm(c):
    ch = jl(c / "v2best/choice.json")
    if ch and (c / ch["arm"] / "glb/program.glb").is_file() and cd(c, ch["arm"]) is not None:
        return ch["arm"]
    return "v2yaw" if cd(c, "v2yaw") is not None else "base"


BG = (241, 240, 236)


def crop(im, pad=0.06, bg=BG):
    """RGBA -> RGB on bg, cropped to a square around the alpha bbox (canvas padded so the crop never leaves it)."""
    im = im.convert("RGBA")
    P = im.size[0] // 2
    big = Image.new("RGBA", (im.size[0] + 2 * P, im.size[1] + 2 * P), (0, 0, 0, 0))
    big.paste(im, (P, P))
    im = big
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a > 8)
    if len(xs) == 0:
        out = Image.new("RGB", (256, 256), bg)
        return out
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    s = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * pad) / 2
    box = (int(cx - s), int(cy - s), int(cx + s), int(cy + s))
    base = Image.new("RGBA", im.size, bg + (255,))
    return Image.alpha_composite(base, im).convert("RGB").crop(box).resize((256, 256), Image.LANCZOS)


def input_view(case, split="dev", view="Image_015.png"):
    SD.SPLIT = split
    return crop(Image.open(SD.images(case) / view))


def job(glb, tag, kind, frame=15):
    RND.mkdir(parents=True, exist_ok=True)
    out = RND / f"{tag}.png"
    return {"glb": str(glb), "out": str(out), "frame": frame, "color": COL[kind]}


def tile(ax, im, label=None, color="none", lw=0.8, fs=5.4, ink="#333333"):
    ax.imshow(im)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(color); s.set_linewidth(lw)
    if label:
        ax.text(0.5, -0.03, label, transform=ax.transAxes, fontsize=fs, color=ink, va="top", ha="center", linespacing=1.0)
