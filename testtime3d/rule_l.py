"""Pre-registered Rule L (README: fair dev->test protocol) on dev: sequential adoption of the fit levels, pooled over the two RL dev runs.
Primary metrics: RO@1 = CD<=0.05 AND Uni3D>=0.33 (failures miss) and Uni3D (failures 0); case-paired bootstrap 95%
(10k, resampling problems; both runs of a problem stay together).  Adopt L over the previous level iff
dRO CI lo > 0 and dUni3D CI hi >= 0; a failing level drops all later levels.
python rule_l.py [--runs tricoder_dev_s80,tricoder_seed1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402

SIM = ROOT / "runs/sim_dev"
LEVELS = ["base", "v2yaw", "v2best", "v2final"]
NAMES = {"base": "program", "v2yaw": "+ global", "v2best": "+ parts", "v2final": "+ shape"}


def load_uni3d():
    u = {}
    for f in list(SIM.glob("uni3d_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("uni3d") is not None:
                u[r["key"]] = r["uni3d"]
    return u


def boot(d, groups, n=10000, seed=0):
    """Mean paired difference with a problem-level bootstrap (rows sharing a group are resampled together)."""
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    sums = np.array([d[idx[g]].sum() for g in ug])
    cnts = np.array([len(idx[g]) for g in ug])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ug), (n, len(ug)))
    bs = sums[pick].sum(1) / cnts[pick].sum(1)
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="tricoder_dev_s80,tricoder_seed1")
    a = ap.parse_args()
    u = load_uni3d()
    rows = []  # (case, {level: (ro, uni3d, cd01, cd05)})
    missing = 0
    for run in sorted(SIM.iterdir()):
        if not (run.is_dir() and any(s in run.name for s in a.runs.split(","))):
            continue
        for c in sorted(x for x in run.iterdir() if x.is_dir()):
            m = {}
            for lv in LEVELS:
                f = c / lv / "result.json"
                cd = json.loads(f.read_text()).get("cd_yawmin") if f.exists() else None
                if cd is None:
                    m[lv] = (0, 0.0, 0, 0)
                    continue
                key = f"{run.name}/{c.name}/{lv}"
                if key not in u:
                    missing += 1
                    m = None
                    break
                m[lv] = (int(cd <= 0.05 and u[key] >= 0.33), u[key], int(cd <= 0.01), int(cd <= 0.05))
            if m is not None:
                rows.append((c.name, m))
    groups = np.array([r[0] for r in rows])
    print(f"rows {len(rows)} (problems {len(set(groups))}); rows skipped for missing Uni3D: {missing}")
    M = {lv: np.array([r[1][lv] for r in rows], float) for lv in LEVELS}
    print("level      RO@1   Uni3D  CD<=.01 CD<=.05")
    for lv in LEVELS:
        print(f"{NAMES[lv]:9s} {100 * M[lv][:, 0].mean():6.1f} {100 * M[lv][:, 1].mean():6.1f} {100 * M[lv][:, 2].mean():7.1f} {100 * M[lv][:, 3].mean():7.1f}")
    alive = True
    for prev, lv in zip(LEVELS, LEVELS[1:]):
        dro = boot(M[lv][:, 0] - M[prev][:, 0], groups)
        du = boot(M[lv][:, 1] - M[prev][:, 1], groups)
        d01 = boot(M[lv][:, 2] - M[prev][:, 2], groups)
        ok = alive and dro[1] > 0 and du[2] >= 0
        print(f"{NAMES[lv]:9s} vs {NAMES[prev]:9s}: dRO {dro[0]:+.1f} [{dro[1]:+.1f},{dro[2]:+.1f}]  dUni3D {du[0]:+.2f} "
              f"[{du[1]:+.2f},{du[2]:+.2f}]  dCD.01 {d01[0]:+.1f} [{d01[1]:+.1f},{d01[2]:+.1f}]  -> {'ADOPT' if ok else 'DROP'}")
        alive = ok


if __name__ == "__main__":
    main()
