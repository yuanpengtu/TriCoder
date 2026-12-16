"""Proportion-invariant Chamfer: the official cd_yawmin after normalising each axis of both point
clouds to [-1, 1] (bounding-box centre, per-axis half extent), instead of the unit sphere.
It is blind to global proportions, so it measures shape beyond them; the proportion tail cannot
change it except through resampling. Writes runs/aniso/<run>.jsonl with key, cd_aniso, cd_official.
python aniso_cd.py --runs substr,... --arms base,v2
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
from testtime3d.simulate_a2 import sc  # noqa: E402

SIM = ROOT / "runs/sim_test"
REFS = ROOT / "test/references/references"


def box_normalise(p):
    lo, hi = p.min(0), p.max(0)
    return (p - (lo + hi) / 2) / np.maximum((hi - lo) / 2, 1e-9)


def score(job):
    run, case, arm = job
    glb = SIM / run / case / arm / "glb/program.glb"
    rng = np.random.default_rng(int(hashlib.sha256(case.encode()).hexdigest()[:8], 16))
    r = sc.load_mesh_points(str(REFS / case / "glb" / f"{case}.glb"), 8192, rng)
    g = sc.load_mesh_points(str(glb), 8192, rng) if glb.is_file() else None
    if r is None or g is None:
        return f"{run}/{case}/{arm}", None
    _, cd_a, _, _ = sc.chamfer_with_yaw(box_normalise(r), box_normalise(g))
    return f"{run}/{case}/{arm}", float(cd_a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--arms", default="base,v2")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    out = ROOT / "runs/aniso"
    out.mkdir(exist_ok=True)
    jobs = [(r.name, c.name, a) for r in sorted(SIM.iterdir())
            if r.is_dir() and any(s in r.name for s in args.runs.split(","))
            for c in sorted(r.iterdir()) for a in args.arms.split(",")]
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(score, jobs, chunksize=4))
    (out / "aniso.jsonl").open("a").write("".join(json.dumps({"key": k, "cd_aniso": v}) + "\n" for k, v in res))
    print(len(res), sum(v is not None for _, v in res))


if __name__ == "__main__":
    main()
