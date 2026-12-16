"""Proportion-invariant Chamfer (aniso_cd.box_normalise + official cd_yawmin) for base, v2yaw and the final arm
(v2final: deform if used, else the PartFit choice, else v2yaw/base) of a sim dir.
python aniso_final.py --split dev [--runs substr,...] --out ../runs/aniso_final_dev.jsonl"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
import testtime3d.simulate_dev as SD  # noqa: E402
from testtime3d.aniso_cd import box_normalise  # noqa: E402
from testtime3d.simulate_a2 import sc  # noqa: E402


def final_glb(cd, fits):
    f = fits.get(f"{cd.parent.name}/{cd.name}")
    if not f:
        return None
    r = cd / "deform/result.json"
    use = (r.exists() and json.loads(r.read_text()).get("cd_yawmin") is not None and f.get("iou_exec") is not None
           and f["iou_exec"] > f.get("iou_in", 1) + 1e-3)
    g = cd / ("deform" if use else f["source"]) / "glb/program.glb"
    return g if g.is_file() else None


def score(job):
    key, glbs, ref, case = job
    out = {"key": key}
    for arm, glb in glbs.items():
        rng = np.random.default_rng(int(hashlib.sha256(case.encode()).hexdigest()[:8], 16))
        r = sc.load_mesh_points(ref, 8192, rng)
        g = sc.load_mesh_points(glb, 8192, rng) if glb else None
        out[arm] = None if r is None or g is None else float(sc.chamfer_with_yaw(box_normalise(r), box_normalise(g))[1])
    return out


import numpy as np  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--runs", default="")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    SD.SPLIT = a.split
    sim = ROOT / f"runs/sim_{a.split}"
    fits = json.loads((sim / "fits_deform.json").read_text())
    jobs = []
    for run in sorted(r for r in sim.iterdir() if r.is_dir() and r.name.startswith("eval_") and (not a.runs or any(s in r.name for s in a.runs.split(",")))):
        for cd in sorted(x for x in run.iterdir() if x.is_dir()):
            g = {k: str(cd / k / "glb/program.glb") if (cd / k / "glb/program.glb").is_file() else None for k in ("base", "v2yaw")}
            fg = final_glb(cd, fits)
            g["v2final"] = str(fg) if fg else (g["v2yaw"] or g["base"])
            if g["v2yaw"] is None:
                g["v2yaw"] = g["base"]
            jobs.append((f"{run.name}/{cd.name}", g, str(SD.ref_glb(cd.name)), cd.name))
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(score, jobs, chunksize=2))
    a.out.write_text("".join(json.dumps(r) + "\n" for r in res))
    print(len(res))


if __name__ == "__main__":
    main()
