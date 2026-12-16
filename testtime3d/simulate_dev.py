"""S4: choose the fit method on the dev split (201 unseen-factory image-to-3D cases).

For each dev eval output: base re-export, then each method's tail. Scores:
official cd_yawmin vs the executed target (valoracle GLB). Results in
runs/sim_dev/<run>/<case>/<method>/result.json (+ fit info in fits.json).
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
from testtime3d.fit_methods import fit  # noqa: E402
from testtime3d.run_case import read_json  # noqa: E402
from testtime3d.simulate_a2 import cd_to_ref, export  # noqa: E402
from testtime3d.tail import with_tail  # noqa: E402

DEV = ROOT / "dev"
METHODS = ("v1xyz", "v1z", "v2", "v2reg0.05", "v2gate", "v1keep")


SPLIT = "dev"


def ref_glb(case):
    if SPLIT == "test":
        return ROOT / "test/references/references" / case / "glb" / f"{case}.glb"
    return DEV / "oracle/qwen3vl8b" / case / "glb" / f"{case}.glb"


def images(case):
    if SPLIT == "test":
        return ROOT / "test/references/references" / case / "renders"
    return DEV / "images/3dcode_sandbox_renders/3dcode" / case / "code_geo"


def extract(run: Path) -> Path:
    x = run / "x"
    if not (x / ".extracted").exists():
        x.mkdir(exist_ok=True)
        with tarfile.open(run / "results.tar") as t:
            t.extractall(x, filter="data")
        (x / ".extracted").write_text("ok")
    return next(p for p in x.iterdir() if p.is_dir())


def solve(job):
    key, glb, case, methods = job
    out = {}
    for m in methods:
        try:
            if m == "oracle":  # upper bound: the reference object's proportions
                import numpy as np
                import testtime3d.silhouette as S
                from testtime3d.tail import proportions
                v = S.glb_vertices_blender(str(ref_glb(case)))
                target, info = list(proportions(np.maximum(v.max(0) - v.min(0), 1e-6))), {}
            else:
                target, info = fit(m, glb, images(case))
        except Exception as e:  # noqa: BLE001
            target, info = None, {"error": repr(e)[:200]}
        out[m] = {"target": target, "info": info}
    return key, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "runs/sim_dev")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--split", default="dev", choices=("dev", "test"))
    p.add_argument("--runs", default="")
    p.add_argument("--fits", default="fits.json")
    args = p.parse_args()
    global SPLIT
    SPLIT = args.split
    methods = args.methods.split(",")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, programs = [], {}
    root = ROOT / ("test/out" if SPLIT == "test" else "dev/out")
    runs = sorted(root.iterdir())
    if args.runs:
        runs = [r for r in runs if any(x in r.name for x in args.runs.split(","))]
    for run in runs:
        label_dir = extract(run)
        for case_dir in sorted(label_dir.iterdir()):
            case = case_dir.name
            prog = case_dir / f"{case}.py"
            if prog.is_file() and ref_glb(case).is_file() and images(case).is_dir():
                programs[(run.name, case)] = prog.read_text(errors="replace")
                jobs.append((run.name, case, "base", programs[(run.name, case)]))

    def work(job):
        rn, case, arm, code = job
        d = args.out / rn / case / arm
        res = read_json(d / "result.json", None)
        if res is None:
            res = export(d, code)
            glb = d / "glb/program.glb"
            if glb.is_file():
                res["cd_yawmin"] = cd_to_ref(glb, ref_glb(case), case)
            (d / "result.json").write_text(json.dumps(res))
        return job[:3], res

    with ThreadPoolExecutor(args.workers) as pool:
        results = dict(pool.map(work, jobs))
    print("base done", len(results), flush=True)
    fits_path = args.out / args.fits
    fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
    todo = []
    for (rn, c, _), r in results.items():
        need = [m for m in methods if m not in fits.get(f"{rn}/{c}", {})]
        if need and "ext" in r:
            todo.append((f"{rn}/{c}", str(args.out / rn / c / "base/glb/program.glb"), c, need))
    with ProcessPoolExecutor(args.workers) as pool:
        for key, out in pool.map(solve, todo, chunksize=2):
            fits.setdefault(key, {}).update(out)
    fits_path.write_text(json.dumps(fits))
    print("fits done", len(fits), flush=True)
    jobs = []
    for key, f in fits.items():
        rn, c = key.split("/")
        if (rn, c) not in programs:
            continue
        for m in methods:
            t = f.get(m, {}).get("target")
            if t is not None:
                jobs.append((rn, c, m, with_tail(programs[(rn, c)], *t)))
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, jobs))
    print("arms done", flush=True)


if __name__ == "__main__":
    main()
