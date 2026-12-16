"""DeformFit on top of the PartFit choice (runs/sim_<split>/<run>/<case>/v2best/choice.json; else the v2yaw or
base program): fit, append the deformation tail, export, score. Arms per case:
  deform      the deformation-tailed program as executed
  v2final     deform if its executed silhouette IoU beats the starting program's, else the starting program
Fit info in runs/sim_<split>/fits_deform.json.
python sim_deform.py --split dev [--runs substr,...]
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
import testtime3d.silhouette as S  # noqa: E402
import testtime3d.simulate_dev as SD  # noqa: E402
from testtime3d.deformfit import fit_deform, with_deform_tail  # noqa: E402
from testtime3d.run_case import read_json  # noqa: E402
from testtime3d.simulate_a2 import cd_to_ref, export  # noqa: E402

ARM = "deform"


def source(cd):
    ch = cd / "v2best/choice.json"
    if ch.exists():
        a = json.loads(ch.read_text())["arm"]
        if (cd / a / "glb/program.glb").is_file():
            return a
    return next((k for k in ("v2yaw", "base") if (cd / k / "glb/program.glb").is_file()), None)


def solve(job):
    key, glb, case = job
    try:
        spec, info = fit_deform(glb, SD.images(case))
        return key, spec, info
    except Exception as e:  # noqa: BLE001
        return key, None, {"error": repr(e)[:200]}


def exec_iou(job):
    key, glb, case = job
    try:
        return key, S.iou(S.splat_masks(S.surface_points(glb)), S.image_masks(SD.images(case)))
    except Exception:  # noqa: BLE001
        return key, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev", choices=("dev", "test"))
    p.add_argument("--runs", default="")
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    SD.SPLIT = a.split
    sim = ROOT / f"runs/sim_{a.split}"
    runs = [r for r in sorted(sim.iterdir()) if r.is_dir() and r.name.startswith("eval_")
            and (not a.runs or any(x in r.name for x in a.runs.split(",")))]
    fits_path = sim / f"fits_{ARM}.json"
    fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
    src = {}
    for run in runs:
        for cd in sorted(x for x in run.iterdir() if x.is_dir()):
            s = source(cd)
            if s:
                src[f"{run.name}/{cd.name}"] = s
    todo = [(k, str(sim / k / s / "glb/program.glb"), k.split("/")[1]) for k, s in src.items()
            if fits.get(k, {}).get("source") != s]
    print(len(src), "cases,", len(todo), "to fit", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (k, spec, info) in enumerate(pool.map(solve, todo, chunksize=1)):
            fits[k] = {**info, "source": src[k], "spec": spec}
            if i % 50 == 49:
                fits_path.write_text(json.dumps(fits))
    fits_path.write_text(json.dumps(fits))
    print("fits done", flush=True)

    def work(k):
        d = sim / k / ARM
        res = read_json(d / "result.json", None)
        if res is None:
            res = export(d, with_deform_tail((sim / k / src[k] / "program.py").read_text(), fits[k]["spec"]))
            glb = d / "glb/program.glb"
            if glb.is_file():
                res["cd_yawmin"] = cd_to_ref(glb, SD.ref_glb(k.split("/")[1]), k.split("/")[1])
            (d / "result.json").write_text(json.dumps(res))
        return k, res

    keys = [k for k in src if fits[k].get("spec")]
    with ThreadPoolExecutor(a.workers) as pool:
        results = dict(pool.map(work, keys))
    need = [(k, str(sim / k / ARM / "glb/program.glb"), k.split("/")[1]) for k in keys
            if (sim / k / ARM / "glb/program.glb").is_file() and fits[k].get("iou_exec") is None]
    with ProcessPoolExecutor(a.workers) as pool:
        for k, x in pool.map(exec_iou, need, chunksize=2):
            fits[k]["iou_exec"] = x
    fits_path.write_text(json.dumps(fits))
    used = 0
    for k, s in src.items():
        f, r = fits.get(k, {}), results.get(k, {})
        use = (r.get("cd_yawmin") is not None and f.get("iou_exec") is not None
               and f["iou_exec"] > f.get("iou_in", 1) + 1e-3)
        used += use
        out = sim / k / "v2final"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(sim / k / (ARM if use else s) / "result.json", out / "result.json")
    print(f"done: {len(keys)} fitted, {used} used of {len(src)}", flush=True)


if __name__ == "__main__":
    main()
