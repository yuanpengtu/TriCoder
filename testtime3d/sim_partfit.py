"""PartFit on the official-generation runs (runs/sim_<split>/<run>/<case>/): start from the executed v2yaw
program (or the base program when v2yaw left it unchanged), fit the parts, append the part tail, export and
score. Arms written per case:
  <arm>       the part-tailed program as executed
  v2<arm>     the reference-free choice: <arm> if its executed silhouette IoU beats the starting program's,
              else the starting program (v2yaw, or base); result.json only
Fit info in runs/sim_<split>/fits_<arm>.json.  Arm names: part / part16 (merged pieces, 8 / 16), pbox / pbox16 (box assignment).
python sim_partfit.py --split dev [--runs substr,...] [--arm part]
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
from testtime3d.partfit import fit_parts, with_part_tail  # noqa: E402
from testtime3d.run_case import read_json  # noqa: E402
from testtime3d.simulate_a2 import cd_to_ref, export  # noqa: E402

CONFIGS = {"part": {"max_parts": 8}, "part16": {"max_parts": 16},
           "pbox": {"max_parts": 8, "use_boxes": True}, "pbox16": {"max_parts": 16, "use_boxes": True}}


def source(case_dir):
    for kind in ("v2yaw", "base"):
        d = case_dir / kind
        if (d / "glb/program.glb").is_file() and (d / "program.py").is_file():
            return kind, d
    return None, None


def solve(job):
    key, glb, case, cfg = job
    try:
        parts, info = fit_parts(glb, SD.images(case), **cfg)
        return key, parts, info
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
    p.add_argument("--arm", default="part", choices=sorted(CONFIGS))
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    SD.SPLIT = a.split
    sim = ROOT / f"runs/sim_{a.split}"
    runs = [r for r in sorted(sim.iterdir()) if r.is_dir() and r.name.startswith("eval_")
            and (not a.runs or any(x in r.name for x in a.runs.split(",")))]
    fits_path = sim / f"fits_{a.arm}.json"
    fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
    src, todo = {}, []
    for run in runs:
        for cd in sorted(run.iterdir()):
            kind, d = source(cd)
            if d is None:
                continue
            key = f"{run.name}/{cd.name}"
            src[key] = (kind, d)
            if key not in fits:
                todo.append((key, str(d / "glb/program.glb"), cd.name, CONFIGS[a.arm]))
    print(len(src), "cases,", len(todo), "to fit", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (key, parts, info) in enumerate(pool.map(solve, todo, chunksize=1)):
            fits[key] = {**info, "source": src[key][0], "parts_spec": parts}
            if i % 50 == 49:
                fits_path.write_text(json.dumps(fits))
    fits_path.write_text(json.dumps(fits))
    print("fits done", flush=True)

    def work(key):
        rn, case = key.split("/")
        d = sim / rn / case / a.arm
        res = read_json(d / "result.json", None)
        if res is None:
            prog = with_part_tail((src[key][1] / "program.py").read_text(), fits[key]["parts_spec"],
                                  CONFIGS[a.arm].get("use_boxes", False))
            res = export(d, prog)
            glb = d / "glb/program.glb"
            if glb.is_file():
                res["cd_yawmin"] = cd_to_ref(glb, SD.ref_glb(case), case)
            (d / "result.json").write_text(json.dumps(res))
        return key, res

    keys = [k for k in src if fits.get(k, {}).get("parts_spec")]
    with ThreadPoolExecutor(a.workers) as pool:
        results = dict(pool.map(work, keys))
    need = [(k, str(sim / k / a.arm / "glb/program.glb"), k.split("/")[1]) for k in keys
            if (sim / k / a.arm / "glb/program.glb").is_file() and fits[k].get("iou_exec") is None]
    with ProcessPoolExecutor(a.workers) as pool:
        for k, x in pool.map(exec_iou, need, chunksize=2):
            fits[k]["iou_exec"] = x
    fits_path.write_text(json.dumps(fits))
    used = 0
    for key, (kind, d) in src.items():
        f, r = fits.get(key, {}), results.get(key, {})
        use = (r.get("cd_yawmin") is not None and f.get("iou_exec") is not None
               and f["iou_exec"] > f.get("iou_in", 1) + 1e-3)
        used += use
        out = sim / key / f"v2{a.arm}"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(sim / key / (a.arm if use else kind) / "result.json", out / "result.json")
    print(f"done: {len(keys)} fitted, {used} used of {len(src)}", flush=True)


if __name__ == "__main__":
    main()
