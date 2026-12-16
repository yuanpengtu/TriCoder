"""Zero-GPU simulation of the proportion tail on the A2 package (49 pairs).

For each model's existing A2 outputs (SFT-orig, TriCoder), three arms, GLB export
only (official export_glb.py, network-isolated):
  base    the model's program as it ran in the harness eval
  spoken  program + fit_proportions(the model's own stated W, D, H (proportion probe))
  oracle  program + fit_proportions(the reference GLB's proportions)
Readouts, as A2: r = H / mean(W, D) of the output GLB; per pair
f = log(r_z150 / r_orig) / log 1.5, following if f >= 0.5; plus the
official cd_yawmin to the case's reference (shape_chamfer.py functions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
sys.path.insert(0, str(EVALUATOR / "metrics"))
from testtime3d.run_case import blender, glb_proportions, read_json, TOOLS  # noqa: E402
from testtime3d.tail import proportions, with_tail  # noqa: E402
import shape_chamfer as sc  # noqa: E402

A2 = ROOT / "a2"
DIMS = re.compile(r"W\s*,\s*D\s*,\s*H\s*=\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)")


def extract(tar: Path, dest: Path):
    marker = dest / ".extracted"
    if not marker.exists():
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as t:
            t.extractall(dest, filter="data")
        marker.write_text("ok")


def export(job: Path, program: str) -> dict:
    job = job.resolve()
    job.mkdir(parents=True, exist_ok=True)
    (job / "program.py").write_text(program)
    (job / "glb").mkdir(exist_ok=True)
    out = blender(job, TOOLS / "export_glb.py", [
        "--blender-export", "--script", str(job / "program.py"),
        "--out-glb", str(job / "glb/program.glb"),
        "--log-path", str(job / "glb/export_log.json"),
    ], 180, 2)
    out.update(read_json(job / "glb/export_log.json", {"status": "ERR_NOLOG"}))
    glb = job / "glb/program.glb"
    if glb.is_file():
        try:
            out["prop"], out["ext"] = glb_proportions(glb)
        except Exception as error:  # noqa: BLE001
            out["glb_error"] = repr(error)[:200]
    return out


def ratio(ext):
    w, d, h = ext
    return h / max((w + d) / 2, 1e-9)


def cd_to_ref(gen: Path, ref: Path, case: str):
    seed = int(hashlib.sha256(case.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    r = sc.load_mesh_points(str(ref), 8192, rng)
    g = sc.load_mesh_points(str(gen), 8192, rng)
    if r is None or g is None:
        return None
    _, cd_min, _, _ = sc.chamfer_with_yaw(sc.normalize_unit_sphere(r), sc.normalize_unit_sphere(g))
    return float(cd_min)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="sft_orig:sft_orig,tricoder:tricoder_seed1")
    p.add_argument("--out", type=Path, default=ROOT / "runs/sim_a2")
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()
    extract(A2 / "refs/refs-00000.tar", A2 / "refs/x")
    admission = json.loads((A2 / "admission.json").read_text())
    jobs = []
    case_info = {}
    for spec in args.models.split(","):
        name, label = spec.split(":")
        extract(A2 / name / "results.tar", A2 / name / "x")
        dims = json.loads((A2 / name / "dims.json").read_text())
        for case_dir in sorted((A2 / name / "x" / label).iterdir()):
            case = case_dir.name
            prog_path = case_dir / f"{case}.py"
            ref_glb = A2 / "refs/x/refs" / case / "glb" / f"{case}.glb"
            if not prog_path.is_file() or not ref_glb.is_file():
                continue
            program = prog_path.read_text(errors="replace")
            ref_prop, ref_ext = glb_proportions(ref_glb)
            m = DIMS.search(dims.get(case, ""))
            spoken = None
            if m:
                vals = [abs(float(x)) for x in m.groups()]
                if max(vals) > 0 and min(vals) > 0:
                    spoken = proportions(vals)
            case_info[(name, case)] = {"ref_prop": ref_prop, "ref_ext": ref_ext, "spoken": spoken,
                                  "ref_glb": str(ref_glb)}
            arms = {"base": program, "oracle": with_tail(program, *proportions(ref_ext))}
            if spoken:
                arms["spoken"] = with_tail(program, *spoken)
            for arm, code in arms.items():
                jobs.append((name, case, arm, code))

    def work(job):
        name, case, arm, code = job
        d = args.out / name / case / arm
        res = read_json(d / "result.json", None)
        if res is None:
            res = export(d, code)
            glb = d / "glb/program.glb"
            if glb.is_file():
                res["cd_yawmin"] = cd_to_ref(glb, Path(case_info[(name, case)]["ref_glb"]), case)
            (d / "result.json").write_text(json.dumps(res))
        return job[:3], res

    with ThreadPoolExecutor(args.workers) as pool:
        results = dict(pool.map(work, jobs))

    summary = {}
    for name in sorted({k[0] for k in results}):
        for arm in ("base", "spoken", "oracle"):
            follows, closer, cds, cd01, cd05, ok = [], [], [], [], [], 0
            n_cases = 0
            for case in sorted(c for c, v in admission.items() if v.get("admitted")):
                a = results.get((name, case, arm))
                b = results.get((name, case + "__z150", arm))
                for c, r in ((case, a), (case + "__z150", b)):
                    if r is not None:
                        n_cases += 1
                        if "ext" in r:
                            ok += 1
                        if r.get("cd_yawmin") is not None:
                            cds.append(r["cd_yawmin"])
                            cd01.append(r["cd_yawmin"] <= 0.01)
                            cd05.append(r["cd_yawmin"] <= 0.05)
                if a and b and "ext" in a and "ext" in b and ratio(a["ext"]) > 0 and ratio(b["ext"]) > 0:
                    f = math.log(ratio(b["ext"]) / ratio(a["ext"])) / math.log(1.5)
                    follows.append(f)
            summary[f"{name}/{arm}"] = {
                "pairs_both_ok": len(follows),
                "follow_rate": float(np.mean([f >= 0.5 for f in follows])) if follows else None,
                "follow_median": float(np.median(follows)) if follows else None,
                "cases": n_cases, "glb_ok": ok,
                "cd_yawmin_median": float(np.median(cds)) if cds else None,
                "cd_le_0.01": float(np.mean(cd01)) if cd01 else None,
                "cd_le_0.05": float(np.mean(cd05)) if cd05 else None,
            }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    # Per-case table for paired analysis.
    rows = []
    for (name, case, arm), r in sorted(results.items()):
        rows.append({"model": name, "case": case, "arm": arm, "status": r.get("status"),
                     "ext": r.get("ext"), "cd_yawmin": r.get("cd_yawmin"),
                     "spoken": case_info[(name, case)]["spoken"], "ref_prop": case_info[(name, case)]["ref_prop"]})
    (args.out / "per_case.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
