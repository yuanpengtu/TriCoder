"""Generate and admit proportion-counterfactual variants of one training program.

Every Blender run is network-isolated (unshare -rn), env-scrubbed, in its own
job directory, with the official 3DCodeBench render.py / export_glb.py and
the sandbox argument lists (Cycles, 64 samples, 512 px; 900 s render, 180 s export).

Variants of a program P with measured proportions p0 = (W, D, H):
  orig   P unchanged (its render must match the training row's images)
  id     P + tail(p0): the tail must be a no-op
  cf<k>  P + tail(p0 * s, renormalised), s per axis log-uniform in [0.67, 1.5]
Admission: render OK, export OK, GLB proportions within TOL of the tail's
numbers; id renders must match orig renders; cf renders must differ.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
from testtime3d.tail import fmt, proportions, TAIL_V1, with_tail  # noqa: E402

from testtime3d.paths import BLENDER  # noqa: E402,F811
TOOLS = EVALUATOR / "core"
MEASURE = Path(__file__).resolve().parent / "measure_bl.py"
TOL = 0.01
S_RANGE = (math.log(0.67), math.log(1.5))
S_MIN_ABS = math.log(1.15)  # a scaled axis changes by at least 15%


def blender(job: Path, tool: Path, args: list[str], budget: int, threads: int) -> dict:
    job.mkdir(parents=True, exist_ok=True)
    cmd = [
        "unshare", "-rn",
        "/usr/bin/env", "-i", "PATH=/usr/bin:/bin", f"HOME={job}", f"TMPDIR={job}",
        "timeout", "-k", "10", str(budget),
        str(BLENDER), "--background", "--factory-startup", "-noaudio",
        "-t", str(threads), "--python", str(tool), "--", *args,
    ]
    t0 = time.time()
    with (job / f"{tool.stem}.log").open("wb") as log:
        code = subprocess.run(cmd, cwd=job, stdout=log, stderr=subprocess.STDOUT).returncode
    return {"exit": code, "wall_s": round(time.time() - t0, 1)}


def read_json(path: Path, fallback: dict) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return fallback


def glb_proportions(glb: Path):
    import trimesh

    scene = trimesh.load(str(glb), force="scene")
    lo, hi = scene.bounds
    gx, gy, gz = hi - lo
    ext = (gx, gz, gy)  # glTF is Y-up: Blender (X, Y, Z) = glTF (X, -Z, Y)
    m = max(ext)
    return [e / m for e in ext], [float(e) for e in ext]


def run_variant(job: Path, program: str, threads: int, export: bool = True) -> dict:
    job = job.resolve()
    job.mkdir(parents=True, exist_ok=True)
    (job / "program.py").write_text(program)
    (job / "renders").mkdir(exist_ok=True)
    (job / "glb").mkdir(exist_ok=True)
    out = {}
    r = blender(job, TOOLS / "render.py", [
        "--blender-render", "--script", str(job / "program.py"),
        "--output-dir", str(job / "renders"),
        "--samples", "64", "--resolution", "512", "--engine", "CYCLES",
    ], 900, threads)
    out["render"] = {**r, **read_json(job / "renders/render_log.json", {"status": "ERR_NOLOG"})}
    if export:
        e = blender(job, TOOLS / "export_glb.py", [
            "--blender-export", "--script", str(job / "program.py"),
            "--out-glb", str(job / "glb/program.glb"),
            "--log-path", str(job / "glb/export_log.json"),
        ], 180, threads)
        out["export"] = {**e, **read_json(job / "glb/export_log.json", {"status": "ERR_NOLOG"})}
        glb = job / "glb/program.glb"
        if glb.is_file():
            try:
                out["glb_prop"], out["glb_ext"] = glb_proportions(glb)
            except Exception as error:  # noqa: BLE001
                out["glb_error"] = repr(error)[:300]
    return out


def images(job: Path):
    from PIL import Image

    views = ["Image_005.png", "Image_015.png", "Image_025.png", "Image_035.png"]
    paths = [job / "renders" / v for v in views]
    if not all(p.is_file() for p in paths):
        return None
    return [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255 for p in paths]


def image_diff(a, b) -> float | None:
    if a is None or b is None:
        return None
    return float(np.mean([np.abs(x - y).mean() for x, y in zip(a, b)]))


def sample_scales(rng: random.Random):
    k = rng.choice((1, 1, 2, 3))
    axes = rng.sample(range(3), k)
    s = [1.0, 1.0, 1.0]
    for a in axes:
        while True:
            v = rng.uniform(*S_RANGE)
            if abs(v) >= S_MIN_ABS:
                break
        s[a] = math.exp(v)
    return s


def prop_error(got, want) -> float:
    return max(abs(g - w) / max(w, 1e-6) for g, w in zip(got, want))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--row", type=Path, required=True, help="one img3d_programs.jsonl row as JSON")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--k", type=int, default=2, help="counterfactual variants")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tail-version", default="v1")
    args = p.parse_args()
    row = json.loads(args.row.read_text())
    template = {"v1": TAIL_V1}[args.tail_version]
    case = args.out.resolve()
    case.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{args.seed}:{row['factory_id']}")
    report = {"factory_id": row["factory_id"], "group": row["group"], "tail": args.tail_version}

    (case / "measure").mkdir(exist_ok=True)
    (case / "measure/program.py").write_text(row["program"])
    m = blender(case / "measure", MEASURE, [str(case / "measure/program.py"),
                                             str(case / "measure/bbox.json")], 900, args.threads)
    meas = {**m, **read_json(case / "measure/bbox.json", {"status": "ERR_NOLOG"})}
    report["measure"] = meas
    if meas.get("status") != "OK":
        (case / "report.json").write_text(json.dumps(report, indent=1))
        return 0
    p0 = proportions(meas["ext"])
    report["p0"] = p0

    variants = {"orig": (row["program"], None), "id": (with_tail(row["program"], *p0, template), p0)}
    for k in range(args.k):
        s = sample_scales(rng)
        raw = [a * b for a, b in zip(p0, s)]
        target = proportions(raw)
        variants[f"cf{k}"] = (with_tail(row["program"], *target, template), target, s)
    report["variants"] = {}
    for name, spec in variants.items():
        res = run_variant(case / name, spec[0], args.threads)
        if spec[1] is not None:
            res["target"] = list(spec[1])
            if "glb_prop" in res:
                res["prop_err"] = prop_error(res["glb_prop"], spec[1])
        if len(spec) > 2:
            res["scale"] = spec[2]
        report["variants"][name] = res
    ref = images(case / "orig")
    for name in report["variants"]:
        if name != "orig":
            report["variants"][name]["img_diff_vs_orig"] = image_diff(ref, images(case / name))
    if "glb_prop" in report["variants"]["orig"]:
        report["orig_glb_vs_p0"] = prop_error(report["variants"]["orig"]["glb_prop"], p0)
    (case / "report.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
