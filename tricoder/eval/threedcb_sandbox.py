"""Run 3DCodeBench programs through sandbox and write the official results tree.

Each `<instance>.py` (benchmark references from `--benchmark-root`, or model
generations from `--programs-dir`) is executed by the official render/export
tools in sandbox (tricoder.sandbox.blender). The output mirrors the
official layout, so the official metric scripts read it unchanged:

    <out>/<instance>/<instance>.py
    <out>/<instance>/renders/Image_0{05,15,25,35}.png, render_log.json
    <out>/<instance>/glb/<instance>.glb, export_log.json
    <out>/<instance>/sandbox.json          unit wall time, memory peak, OOM, overrun

A service fault that survives the retries is written as `sandbox_error.txt` and
counted as INFRA_ERROR (rerun it); it is never scored as a model failure.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tricoder.sandbox import blender as blender_sandbox  # noqa: E402
from tricoder.sandbox.errors import RenderInfrastructureError  # noqa: E402


def programs(args) -> dict[str, str]:
    if args.benchmark_root:
        paths = {
            d.name: d / f"{d.name}.py"
            for d in args.benchmark_root.iterdir()
            if d.is_dir()
        }
    else:
        paths = {p.stem: p for p in args.programs_dir.glob("*.py")}
    if args.instances:
        paths = {name: paths[name] for name in args.instances}
    return {name: path.read_text() for name, path in sorted(paths.items())}


def run_one(args, tools, name: str, program: str) -> dict:
    directory = args.output_dir / name
    (directory / "renders").mkdir(parents=True)
    (directory / "glb").mkdir()
    (directory / f"{name}.py").write_text(program)
    try:
        if getattr(args, "local_blender", None):
            result = blender_sandbox.execute_local(args.local_blender, program, tools)
        else:
            result = blender_sandbox.execute(args.cli, program, tools)
    except (RenderInfrastructureError, ValueError) as error:
        (directory / "sandbox_error.txt").write_text(f"{type(error).__name__}: {error}\n")
        return {"instance": name, "render": "INFRA_ERROR", "export": "INFRA_ERROR"}
    render, export = result["render"], result["export"]
    (directory / "renders/render_log.json").write_text(
        json.dumps(render["log"], indent=2)
    )
    (directory / "glb/export_log.json").write_text(json.dumps(export["log"], indent=2))
    for view, data in result["views"].items():
        (directory / "renders" / view).write_bytes(data)
    if result["glb"] is not None:
        (directory / "glb" / f"{name}.glb").write_bytes(result["glb"])
    stats = {
        step: {
            key: value[key]
            for key in ("exit_code", "wall_s", "memory_peak", "oom_kill")
        }
        for step, value in (("render", render), ("export", export))
    }
    stats["render"]["official_overrun"] = render["official_overrun"]
    stats["runner"] = render.get("runner", "sandbox")
    (directory / "sandbox.json").write_text(json.dumps(stats, indent=2))
    return {
        "instance": name,
        "render": render["log"].get("status"),
        "export": export["log"].get("status"),
        "render_latency_s": render["log"].get("latency_s"),
        "export_latency_s": export["log"].get("latency_s"),
        "official_overrun": render["official_overrun"],
        "oom_kill": render["oom_kill"] or export["oom_kill"],
        "render_memory_peak": render["memory_peak"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--evaluator-root", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--benchmark-root", type=Path)
    source.add_argument("--programs-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--instances", nargs="*")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument(
        "--local-blender",
        type=Path,
        help="references only: run on this host with the extracted runtime tree",
    )
    args = parser.parse_args()
    if args.local_blender and not args.benchmark_root:
        raise ValueError("generated programs run only in sandbox")
    if args.output_dir.exists():
        raise ValueError("fresh output directory required")
    tools = blender_sandbox.load_tools(args.evaluator_root)
    todo = programs(args)
    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(lambda item: run_one(args, tools, *item), todo.items()))
    latencies = [r["render_latency_s"] for r in rows if r.get("render_latency_s")]
    summary = {
        "instances": len(rows),
        "render_status": dict(Counter(r["render"] for r in rows)),
        "export_status": dict(Counter(r["export"] for r in rows)),
        "render_latency_s": {
            "median": statistics.median(latencies) if latencies else None,
            "max": max(latencies, default=None),
        },
        "official_overrun": sorted(
            r["instance"] for r in rows if r.get("official_overrun")
        ),
        "oom_kill": sorted(r["instance"] for r in rows if r.get("oom_kill")),
        "infra_error": sorted(
            r["instance"] for r in rows if r["render"] == "INFRA_ERROR"
        ),
        "rows": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
