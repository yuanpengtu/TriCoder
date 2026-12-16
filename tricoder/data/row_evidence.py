"""Row evidence: run every retained train/validation 3D target in sandbox.

Each active train/validation row of the split proposal (both target variants,
`code` and `code_geo`) executes once under the official 3DCodeBench render
tool in sandbox (tricoder.sandbox.blender, render only). A row whose
program executes and renders all four views gets a `ThreeDRowEvidence` record
(training/manifest.py contract): target hash, the four render hashes, the
isolation profile built from blender_sandbox.CONTROLS, and the control attestation
from the limits the sandbox supervisor reports it applied. Every row, evidenced or
not, is logged in status.jsonl; rows without evidence leave the manifest.

The executed (and supervised) program is `target_program(code)`.

Resumable: the last status line per sample counts. A sample reruns when it is
INFRA_ERROR (a sandbox service fault) or was recorded for a different target hash.
Renders are kept in per-shard tars for audit.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import sys
import tarfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tricoder.training.sft.manifest import (  # noqa: E402
    ApprovedIsolationProfile,
    ControlAttestation,
    IsolationControls,
    ThreeDRowEvidence,
)
from tricoder.sandbox import blender as blender_sandbox  # noqa: E402
from tricoder.sandbox.errors import RenderInfrastructureError  # noqa: E402

SOURCE_REVISION = "0db485b63a2991231f0fad6c6e0dc01bcbbced1e"  # YipengGao/3DCode
PARQUET_SHA256 = "f5655cebf10ca5646dd2a24ef12fb9200eaa64ccdd88d6ce9626d3c773a3df28"
ASSIGNMENTS_SHA256 = "ae023412ecfd50d6741a9f92bc85c89364056659a634f555d0053f7f03ceb176"
SHARD_ROWS = 500


def target_program(code: str) -> str:
    """A Parquet target without its leading blank lines.

    192 code_geo targets start with a newline, which Qwen's tokenizer merges
    with the chat template's "assistant\\n": the prompt would then not be an
    exact token prefix of the training sequence, which training/processor.py
    rejects. Leading blank lines are inert in Python.
    """
    return code.lstrip("\n")


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def latest_status(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["sample_id"]: row for row in map(json.loads, path.open())}


def profile() -> ApprovedIsolationProfile:
    supervisor = hashlib.sha256(blender_sandbox.SUPERVISOR.encode()).hexdigest()
    return ApprovedIsolationProfile.create(
        "sandbox_blender501_squashfs_unit",
        f"runtime-{blender_sandbox.RUNTIME_SHA256[:16]}-supervisor-{supervisor[:16]}",
        IsolationControls(**blender_sandbox.CONTROLS),
    )


def evidence(pinned, sample_id: str, program: str, result: dict) -> dict:
    controls = result["controls"]
    attestation = ControlAttestation.for_profile(
        pinned,
        network_access_effective=controls["network_access"],
        credential_access_effective=controls["credential_access"],
        wall_time_limit_seconds_effective=controls["wall_time_seconds"],
        cpu_time_limit_seconds_effective=controls["cpu_time_seconds"],
        memory_limit_bytes_effective=controls["memory_bytes"],
        process_count_limit_effective=controls["max_processes"],
        output_bytes_limit_effective=controls["max_output_bytes"],
    )
    return ThreeDRowEvidence.create(
        sample_id=sample_id,
        source_revision=SOURCE_REVISION,
        target_sha256=text_sha256(program),
        reference_render_sha256s=[
            hashlib.sha256(result["views"][view]).hexdigest()
            for view in blender_sandbox.VIEWS
        ],
        evidence_kind="isolated_execution_alignment",
        execution_environment_revision="blender-5.0.1-sandbox-"
        + blender_sandbox.RUNTIME_SHA256,
        profile=pinned,
        attestation=attestation,
    ).to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--evaluator-root", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("code", "code_geo"),
        default=["code", "code_geo"],
    )
    args = parser.parse_args()
    import pyarrow.parquet as parquet

    for path, pin in (
        (args.parquet, PARQUET_SHA256),
        (args.assignments, ASSIGNMENTS_SHA256),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError(f"{path} differs from its pin")
    retained = {
        row["source_record_id"]: row["split"]
        for row in map(json.loads, args.assignments.open())
        if row["status"] == "active" and row["split"] in ("train", "validation")
    }
    table = parquet.read_table(args.parquet, columns=["factory", "code", "code_geo"])
    todo = [
        (f"3dcode:{row['factory']}:{variant}", row[variant])
        for row in table.to_pylist()
        if row["factory"] in retained
        for variant in args.variants
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # One writer per output directory: concurrent runs duplicate executions and
    # reuse render shard indices (a second writer truncates the first's tars).
    lock = (args.output_dir / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another evidence run holds {args.output_dir / '.lock'}")
    status_path = args.output_dir / "status.jsonl"
    latest = latest_status(status_path)

    def done(sample_id: str, code: str) -> bool:
        row = latest.get(sample_id)
        if row is None or row["status"] == "INFRA_ERROR":
            return False
        # Lines written before target_sha256 was recorded ran the raw code.
        executed = row.get("target_sha256", text_sha256(code))
        return executed == text_sha256(target_program(code))

    total = len(todo)
    todo = [item for item in todo if not done(*item)][: args.limit or None]
    pinned = profile()
    (args.output_dir / "isolation_profile.json").write_text(
        json.dumps(pinned.to_dict(), indent=1)
    )
    tools = blender_sandbox.load_tools(args.evaluator_root)
    lock = threading.Lock()
    shard = {
        "index": len(list(args.output_dir.glob("renders-*.tar"))),
        "rows": 0,
        "tar": None,
    }

    def keep(sample_id, views):
        with lock:
            if shard["tar"] is None or shard["rows"] >= SHARD_ROWS:
                if shard["tar"] is not None:
                    shard["tar"].close()
                path = args.output_dir / f"renders-{shard['index']:05d}.tar"
                shard.update(
                    index=shard["index"] + 1, rows=0, tar=tarfile.open(path, "w")
                )
            for view, data in views.items():
                entry = tarfile.TarInfo(f"{sample_id.replace(':', '/')}/{view}")
                entry.size = len(data)
                shard["tar"].addfile(entry, io.BytesIO(data))
            # On disk before the status line, so an interrupted run loses no
            # renders of rows it marks done (an unclosed tar stays readable).
            shard["tar"].fileobj.flush()
            shard["rows"] += 1

    def run(item):
        sample_id, program = item[0], target_program(item[1])
        try:
            result = blender_sandbox.execute(args.cli, program, tools, export=False)
        except (RenderInfrastructureError, ValueError) as error:
            record, row = (
                None,
                {
                    "sample_id": sample_id,
                    "status": "INFRA_ERROR",
                    "error": f"{type(error).__name__}: {error}"[:500],
                },
            )
        else:
            log = result["render"]["log"]
            ok = log.get("status") == "OK" and len(result["views"]) == len(
                blender_sandbox.VIEWS
            )
            record = evidence(pinned, sample_id, program, result) if ok else None
            row = {
                "sample_id": sample_id,
                "status": log.get("status"),
                "error": (log.get("error") or "").strip().splitlines()[-1:],
                "latency_s": log.get("latency_s"),
                "memory_peak": result["render"].get("memory_peak"),
                "oom_kill": result["render"].get("oom_kill"),
            }
            if ok:
                keep(sample_id, result["views"])
        row["target_sha256"] = text_sha256(program)
        with lock:
            if record is not None:
                with (args.output_dir / "evidence.jsonl").open("a") as stream:
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
            with status_path.open("a") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")

    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(run, todo))
    if shard["tar"] is not None:
        shard["tar"].close()
    final = latest_status(status_path)
    summary = {
        "retained_programs": total,
        "recorded": len(final),
        "status": dict(Counter(row["status"] for row in final.values())),
        "profile_sha256": pinned.sha256,
        "parquet_sha256": PARQUET_SHA256,
        "assignments_sha256": ASSIGNMENTS_SHA256,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
