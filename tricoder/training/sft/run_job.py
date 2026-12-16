"""One production training job on a 4-GPU node (launched by the cluster job wrapper, not included).

The worker has staged the pinned assets. This writes the runtime config
(tricoder.training.sft.runtime_config_builder) and runs the production trainer
(tricoder.training.sft.cli --execute) under torch.distributed.run on the node's
four GPUs; the trainer publishes its checkpoints, inference export and summary
under --output-uri itself.

`--smoke` is the matrix smoke: a fresh process stops after 4 updates with a
checkpoint, validation and export; a second fresh process resumes from that
published checkpoint for update 5, then validates and exports again.

`--export-checkpoint URI` resumes one published checkpoint and stops at its
own step: no update runs, the trainer only exports and publishes its weights.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import tricoder.training.sft.runtime_config_builder as builder  # noqa: E402
from tricoder.training.sft.asset_store import _run_store  # noqa: E402
from tricoder.training.sft.config import load_experiment_config  # noqa: E402
from tricoder.training.sft.runtime_config import (  # noqa: E402
    _directory_tree_sha256,
    checkpoint_step,
)

SMOKE_SAVE, SMOKE_RESUME = 4, 5


def invocation(args, experiment, data_sha, stop, resume, index, output_uri) -> dict:
    """Run the trainer once in a fresh process; return its training summary."""
    document = builder.runtime_document(
        argparse.Namespace(
            config=args.config,
            run_id=args.run_id,
            data_root=args.data_dir / "data",
            data_root_sha256=data_sha,
            train_manifest=args.data_dir / "manifests/train.jsonl",
            validation_manifest=args.data_dir / "manifests/validation.jsonl",
            model_dir=[f"A={args.model_a}", f"B={args.model_b}"],
            inventory=[
                f"{label}={args.data_dir / f'inventory_{label}/inventory.jsonl'}"
                for label in ("qwen3vl8b", "vsft8b")
            ],
            readiness_dir=args.readiness_dir,
            source_uri=args.source_uri,
            output_dir=args.train_dir,
            output_uri=output_uri,
            resume_checkpoint_uri=resume[1] if resume else None,
            smoke_stop=stop,
            max_wall_seconds=args.max_wall_seconds,
            legacy_pixel_limits=args.legacy_pixel_limits,
            seed=args.seed,
        ),
        experiment,
    )
    runtime = args.results / f"runtime_{index}.json"
    runtime.write_text(json.dumps(document, indent=1, sort_keys=True))
    command = [
        sys.executable,
        "-X",
        "faulthandler",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={builder.WORLD_SIZE}",
        "--module",
        "tricoder.training.sft.cli",
        "--config",
        str(args.config),
        "--execute",
        "--runtime-config",
        str(runtime),
        "--run-id",
        args.run_id,
        *(["--resume-from", str(resume[0])] if resume else []),
    ]
    environment = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    with (args.results / f"trainer_{index}.log").open("w") as log:
        subprocess.run(
            command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    return json.loads(
        (args.train_dir / args.run_id / "training_summary.json").read_text()
    )


def fetch_checkpoint(args, uri: str) -> Path:
    """Download a published checkpoint under the run's local checkpoint root,
    where the trainer resumes from it."""
    target = args.train_dir / args.run_id / "checkpoints" / uri.rsplit("/", 1)[1]
    target.mkdir(parents=True)
    _run_store(
        ["getr", uri.removeprefix("store://"), str(target), "--skip_root_dir"]
    )
    if not (target / "COMPLETE.json").is_file():
        raise RuntimeError(f"checkpoint {uri} is incomplete")
    return target


def export_output_uri(checkpoint_uri: str) -> str:
    """A resumed trainer publishes below its checkpoint's tree (storage
    contract), so an export goes to <run>/<run>/: beside the run's own final
    export, one per run."""
    return checkpoint_uri.rsplit("/checkpoints/", 1)[0] + "/"


def prune_checkpoints(final_uri: str) -> list[str]:
    """Keep only a finished run's final checkpoint, run by hand once its
    evaluations are in: the 25M-token
    checkpoints exist for resumption, each ~100 GB for Full FT.
    The CLI runs as the trainer runs it: the job's LD_LIBRARY_PATH/PYTHONPATH
    break it (exit 127)."""
    parent, final = final_uri.removeprefix("store://").rsplit("/", 1)

    def directories() -> list[str]:
        listing = _run_store(["ls", parent])
        return [
            line.split()[-1] for line in listing.splitlines() if line.startswith("DIR")
        ]

    removed = sorted(name for name in directories() if name != final)
    for name in removed:
        _run_store(["rmdir", f"{parent}/{name}"])
    if directories() != [final]:
        raise RuntimeError(f"checkpoint pruning left {directories()} under {parent}")
    return removed


def smoke_status(first: dict, resumed: dict) -> str:
    finite = all(
        isinstance(summary.get("latest_validation_loss"), float)
        and math.isfinite(summary["latest_validation_loss"])
        for summary in (first, resumed)
    )
    published = all(
        summary.get("checkpoint_store_uri") and summary.get("inference_store_uri")
        for summary in (first, resumed)
    )
    steps = (first["optimizer_steps"], resumed["optimizer_steps"]) == (
        SMOKE_SAVE,
        SMOKE_RESUME,
    )
    return "passed" if finite and published and steps else "failed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--export-checkpoint", help="store:// URI of a checkpoint")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--readiness-dir", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=int, required=True)
    parser.add_argument(
        "--legacy-pixel-limits",
        action="store_true",
        help="load the processor as the 2026-10-12 six-arm runs did",
    )
    parser.add_argument(
        "--seed", type=int, help="a tracked initial seed other than the first"
    )
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    experiment = load_experiment_config(
        args.config.resolve(strict=True), project_root=args.config.resolve().parents[1]
    )
    data_sha = _directory_tree_sha256((args.data_dir / "data").resolve())
    if args.smoke:
        # The trainer publishes to immutable paths, so the first process writes
        # under first/; the resumed one owns the job prefix, which contains
        # the checkpoint it resumes from, and exports its own step-5 weights.
        first = invocation(
            args, experiment, data_sha, SMOKE_SAVE, None, 1, args.output_uri + "first/"
        )
        checkpoint = (Path(first["checkpoint_path"]), first["checkpoint_store_uri"])
        shutil.rmtree(args.train_dir / args.run_id / "inference_model")
        resumed = invocation(
            args, experiment, data_sha, SMOKE_RESUME, checkpoint, 2, args.output_uri
        )
        summary = {
            "kind": "3dcode_matrix_smoke",
            "status": smoke_status(first, resumed),
            "run_id": args.run_id,
            "first": first,
            "resumed": resumed,
        }
    elif args.export_checkpoint:
        uri = args.export_checkpoint
        step = checkpoint_step(uri)
        resume = (fetch_checkpoint(args, uri), uri)
        outcome = invocation(
            args, experiment, data_sha, step, resume, 1, export_output_uri(uri)
        )
        exported = outcome["optimizer_steps"] == step and outcome.get(
            "inference_store_uri"
        )
        summary = {
            "kind": "3dcode_checkpoint_export",
            "status": "passed" if exported else "failed",
            **outcome,
        }
    else:
        outcome = invocation(args, experiment, data_sha, None, None, 1, args.output_uri)
        summary = {"kind": "3dcode_training_run", "status": "passed", **outcome}
    (args.results / "training_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True)
    )
    print(json.dumps({k: summary[k] for k in ("kind", "status", "run_id")}))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
