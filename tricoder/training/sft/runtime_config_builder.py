"""Write the production trainer's runtime config on a 4-GPU node.

The eval/trial worker has already materialized the pinned assets (both model
snapshots, the training data with its extracted views, the readiness reports).
This builds the strict document tricoder/training/sft/runtime_config.py
reads, using the frozen experiment values and the LR-trial optimizer settings:
8 sequences per update, AdamW (0.9, 0.999, 1e-8, wd 0.01), clip 1.0, cosine,
FP32 masters (runner), context 34,816. The cosine horizon is each run's expected
updates to the 100M-token target (from its inventory and mixture) plus 3%.
`--smoke-stop N` makes a bounded matrix smoke.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from tricoder.data.schema import Task  # noqa: E402
from tricoder.training.sft.config import load_experiment_config  # noqa: E402
from tricoder.training.sft.launch import _READINESS_FIELDS  # noqa: E402
from tricoder.training.sft.runtime_config import _directory_tree_sha256  # noqa: E402

WORLD_SIZE = 4  # one gpu4 node
MICROBATCH, ACCUMULATION = 1, 2  # 4 x 1 x 2 = the frozen 8 sequences per update
LORA = {"lora_rank": 64, "lora_alpha": 64.0, "lora_dropout": 0.0}
SETTING_MODEL = {"A": "A", "B": "B", "C": "B"}  # C starts from B's checkpoint
INVENTORY = {"A": "qwen3vl8b", "B": "vsft8b", "C": "vsft8b"}
TASK_WEIGHTS = {
    "3d": {Task.TEXT_TO_3D: 1.0, Task.IMAGE_TO_3D: 1.0},  # text_to_image_3d_mix 0.5
    "vinci_2d": {Task.TWO_D_DIRECT: 1.0},  # direct-only replay
}
GROUP = {
    Task.TEXT_TO_3D: "3d",
    Task.IMAGE_TO_3D: "3d",
    Task.TWO_D_DIRECT: "vinci_2d",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def task_weights(mixture) -> dict[Task, float]:
    return {
        task: weight
        for group, weights in TASK_WEIGHTS.items()
        if mixture[group] > 0
        for task, weight in weights.items()
    }


def expected_update_tokens(inventory: Path, mixture) -> float:
    """Mean global tokens per update under the dataset's draw weights."""
    supervised: dict[Task, list[int]] = {}
    total: dict[Task, list[int]] = {}
    for line in inventory.open():
        row = json.loads(line)
        if row["split"] != "train":
            continue
        task, counts = Task(row["task"]), row["token_counts"]
        if mixture[GROUP[task]] <= 0:
            continue
        supervised.setdefault(task, []).append(counts["supervised_output"])
        total.setdefault(task, []).append(
            counts["input_text"] + counts["visual"] + counts["output_text"]
        )
    weights = task_weights(mixture)
    draw = {}
    for task in supervised:  # as dataset._compute_task_draw_weights
        group = GROUP[task]
        group_weight = sum(w for t, w in weights.items() if GROUP[t] == group)
        share = mixture[group] * weights[task] / group_weight
        draw[task] = share / (sum(supervised[task]) / len(supervised[task]))
    norm = sum(draw.values())
    per_row = sum(
        draw[task] / norm * sum(total[task]) / len(total[task]) for task in draw
    )
    return WORLD_SIZE * MICROBATCH * ACCUMULATION * per_row


def seed_of(args, common) -> int:
    """The run's seed: the first tracked initial seed unless args.seed names
    another tracked one."""
    seed = getattr(args, "seed", None)
    if seed is None:
        return common["initial_seeds"][0]
    if seed not in common["initial_seeds"]:
        raise ValueError("seed is not in the tracked initial seed set")
    return seed


def runtime_document(args, experiment) -> dict:
    common = experiment.raw["common"]
    budget = common["new_total_token_budget_per_run"]
    context = common["context_length_final"]
    runs_by_id = {run.run_id: run for run in experiment.runs}
    this_run = runs_by_id[args.run_id]
    models = dict(item.split("=", 1) for item in args.model_dir)
    inventories = dict(item.split("=", 1) for item in args.inventory)
    model_sha = {
        key: _directory_tree_sha256(Path(path)) for key, path in models.items()
    }
    fingerprints = {
        label: json.loads(Path(path).open().readline())["preprocessing_fingerprint"]
        for label, path in inventories.items()
    }
    update_tokens = expected_update_tokens(
        Path(inventories[INVENTORY[this_run.setting_id]]), this_run.mixture
    )
    steps = math.ceil(1.03 * budget / update_tokens)
    readiness = {
        field: {
            "path": str(args.readiness_dir / f"{field}.json"),
            "sha256": sha256(args.readiness_dir / f"{field}.json"),
            "status": "passed",
        }
        for field in sorted(_READINESS_FIELDS)
    }
    runs = []
    for run in experiment.runs:
        model = SETTING_MODEL[run.setting_id]
        label = INVENTORY[run.setting_id]
        runs.append(
            {
                "run_id": run.run_id,
                "model_id": run.model,
                "model_revision": run.model_revision,
                "processor_revision": run.processor_revision,
                "model_path": models[model],
                "model_files_sha256": model_sha[model],
                "processor_path": models[model],
                "processor_files_sha256": model_sha[model],
                "processor_inventory": {
                    "path": inventories[label],
                    "sha256": sha256(Path(inventories[label])),
                },
                "preprocessing_fingerprint": fingerprints[label],
                "method": run.method,
                "seed": seed_of(args, common),
                "learning_rate": run.learning_rate,
                "mixture": dict(run.mixture),
                "task_weights": {
                    task.value: weight
                    for task, weight in task_weights(run.mixture).items()
                },
                **(
                    LORA
                    if run.method == "lora"
                    else dict.fromkeys(("lora_rank", "lora_alpha", "lora_dropout"))
                ),
            }
        )
    files = [
        ("train", args.train_manifest),
        ("validation", args.validation_manifest),
        *((f"inventory_{label}", Path(path)) for label, path in inventories.items()),
        *(
            (f"readiness_{field}", args.readiness_dir / f"{field}.json")
            for field in sorted(_READINESS_FIELDS)
        ),
    ]
    inputs = [
        {
            "source_uri": f"{args.source_uri}{name}",
            "target_path": str(path),
            "kind": "file",
            "sha256": sha256(path),
        }
        for name, path in files
    ]
    inputs += [
        {
            "source_uri": f"{args.source_uri}model_{key}",
            "target_path": path,
            "kind": "directory",
            "sha256": model_sha[key],
        }
        for key, path in models.items()
    ]
    inputs.append(
        {
            "source_uri": f"{args.source_uri}data",
            "target_path": str(args.data_root),
            "kind": "directory",
            "sha256": args.data_root_sha256,
        }
    )
    return {
        "schema_version": 1,
        "experiment_config_sha256": sha256(args.config),
        "execution": {
            "destination": "remote_gpu4",
            "resource_class": "gpu4",
            "world_size": WORLD_SIZE,
            "max_wall_seconds": args.max_wall_seconds,
        },
        "readiness": readiness,
        "data": {
            "root": str(args.data_root),
            "train_manifest": {
                "path": str(args.train_manifest),
                "sha256": sha256(args.train_manifest),
            },
            "validation_manifest": {
                "path": str(args.validation_manifest),
                "sha256": sha256(args.validation_manifest),
            },
        },
        "model_runtime": {"attention_implementation": "sdpa"},
        "processor": {
            "context_length": context,
            "max_image_count": 4,
            "max_image_tokens": common["image_token_limit"],
            # A rerun of a 2026-10-12 arm loads the processor as that arm did.
            **(
                {"explicit_pixel_limits": False}
                if getattr(args, "legacy_pixel_limits", False)
                else {}
            ),
        },
        "optimization": {
            "precision": "bf16",
            "sharding": "fsdp_full_shard",
            "gradient_checkpointing": True,
            "per_device_microbatch": MICROBATCH,
            "gradient_accumulation_steps": ACCUMULATION,
            "target_total_tokens": budget,
            "max_update_total_tokens": WORLD_SIZE * MICROBATCH * ACCUMULATION * context,
            "max_grad_norm": 1.0,
            "weight_decay": 0.01,
            "optimizer_name": "adamw_torch",
            "beta1": 0.9,
            "beta2": 0.999,
            "epsilon": 1e-8,
            "warmup_steps": round(0.03 * steps),
            "total_optimizer_steps": steps,
            "scheduler": "cosine",
            # Each checkpoint holds FP32 masters + AdamW state (~96 GB for Full
            # FT): a resumable checkpoint and validation every 25M tokens.
            "checkpoint_every_tokens": 25_000_000,
            "fast_validation_every_tokens": 25_000_000,
            # Rendered validation runs after training.
            "rendered_validation_every_tokens": budget,
        },
        "validation": {"fast_max_total_tokens": 2_000_000},  # as the LR trials
        "seed": seed_of(args, common),
        "output_dir": str(args.output_dir),
        "storage": {
            "inputs": inputs,
            "output_uri": args.output_uri,
            "resume_checkpoint_uri": args.resume_checkpoint_uri,
        },
        "runs": runs,
        "smoke": ({"stop_after_updates": args.smoke_stop} if args.smoke_stop else None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--data-root-sha256", required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument(
        "--model-dir", action="append", required=True, help="A=DIR, B=DIR"
    )
    parser.add_argument(
        "--inventory", action="append", required=True, help="LABEL=FILE"
    )
    parser.add_argument("--readiness-dir", type=Path, required=True)
    parser.add_argument(
        "--source-uri", required=True, help="store://.../ for provenance"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--resume-checkpoint-uri")
    parser.add_argument("--smoke-stop", type=int)
    parser.add_argument("--max-wall-seconds", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    experiment = load_experiment_config(
        args.config.resolve(strict=True), project_root=args.config.resolve().parents[1]
    )
    document = runtime_document(args, experiment)
    args.out.write_text(json.dumps(document, indent=1, sort_keys=True))
    print(json.dumps({"run_id": args.run_id, **document["optimization"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
