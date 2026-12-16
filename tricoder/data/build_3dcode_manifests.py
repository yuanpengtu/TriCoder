"""Build the 3DCode text-to-3D / image-to-3D train/validation manifests.

Every active train/validation row of the split proposal whose target executed
in the row-evidence run (tricoder/data/row_evidence.py) becomes one
record per task, in the official 3DCodeBench single-shot format, so training
inputs match tricoder/eval/threedcb.py:

    text_to_3d   system  prompts/text_to_3d_system_prompt.txt
                 user    caption_object (the caption-style analogue of the
                         benchmark's prompt_description.txt)
    image_to_3d  system  prompts/image_to_3d_system_prompt.txt
                 user    core/inputs.IMAGE_TASK_USER_TEXT + the target's four
                         official views from the evidence run
    assistant    the executed target_program (leading blank lines dropped, else
                 unchanged; the official format has no fences)

The target variant defaults to `code_geo`: like it, 201 of 212 benchmark
references carry no materials, while `code` adds them in 12,954 of 12,963 rows.
Each row carries a ThreeDRowEvidence re-keyed to its own sample_id from the
execution of its exact target. Targets without evidence (failed, timed out,
OOM) are excluded and counted. Images resolve under the dataset root once the
evidence render tars are extracted into `3dcode_sandbox_renders/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tricoder.data.row_evidence import (  # noqa: E402
    ASSIGNMENTS_SHA256,
    latest_status,
    PARQUET_SHA256,
    profile,
    SOURCE_REVISION,
    target_program,
    text_sha256,
)
from tricoder.data.audit import IMAGE_SHA256_PREFIX  # noqa: E402
from tricoder.data.schema import (  # noqa: E402
    Message,
    MessageRole,
    NormalizedExample,
    sample_identifier,
    Split,
    Task,
)
from tricoder.training.sft.manifest import (  # noqa: E402
    ThreeDRowEvidence,
    TrainingManifestEntry,
    validate_three_d_row_evidence,
)
from tricoder.sandbox import blender as blender_sandbox  # noqa: E402

SOURCE = "hf://datasets/YipengGao/3DCode"
# Evidence tar members are 3dcode/<factory>/<variant>/<view>.
RENDER_DIR = "3dcode_sandbox_renders/3dcode"
SPLITS = ("train", "validation")


def entries(row, assignment, evidence, prompts, variant, pinned):
    """The text-to-3D and image-to-3D entries of one executed target."""
    factory, target = row["factory"], target_program(row[variant])
    views = tuple(f"{RENDER_DIR}/{factory}/{variant}/{v}" for v in blender_sandbox.VIEWS)
    users = {
        Task.TEXT_TO_3D: Message(MessageRole.USER, row["caption_object"].strip()),
        Task.IMAGE_TO_3D: Message(MessageRole.USER, prompts["image_user"], views),
    }
    for task, user in users.items():
        sample_id = sample_identifier(SOURCE, SOURCE_REVISION, factory, task, variant)
        record = NormalizedExample(
            sample_id=sample_id,
            source=SOURCE,
            source_revision=SOURCE_REVISION,
            source_record_id=factory,
            task=task,
            split=Split(assignment["split"]),
            messages=(
                Message(MessageRole.SYSTEM, prompts[task]),
                user,
                Message(MessageRole.ASSISTANT, target),
            ),
            target_code=target,
            target_language="python",
            group_id=assignment["lineage_group"],
            factory_id=factory,
            content_hashes={
                IMAGE_SHA256_PREFIX + path: digest
                for path, digest in zip(
                    user.image_paths, evidence.reference_render_sha256s
                )
            },
            target_variant=variant,
        )
        bound = ThreeDRowEvidence.create(
            sample_id=sample_id,
            source_revision=evidence.source_revision,
            target_sha256=evidence.target_sha256,
            reference_render_sha256s=evidence.reference_render_sha256s,
            evidence_kind=evidence.evidence_kind,
            execution_environment_revision=evidence.execution_environment_revision,
            profile=pinned,
            attestation=evidence.control_attestation,
        )
        entry = TrainingManifestEntry(record, evidence.reference_render_sha256s, bound)
        validate_three_d_row_evidence(
            record,
            entry.reference_render_sha256s,
            bound,
            approved_profile=pinned,
            expected_profile_sha256=pinned.sha256,
        )
        yield entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--evaluator-root", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("code_geo", "code"), default="code_geo")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--infra-as-excluded",
        action="store_true",
        help="exclude targets whose retried sandbox runs never returned (counted)",
    )
    args = parser.parse_args()
    import pyarrow.parquet as parquet

    for path, pin in (
        (args.parquet, PARQUET_SHA256),
        (args.assignments, ASSIGNMENTS_SHA256),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError(f"{path} differs from its pin")
    pinned = profile()
    statuses = latest_status(args.evidence_dir / "status.jsonl")
    ledger = {}
    for line in (args.evidence_dir / "evidence.jsonl").open():
        evidence = ThreeDRowEvidence.from_dict(json.loads(line))
        if evidence.isolation_profile_sha256 != pinned.sha256:
            raise ValueError(f"{evidence.sample_id}: evidence from another profile")
        ledger[evidence.sample_id] = evidence
    sys.path.insert(0, str(args.evaluator_root))
    from core import inputs

    prompts = {
        task: (
            args.evaluator_root / f"prompts/{task.value}_system_prompt.txt"
        ).read_text()
        for task in (Task.TEXT_TO_3D, Task.IMAGE_TO_3D)
    }
    prompts["image_user"] = inputs.IMAGE_TASK_USER_TEXT
    assignments = {
        row["source_record_id"]: row
        for row in map(json.loads, args.assignments.open())
        if row["status"] == "active" and row["split"] in SPLITS
    }
    columns = ["factory", "caption_object", args.variant]
    retained = [
        row
        for row in parquet.read_table(args.parquet, columns=columns).to_pylist()
        if row["factory"] in assignments
    ]
    key = lambda row: f"3dcode:{row['factory']}:{args.variant}"  # noqa: E731

    def status(row) -> str:
        """Row-evidence status of this exact target; UNEXECUTED if none is final."""
        latest = statuses.get(key(row))
        code = row[args.variant]
        # Lines written before target_sha256 was recorded ran the raw code.
        if latest is None or latest.get("target_sha256", text_sha256(code)) != (
            text_sha256(target_program(code))
        ):
            return "UNEXECUTED"
        return latest["status"]

    pending = (
        ("UNEXECUTED",) if args.infra_as_excluded else ("UNEXECUTED", "INFRA_ERROR")
    )
    unexecuted = [key(row) for row in retained if status(row) in pending]
    if unexecuted:
        raise ValueError(
            f"Row evidence has no final execution of {len(unexecuted)} retained "
            f"targets, e.g. {unexecuted[:3]}"
        )
    args.output_dir.mkdir(parents=True)
    counts, excluded = Counter(), {}
    lines = {split: [] for split in SPLITS}
    for row in retained:
        assignment = assignments[row["factory"]]
        if status(row) != "OK":
            group = f"{assignment['split']}/{status(row)}"
            excluded.setdefault(group, []).append(key(row))
            continue
        evidence = ledger[key(row)]  # the last line: the latest OK execution
        for entry in entries(row, assignment, evidence, prompts, args.variant, pinned):
            lines[assignment["split"]].append(
                (entry.record.sample_id, json.dumps(entry.to_dict(), sort_keys=True))
            )
            counts[f"{assignment['split']}/{entry.record.task.value}"] += 1
    # sample_id order (SHA-256 identities) interleaves families and tasks, so a
    # validation prefix (the trainer's fast-validation subset) is a fixed random draw.
    for split in SPLITS:
        with (args.output_dir / f"{split}.jsonl").open("w") as stream:
            stream.writelines(line + "\n" for _, line in sorted(lines[split]))

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    summary = {
        "variant": args.variant,
        "rows": dict(sorted(counts.items())),
        "excluded_targets": {k: len(v) for k, v in sorted(excluded.items())},
        "manifest_sha256": {
            split: digest(args.output_dir / f"{split}.jsonl") for split in SPLITS
        },
        "system_prompt_sha256": {
            task.value: hashlib.sha256(prompts[task].encode()).hexdigest()
            for task in (Task.TEXT_TO_3D, Task.IMAGE_TO_3D)
        },
        "isolation_profile_sha256": pinned.sha256,
        "evidence_sha256": digest(args.evidence_dir / "evidence.jsonl"),
        "parquet_sha256": PARQUET_SHA256,
        "assignments_sha256": ASSIGNMENTS_SHA256,
        "excluded": dict(sorted(excluded.items())),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("variant", "rows", "excluded_targets")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
