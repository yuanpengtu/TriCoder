"""Side-effect-free validation for cluster training on 4-GPU (gpu4, preferred) or 2-GPU (gpu2) hosts."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from tricoder.training.sft.asset_store import parse_storage_config
from tricoder.training.sft.config import (
    load_experiment_config,
    validate_remote_execution_policy,
    validate_remote_hardware_policy,
)


_RUN_IDS = {"A-full", "A-lora", "B-full", "B-lora", "C-full", "C-lora"}
_READINESS_FIELDS = {
    "source_approval_sha256",
    "split_audit_sha256",
    "processor_inventory_sha256",
    "scorer_parity_sha256",
    "untrained_baselines_sha256",
    "lr_selection_sha256",
    "model_compatibility_sha256",
    "remote_gpu_pilot_sha256",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


class TrainingLaunchError(ValueError):
    """The external runtime config is not ready for a GPU cluster submission."""


@dataclass(frozen=True)
class TrainingLaunchContract:
    run_id: str
    world_size: int
    resource_class: str
    max_wall_seconds: int
    output_dir: Path
    output_uri: str


def _object(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TrainingLaunchError(f"{name} must be a string-keyed object")
    return value


def _read_json(path: Path, name: str) -> object:
    if path.is_symlink() or not path.is_file():
        raise TrainingLaunchError(f"{name} must be a regular non-symlink file")

    def reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise TrainingLaunchError(f"{name} contains duplicate key {key!r}")
            result[key] = value
        return result

    try:
        return json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise TrainingLaunchError(f"cannot read {name}") from error


def _parse_training_launch_contract(
    runtime_config_path: Path,
    experiment_config_path: Path,
    *,
    run_id: str,
) -> TrainingLaunchContract:
    """Validate launch identity/readiness without reading model or dataset bytes."""
    if run_id not in _RUN_IDS:
        raise TrainingLaunchError(f"unsupported run ID: {run_id!r}")
    if runtime_config_path.is_symlink() or experiment_config_path.is_symlink():
        raise TrainingLaunchError("launch configuration files cannot be symlinks")
    runtime_path = runtime_config_path.resolve(strict=True)
    experiment_path = experiment_config_path.resolve(strict=True)
    runtime = _object(_read_json(runtime_path, "runtime config"), "runtime config")
    experiment = _object(
        _read_json(experiment_path, "experiment config"), "experiment config"
    )

    if runtime.get("schema_version") != 1 or isinstance(
        runtime.get("schema_version"), bool
    ):
        raise TrainingLaunchError("runtime config schema_version must be integer 1")
    expected_experiment_hash = hashlib.sha256(experiment_path.read_bytes()).hexdigest()
    if runtime.get("experiment_config_sha256") != expected_experiment_hash:
        raise TrainingLaunchError(
            "runtime config is not bound to the packaged experiment config"
        )

    hardware = _object(experiment.get("hardware"), "experiment hardware")
    try:
        validate_remote_hardware_policy(hardware)
    except ValueError as error:
        raise TrainingLaunchError(str(error)) from error
    if experiment.get("training_started") is not False:
        raise TrainingLaunchError("planning config cannot claim training started")

    execution = _object(runtime.get("execution"), "runtime execution")
    resource_class = execution.get("resource_class")
    world_size = execution.get("world_size")
    try:
        validate_remote_execution_policy(
            execution.get("destination"), resource_class, world_size
        )
    except ValueError as error:
        raise TrainingLaunchError(str(error)) from error
    assert isinstance(resource_class, str)
    if (
        isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size < 2
    ):
        raise TrainingLaunchError("remote GPU world_size must be an integer >= 2")
    max_wall_seconds = execution.get("max_wall_seconds")
    if (
        isinstance(max_wall_seconds, bool)
        or not isinstance(max_wall_seconds, int)
        or max_wall_seconds <= 0
    ):
        raise TrainingLaunchError("max_wall_seconds must be a positive integer")

    readiness = _object(runtime.get("readiness"), "runtime readiness")
    if set(readiness) != _READINESS_FIELDS:
        raise TrainingLaunchError("runtime readiness evidence set is incomplete")
    for name, value in readiness.items():
        evidence = _object(value, f"readiness.{name}")
        if set(evidence) != {"path", "sha256", "status"}:
            raise TrainingLaunchError(f"readiness.{name} fields are invalid")
        if evidence.get("status") != "passed":
            raise TrainingLaunchError(f"readiness.{name} has not passed")
        evidence_path = evidence.get("path")
        if (
            not isinstance(evidence_path, str)
            or not evidence_path
            or not Path(evidence_path).is_absolute()
        ):
            raise TrainingLaunchError(f"readiness.{name}.path is unresolved")
        digest = evidence.get("sha256")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise TrainingLaunchError(f"readiness.{name}.sha256 is invalid")

    raw_runs = runtime.get("runs")
    if not isinstance(raw_runs, list):
        raise TrainingLaunchError("runtime runs must be a list")
    run_ids: list[str] = []
    for item in raw_runs:
        run = _object(item, "runtime run")
        run_id_value = run.get("run_id")
        if not isinstance(run_id_value, str):
            raise TrainingLaunchError("runtime run_id values must be strings")
        run_ids.append(run_id_value)
    if len(raw_runs) != len(_RUN_IDS) or set(run_ids) != _RUN_IDS:
        raise TrainingLaunchError("runtime config must pin all six reviewed run IDs")
    if len(run_ids) != len(set(run_ids)):
        raise TrainingLaunchError("runtime config contains duplicate run IDs")

    output_dir_value = runtime.get("output_dir")
    if not isinstance(output_dir_value, str) or not output_dir_value:
        raise TrainingLaunchError("runtime output_dir is unresolved")
    output_dir = Path(output_dir_value)
    if not output_dir.is_absolute():
        raise TrainingLaunchError("runtime output_dir must be an absolute worker path")
    try:
        storage = parse_storage_config(runtime)
    except ValueError as error:
        raise TrainingLaunchError(f"invalid storage contract: {error}") from error
    return TrainingLaunchContract(
        run_id=run_id,
        world_size=world_size,
        resource_class=resource_class,
        max_wall_seconds=max_wall_seconds,
        output_dir=output_dir,
        output_uri=storage.output_uri,
    )


def load_training_launch_contract(
    runtime_config_path: Path,
    experiment_config_path: Path,
    *,
    run_id: str,
) -> TrainingLaunchContract:
    """Reject unresolved experiment gates before any cluster scheduler call."""
    if experiment_config_path.is_symlink():
        raise TrainingLaunchError("experiment config cannot be a symlink")
    experiment = load_experiment_config(
        experiment_config_path,
        project_root=experiment_config_path.resolve(strict=True).parent.parent,
    )
    if experiment.blockers:
        raise TrainingLaunchError(
            "experiment has unresolved launch gates: " + "; ".join(experiment.blockers)
        )
    return _parse_training_launch_contract(
        runtime_config_path,
        experiment_config_path,
        run_id=run_id,
    )
