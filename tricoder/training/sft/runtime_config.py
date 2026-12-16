"""Strict resolved production config; the tracked experiment file stays planning-only."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from tricoder.data.schema import Task
from tricoder.training.sft.asset_store import parse_storage_config, TrainingStorageConfig
from tricoder.training.sft.config import (
    ExperimentConfig,
    RunConfig,
    validate_remote_execution_policy,
)


_SHA256 = re.compile(r"[0-9a-f]{64}")
_EXPECTED_RUN_IDS = (
    "A-full",
    "A-lora",
    "B-full",
    "B-lora",
    "C-full",
    "C-lora",
)
_READINESS_FIELDS = (
    "source_approval_sha256",
    "split_audit_sha256",
    "processor_inventory_sha256",
    "scorer_parity_sha256",
    "untrained_baselines_sha256",
    "lr_selection_sha256",
    "model_compatibility_sha256",
    "remote_gpu_pilot_sha256",
)


class RuntimeConfigError(ValueError):
    """Resolved config is incomplete, inconsistent, or not production-safe."""


def _object(value: object, name: str, fields: set[str]) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(k, str) for k in value):
        raise RuntimeConfigError(f"{name} must be a string-keyed object")
    if set(value) != fields:
        raise RuntimeConfigError(
            f"{name} fields differ from the reviewed schema: "
            f"missing={sorted(fields - set(value))}, extra={sorted(set(value) - fields)}"
        )
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise RuntimeConfigError(f"{name} must be a non-empty trimmed string")
    return value


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RuntimeConfigError(f"{name} must be a positive integer")
    return value


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeConfigError(f"{name} must be a non-negative integer")
    return value


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeConfigError(f"{name} must be a positive finite number")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise RuntimeConfigError(f"{name} must be a positive finite number")
    return parsed


def _digest(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise RuntimeConfigError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pinned_file(value: object, name: str) -> tuple[Path, str]:
    raw = _object(value, name, {"path", "sha256"})
    path = Path(_string(raw["path"], f"{name}.path"))
    if not path.is_absolute():
        raise RuntimeConfigError(f"{name}.path must be absolute")
    digest = _digest(raw["sha256"], f"{name}.sha256")
    try:
        if path.is_symlink():
            raise RuntimeConfigError(f"{name}.path cannot be a symlink")
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise RuntimeConfigError(f"{name}.path is unavailable") from error
    if not resolved.is_file() or _sha256_file(resolved) != digest:
        raise RuntimeConfigError(f"{name} file is missing or its SHA-256 differs")
    return resolved, digest


def _readiness_report(path: Path, name: str) -> Mapping[str, object]:
    def reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise RuntimeConfigError(
                    f"readiness.{name} report contains duplicate key {key!r}"
                )
            result[key] = value
        return result

    try:
        document = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeConfigError(
            f"readiness.{name} report is not valid JSON"
        ) from error
    if not isinstance(document, Mapping) or any(
        not isinstance(key, str) for key in document
    ):
        raise RuntimeConfigError(f"readiness.{name} report must be an object")
    return document


def _validate_readiness_evidence(
    top: Mapping[str, object],
    *,
    experiment: ExperimentConfig,
    expected_experiment_digest: str,
    resource_class: str,
    world_size: int,
) -> dict[str, str]:
    readiness_raw = _object(top.get("readiness"), "readiness", set(_READINESS_FIELDS))
    readiness: dict[str, str] = {}
    for name in _READINESS_FIELDS:
        evidence = _object(
            readiness_raw[name], f"readiness.{name}", {"path", "sha256", "status"}
        )
        if evidence["status"] != "passed":
            raise RuntimeConfigError(f"readiness.{name} has not passed")
        evidence_path, evidence_sha = _pinned_file(
            {"path": evidence["path"], "sha256": evidence["sha256"]},
            f"readiness.{name}",
        )
        evidence_document = _readiness_report(evidence_path, name)
        if evidence_document.get("status") != "passed":
            raise RuntimeConfigError(f"readiness.{name} report content is not passed")
        if (
            evidence_document.get("experiment_config_sha256")
            != expected_experiment_digest
        ):
            raise RuntimeConfigError(
                f"readiness.{name} report is not bound to the tracked experiment config"
            )
        if name == "lr_selection_sha256":
            methods = experiment.raw.get("methods")
            if not isinstance(methods, Mapping):
                raise RuntimeConfigError("experiment method configuration is invalid")
            selected: dict[str, float] = {}
            for method_name in ("full", "lora"):
                method_config = methods.get(method_name)
                if not isinstance(method_config, Mapping):
                    raise RuntimeConfigError(
                        "experiment method configuration is incomplete"
                    )
                selected_value = method_config.get("learning_rate")
                if (
                    isinstance(selected_value, bool)
                    or not isinstance(selected_value, (int, float))
                    or not math.isfinite(float(selected_value))
                    or selected_value <= 0
                ):
                    raise RuntimeConfigError(
                        f"selected {method_name} learning rate is unresolved"
                    )
                selected[method_name] = float(selected_value)
            if evidence_document.get("selected_learning_rates") != selected:
                raise RuntimeConfigError(
                    "LR selection report differs from the selected experiment values"
                )
        if name in ("remote_gpu_pilot_sha256", "model_compatibility_sha256") and (
            evidence_document.get("resource_class") != resource_class
            or evidence_document.get("world_size") != world_size
        ):
            raise RuntimeConfigError(
                "GPU runtime evidence differs from the requested resource class/world size"
            )
        readiness[name] = evidence_sha
    return readiness


def validate_runtime_readiness(document: object, experiment: ExperimentConfig) -> None:
    """Verify staged approval reports before any model/data asset is materialized."""
    if not isinstance(document, Mapping):
        raise RuntimeConfigError("runtime config must be a string-keyed object")
    if experiment.config_path is None:
        raise RuntimeConfigError("a tracked experiment config path is required")
    expected_experiment_digest = _sha256_file(experiment.config_path)
    if (
        _digest(document.get("experiment_config_sha256"), "experiment_config_sha256")
        != expected_experiment_digest
    ):
        raise RuntimeConfigError(
            "runtime config is not bound to the loaded experiment config"
        )
    execution = _object(
        document.get("execution"),
        "execution",
        {"destination", "resource_class", "world_size", "max_wall_seconds"},
    )
    resource_class = _string(execution["resource_class"], "execution.resource_class")
    world_size = _positive_int(execution["world_size"], "execution.world_size")
    try:
        validate_remote_execution_policy(
            execution["destination"], resource_class, world_size
        )
    except ValueError as error:
        raise RuntimeConfigError(str(error)) from error
    if world_size < 2:
        raise RuntimeConfigError(
            "remote GPU training requires at least two ranks"
        )
    _validate_readiness_evidence(
        document,
        experiment=experiment,
        expected_experiment_digest=expected_experiment_digest,
        resource_class=resource_class,
        world_size=world_size,
    )


def _directory_tree_sha256(root: Path) -> str:
    """Hash every regular model file by normalized relative path and content."""
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():
        raise RuntimeConfigError("model_path must be an absolute non-symlink directory")
    entries: list[dict[str, object]] = []
    for directory, subdirectories, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        if any((current / name).is_symlink() for name in subdirectories):
            raise RuntimeConfigError(
                "model snapshot cannot contain symlink directories"
            )
        subdirectories.sort()
        for filename in sorted(filenames):
            path = current / filename
            if path.is_symlink() or not path.is_file():
                raise RuntimeConfigError(
                    "model snapshot must contain regular files only"
                )
            entries.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
    if not entries:
        raise RuntimeConfigError("model snapshot contains no files")
    entries.sort(key=lambda item: str(item["path"]))
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def require_frozen_values(
    common: Mapping[str, object],
    *,
    context_length: int,
    max_image_tokens: int,
    sequences_per_update: int,
) -> None:
    """The selected LRs were tuned at these values (PLAN.md, 2026-10-12 freeze)."""
    for key, actual in (
        ("context_length_final", context_length),
        ("image_token_limit", max_image_tokens),
        ("effective_batch_size", sequences_per_update),
    ):
        if common.get(key) != actual:
            raise RuntimeConfigError(
                f"runtime {key} is {actual}, not the frozen {common.get(key)}"
            )


def require_frozen_task_weights(
    common: Mapping[str, object], run_id: str, task_weights: Mapping[Task, float]
) -> None:
    """Frozen 3D text/image mix; 2D replay is direct-only."""
    if task_weights.keys() & {Task.TWO_D_REFINEMENT, Task.TWO_D_MULTI_TURN}:
        raise RuntimeConfigError(f"{run_id} replays excluded multi-turn 2D records")
    text = task_weights.get(Task.TEXT_TO_3D, 0.0)
    image = task_weights.get(Task.IMAGE_TO_3D, 0.0)
    mix = common.get("text_to_image_3d_mix")
    if (
        isinstance(mix, bool)
        or not isinstance(mix, (int, float))
        or text + image <= 0
        or not math.isclose(text / (text + image), mix)
    ):
        raise RuntimeConfigError(
            f"{run_id} 3D text/image weights differ from the frozen mix {mix}"
        )


@dataclass(frozen=True)
class RuntimeRunConfig:
    run_id: str
    model_id: str
    model_revision: str
    processor_revision: str
    model_path: Path
    model_files_sha256: str
    processor_path: Path
    processor_files_sha256: str
    processor_inventory_path: Path
    processor_inventory_sha256: str
    preprocessing_fingerprint: str
    method: str
    seed: int
    learning_rate: float
    mixture: Mapping[str, float]
    task_weights: Mapping[Task, float]
    lora_rank: int | None
    lora_alpha: float | None
    lora_dropout: float | None


@dataclass(frozen=True)
class ResolvedTrainingConfig:
    source_path: Path
    config_sha256: str
    execution_resource_class: str
    world_size: int
    max_wall_seconds: int
    data_root: Path
    train_manifest_path: Path
    train_manifest_sha256: str
    validation_manifest_path: Path
    validation_manifest_sha256: str
    context_length: int
    max_image_count: int
    max_image_tokens: int
    attention_implementation: str
    gradient_checkpointing: bool
    per_device_microbatch: int
    gradient_accumulation_steps: int
    target_total_tokens: int
    max_update_total_tokens: int
    checkpoint_every_tokens: int
    fast_validation_every_tokens: int
    rendered_validation_every_tokens: int
    max_grad_norm: float
    weight_decay: float
    optimizer_name: str
    beta1: float
    beta2: float
    epsilon: float
    warmup_steps: int
    total_optimizer_steps: int
    scheduler: str
    fast_validation_max_total_tokens: int
    seed: int
    output_dir: Path
    storage: TrainingStorageConfig
    readiness_digests: Mapping[str, str]
    runs: tuple[RuntimeRunConfig, ...]
    # Bounded smoke (matrix_smoke): stop after this many updates with a final
    # checkpoint, validation and export instead of the full token target.
    smoke_stop_after_updates: int | None = None
    # Checkpoint identity: the document minus what a resume legitimately changes.
    resume_identity_sha256: str = ""
    # False loads the processor as the 2026-10-12 six-arm runs did (no explicit
    # pixel limits: Transformers 4.57.1's slow processor uses 3,136-1,003,520 px),
    # for a run that must match one of them except for its data.
    explicit_pixel_limits: bool = True

    @classmethod
    def from_document(
        cls, document: object, *, source_path: Path, experiment: ExperimentConfig
    ) -> ResolvedTrainingConfig:
        top = _object(
            document,
            "runtime config",
            {
                "schema_version",
                "experiment_config_sha256",
                "execution",
                "readiness",
                "data",
                "model_runtime",
                "processor",
                "optimization",
                "validation",
                "seed",
                "output_dir",
                "storage",
                "runs",
                "smoke",
            },
        )
        if top["schema_version"] != 1 or isinstance(top["schema_version"], bool):
            raise RuntimeConfigError("runtime config schema_version must be integer 1")
        if experiment.config_path is None:
            raise RuntimeConfigError("a tracked experiment config path is required")
        expected_experiment_digest = _sha256_file(experiment.config_path)
        if (
            _digest(top["experiment_config_sha256"], "experiment_config_sha256")
            != expected_experiment_digest
        ):
            raise RuntimeConfigError(
                "runtime config is not bound to the loaded experiment config"
            )

        execution = _object(
            top["execution"],
            "execution",
            {"destination", "resource_class", "world_size", "max_wall_seconds"},
        )
        resource_class = _string(
            execution["resource_class"], "execution.resource_class"
        )
        world_size = _positive_int(execution["world_size"], "execution.world_size")
        try:
            validate_remote_execution_policy(
                execution["destination"], resource_class, world_size
            )
        except ValueError as error:
            raise RuntimeConfigError(str(error)) from error
        if world_size < 2:
            raise RuntimeConfigError(
                "remote GPU training requires at least two ranks"
            )
        max_wall_seconds = _positive_int(
            execution["max_wall_seconds"], "execution.max_wall_seconds"
        )

        readiness = _validate_readiness_evidence(
            top,
            experiment=experiment,
            expected_experiment_digest=expected_experiment_digest,
            resource_class=resource_class,
            world_size=world_size,
        )

        data = _object(
            top["data"],
            "data",
            {
                "root",
                "train_manifest",
                "validation_manifest",
            },
        )
        root = Path(_string(data["root"], "data.root"))
        if not root.is_absolute():
            raise RuntimeConfigError("data.root must be absolute")
        try:
            if root.is_symlink():
                raise RuntimeConfigError("data.root cannot be a symlink")
            data_root = root.resolve(strict=True)
        except OSError as error:
            raise RuntimeConfigError("data.root is unavailable") from error
        if not data_root.is_dir():
            raise RuntimeConfigError("data.root must be a directory")
        train_path, train_sha = _pinned_file(
            data["train_manifest"], "data.train_manifest"
        )
        validation_path, validation_sha = _pinned_file(
            data["validation_manifest"], "data.validation_manifest"
        )
        if train_path == validation_path:
            raise RuntimeConfigError(
                "train and validation manifests must be distinct files"
            )
        model_runtime = _object(
            top["model_runtime"], "model_runtime", {"attention_implementation"}
        )
        attention_implementation = _string(
            model_runtime["attention_implementation"],
            "model_runtime.attention_implementation",
        )
        if attention_implementation not in {"sdpa", "flash_attention_2"}:
            raise RuntimeConfigError(
                "attention implementation must be explicitly supported: sdpa or flash_attention_2"
            )
        processor_fields = {"context_length", "max_image_count", "max_image_tokens"}
        if isinstance(top["processor"], Mapping) and (
            "explicit_pixel_limits" in top["processor"]
        ):
            processor_fields.add("explicit_pixel_limits")
        processor = _object(top["processor"], "processor", processor_fields)
        explicit_pixel_limits = processor.get("explicit_pixel_limits", True)
        if not isinstance(explicit_pixel_limits, bool):
            raise RuntimeConfigError(
                "processor.explicit_pixel_limits must be a boolean"
            )
        context_length = _positive_int(
            processor["context_length"], "processor.context_length"
        )
        max_image_count = _positive_int(
            processor["max_image_count"], "processor.max_image_count"
        )
        max_image_tokens = _positive_int(
            processor["max_image_tokens"], "processor.max_image_tokens"
        )

        optimization = _object(
            top["optimization"],
            "optimization",
            {
                "precision",
                "sharding",
                "gradient_checkpointing",
                "per_device_microbatch",
                "gradient_accumulation_steps",
                "target_total_tokens",
                "max_update_total_tokens",
                "max_grad_norm",
                "weight_decay",
                "optimizer_name",
                "beta1",
                "beta2",
                "epsilon",
                "warmup_steps",
                "total_optimizer_steps",
                "scheduler",
                "checkpoint_every_tokens",
                "fast_validation_every_tokens",
                "rendered_validation_every_tokens",
            },
        )
        if optimization["precision"] != "bf16":
            raise RuntimeConfigError("production precision must be bf16")
        if optimization["sharding"] != "fsdp_full_shard":
            raise RuntimeConfigError(
                "8B production training requires explicit fsdp_full_shard"
            )
        if not isinstance(optimization["gradient_checkpointing"], bool):
            raise RuntimeConfigError(
                "optimization.gradient_checkpointing must be explicitly boolean"
            )
        scheduler = _string(optimization["scheduler"], "optimization.scheduler")
        if scheduler not in {"cosine", "linear"}:
            raise RuntimeConfigError("scheduler must be cosine or linear")
        optimization_fields = {
            key: _positive_int(optimization[key], f"optimization.{key}")
            for key in (
                "per_device_microbatch",
                "gradient_accumulation_steps",
                "target_total_tokens",
                "max_update_total_tokens",
                "total_optimizer_steps",
                "checkpoint_every_tokens",
                "fast_validation_every_tokens",
                "rendered_validation_every_tokens",
            )
        }
        optimization_fields["warmup_steps"] = _nonnegative_int(
            optimization["warmup_steps"], "optimization.warmup_steps"
        )
        if (
            optimization_fields["warmup_steps"]
            >= optimization_fields["total_optimizer_steps"]
        ):
            raise RuntimeConfigError("warmup_steps must be below total_optimizer_steps")
        common = experiment.raw.get("common")
        if not isinstance(common, Mapping):
            raise RuntimeConfigError("tracked common training configuration is invalid")
        planned_budget = common.get("new_total_token_budget_per_run")
        if (
            isinstance(planned_budget, bool)
            or not isinstance(planned_budget, int)
            or optimization_fields["target_total_tokens"] != planned_budget
        ):
            raise RuntimeConfigError(
                "runtime token target must equal the reviewed per-run experiment budget"
            )
        require_frozen_values(
            common,
            context_length=context_length,
            max_image_tokens=max_image_tokens,
            sequences_per_update=world_size
            * optimization_fields["per_device_microbatch"]
            * optimization_fields["gradient_accumulation_steps"],
        )
        max_grad_norm = _positive_float(
            optimization["max_grad_norm"], "optimization.max_grad_norm"
        )
        optimizer_name = _string(
            optimization["optimizer_name"], "optimization.optimizer_name"
        )
        if optimizer_name != "adamw_torch":
            raise RuntimeConfigError("optimizer_name must be adamw_torch")
        beta1 = _positive_float(optimization["beta1"], "optimization.beta1")
        beta2 = _positive_float(optimization["beta2"], "optimization.beta2")
        if beta1 >= 1 or beta2 >= 1:
            raise RuntimeConfigError("AdamW beta values must be below one")
        epsilon = _positive_float(optimization["epsilon"], "optimization.epsilon")
        weight_decay = optimization["weight_decay"]
        if (
            isinstance(weight_decay, bool)
            or not isinstance(weight_decay, (int, float))
            or not math.isfinite(float(weight_decay))
            or weight_decay < 0
        ):
            raise RuntimeConfigError(
                "optimization.weight_decay must be finite and non-negative"
            )

        validation = _object(top["validation"], "validation", {"fast_max_total_tokens"})
        fast_validation_max_total_tokens = _positive_int(
            validation["fast_max_total_tokens"],
            "validation.fast_max_total_tokens",
        )

        seed = _nonnegative_int(top["seed"], "seed")
        output_dir = Path(_string(top["output_dir"], "output_dir"))
        if not output_dir.is_absolute():
            raise RuntimeConfigError("output_dir must be absolute")
        if output_dir.exists() and (output_dir.is_symlink() or not output_dir.is_dir()):
            raise RuntimeConfigError("output_dir must be absent or a real directory")
        try:
            storage = parse_storage_config(document)
        except ValueError as error:
            raise RuntimeConfigError(f"invalid storage contract: {error}") from error

        raw_runs = top["runs"]
        if not isinstance(raw_runs, list) or len(raw_runs) != len(_EXPECTED_RUN_IDS):
            raise RuntimeConfigError(
                "runtime config must resolve exactly six matrix runs"
            )
        expected_runs = {run.run_id: run for run in experiment.runs}
        directory_hashes: dict[Path, str] = {}

        def verify_directory(path: Path, expected_sha256: str, name: str) -> None:
            actual_sha256 = directory_hashes.get(path)
            if actual_sha256 is None:
                actual_sha256 = _directory_tree_sha256(path)
                directory_hashes[path] = actual_sha256
            if actual_sha256 != expected_sha256:
                raise RuntimeConfigError(f"{name} directory digest differs")

        resolved_runs: list[RuntimeRunConfig] = []
        for index, raw_run in enumerate(raw_runs):
            item = _object(
                raw_run,
                f"runs[{index}]",
                {
                    "run_id",
                    "model_id",
                    "model_revision",
                    "processor_revision",
                    "model_path",
                    "model_files_sha256",
                    "processor_path",
                    "processor_files_sha256",
                    "processor_inventory",
                    "preprocessing_fingerprint",
                    "method",
                    "seed",
                    "learning_rate",
                    "mixture",
                    "task_weights",
                    "lora_rank",
                    "lora_alpha",
                    "lora_dropout",
                },
            )
            run_id = _string(item["run_id"], f"runs[{index}].run_id")
            if run_id != _EXPECTED_RUN_IDS[index] or run_id not in expected_runs:
                raise RuntimeConfigError(
                    "runtime runs must preserve the reviewed six-run order"
                )
            planned: RunConfig = expected_runs[run_id]
            model_id = _string(item["model_id"], f"runs[{index}].model_id")
            model_revision = _string(
                item["model_revision"], f"runs[{index}].model_revision"
            )
            processor_revision = _string(
                item["processor_revision"], f"runs[{index}].processor_revision"
            )
            method = _string(item["method"], f"runs[{index}].method")
            if (model_id, model_revision, processor_revision, method) != (
                planned.model,
                planned.model_revision,
                planned.processor_revision,
                planned.method,
            ):
                raise RuntimeConfigError(
                    f"{run_id} runtime identity differs from the experiment matrix"
                )
            model_path = Path(_string(item["model_path"], f"runs[{index}].model_path"))
            if not model_path.is_absolute() or model_path.is_symlink():
                raise RuntimeConfigError(
                    f"{run_id} model_path must be an absolute real directory"
                )
            model_files_sha = _digest(
                item["model_files_sha256"], f"runs[{index}].model_files_sha256"
            )
            model_path = model_path.resolve(strict=True)
            verify_directory(model_path, model_files_sha, f"{run_id} model snapshot")
            processor_path = Path(
                _string(item["processor_path"], f"runs[{index}].processor_path")
            )
            if not processor_path.is_absolute() or processor_path.is_symlink():
                raise RuntimeConfigError(
                    f"{run_id} processor_path must be an absolute real directory"
                )
            processor_path = processor_path.resolve(strict=True)
            processor_files_sha = _digest(
                item["processor_files_sha256"],
                f"runs[{index}].processor_files_sha256",
            )
            verify_directory(
                processor_path,
                processor_files_sha,
                f"{run_id} processor snapshot",
            )
            inventory_path, inventory_sha = _pinned_file(
                item["processor_inventory"], f"{run_id}.processor_inventory"
            )
            run_preprocessing_fingerprint = _digest(
                item["preprocessing_fingerprint"],
                f"{run_id}.preprocessing_fingerprint",
            )
            run_seed = _nonnegative_int(item["seed"], f"runs[{index}].seed")
            initial_seeds = common.get("initial_seeds")
            if not isinstance(initial_seeds, list) or run_seed not in initial_seeds:
                raise RuntimeConfigError(
                    f"{run_id} seed is not in the tracked initial seed set"
                )
            learning_rate = _positive_float(
                item["learning_rate"], f"runs[{index}].learning_rate"
            )
            if planned.learning_rate is None or learning_rate != planned.learning_rate:
                raise RuntimeConfigError(
                    f"{run_id} learning rate differs from the reviewed experiment selection"
                )
            mixture_raw = _object(
                item["mixture"], f"runs[{index}].mixture", {"3d", "vinci_2d"}
            )
            mixture: dict[str, float] = {}
            for name in ("3d", "vinci_2d"):
                value = mixture_raw[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise RuntimeConfigError(
                        f"runs[{index}].mixture.{name} must be numeric"
                    )
                mixture[name] = float(value)
            if any(not math.isfinite(value) or value < 0 for value in mixture.values()):
                raise RuntimeConfigError(
                    f"{run_id} mixture values must be finite and non-negative"
                )
            if (
                abs(sum(mixture.values()) - 1.0) > 1e-9
                or dict(planned.mixture) != mixture
            ):
                raise RuntimeConfigError(
                    f"{run_id} mixture differs from the planned matrix"
                )
            weights_raw = item["task_weights"]
            if not isinstance(weights_raw, Mapping) or not weights_raw:
                raise RuntimeConfigError(
                    f"{run_id} task_weights must be a non-empty object"
                )
            task_weights: dict[Task, float] = {}
            for task_name, weight in weights_raw.items():
                try:
                    task = Task(_string(task_name, f"{run_id} task name"))
                except ValueError as error:
                    raise RuntimeConfigError(
                        f"{run_id} contains an unsupported task"
                    ) from error
                task_weights[task] = _positive_float(
                    weight, f"{run_id}.task_weights.{task_name}"
                )
            require_frozen_task_weights(common, run_id, task_weights)
            lora_rank_raw = item["lora_rank"]
            lora_alpha_raw = item["lora_alpha"]
            lora_dropout_raw = item["lora_dropout"]
            if method == "lora":
                lora_rank = _positive_int(lora_rank_raw, f"{run_id}.lora_rank")
                if lora_rank != planned.lora_rank:
                    raise RuntimeConfigError(
                        f"{run_id} LoRA rank differs from the reviewed experiment matrix"
                    )
                lora_alpha = _positive_float(lora_alpha_raw, f"{run_id}.lora_alpha")
                if (
                    isinstance(lora_dropout_raw, bool)
                    or not isinstance(lora_dropout_raw, (int, float))
                    or not math.isfinite(float(lora_dropout_raw))
                    or not 0 <= float(lora_dropout_raw) < 1
                ):
                    raise RuntimeConfigError(f"{run_id}.lora_dropout must be in [0, 1)")
                lora_dropout = float(lora_dropout_raw)
            else:
                if any(
                    value is not None
                    for value in (lora_rank_raw, lora_alpha_raw, lora_dropout_raw)
                ):
                    raise RuntimeConfigError(f"{run_id} Full FT cannot configure LoRA")
                lora_rank = None
                lora_alpha = None
                lora_dropout = None
            resolved_runs.append(
                RuntimeRunConfig(
                    run_id=run_id,
                    model_id=model_id,
                    model_revision=model_revision,
                    processor_revision=processor_revision,
                    model_path=model_path.resolve(strict=True),
                    model_files_sha256=model_files_sha,
                    processor_path=processor_path,
                    processor_files_sha256=processor_files_sha,
                    processor_inventory_path=inventory_path,
                    processor_inventory_sha256=inventory_sha,
                    preprocessing_fingerprint=run_preprocessing_fingerprint,
                    method=method,
                    seed=run_seed,
                    learning_rate=learning_rate,
                    mixture=MappingProxyType(mixture),
                    task_weights=MappingProxyType(task_weights),
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                )
            )

        return cls(
            source_path=source_path.resolve(strict=True),
            config_sha256=_sha256_file(source_path),
            execution_resource_class=resource_class,
            world_size=world_size,
            max_wall_seconds=max_wall_seconds,
            data_root=data_root,
            train_manifest_path=train_path,
            train_manifest_sha256=train_sha,
            validation_manifest_path=validation_path,
            validation_manifest_sha256=validation_sha,
            context_length=context_length,
            max_image_count=max_image_count,
            max_image_tokens=max_image_tokens,
            attention_implementation=attention_implementation,
            gradient_checkpointing=optimization["gradient_checkpointing"],
            per_device_microbatch=optimization_fields["per_device_microbatch"],
            gradient_accumulation_steps=optimization_fields[
                "gradient_accumulation_steps"
            ],
            target_total_tokens=optimization_fields["target_total_tokens"],
            max_update_total_tokens=optimization_fields["max_update_total_tokens"],
            checkpoint_every_tokens=optimization_fields["checkpoint_every_tokens"],
            fast_validation_every_tokens=optimization_fields[
                "fast_validation_every_tokens"
            ],
            rendered_validation_every_tokens=optimization_fields[
                "rendered_validation_every_tokens"
            ],
            max_grad_norm=max_grad_norm,
            weight_decay=float(weight_decay),
            optimizer_name=optimizer_name,
            beta1=beta1,
            beta2=beta2,
            epsilon=epsilon,
            warmup_steps=optimization_fields["warmup_steps"],
            total_optimizer_steps=optimization_fields["total_optimizer_steps"],
            scheduler=scheduler,
            fast_validation_max_total_tokens=fast_validation_max_total_tokens,
            seed=seed,
            output_dir=output_dir,
            storage=storage,
            readiness_digests=MappingProxyType(readiness),
            runs=tuple(resolved_runs),
            smoke_stop_after_updates=_smoke_stop(
                top["smoke"], experiment, storage.resume_checkpoint_uri
            ),
            resume_identity_sha256=resume_identity_sha256(top),
            explicit_pixel_limits=explicit_pixel_limits,
        )


# A resume re-reads the same document except its wall budget, smoke stop,
# publication prefix and the resume pointer itself.
RESUME_VOLATILE_FIELDS = (
    ("smoke",),
    ("execution", "max_wall_seconds"),
    ("storage", "output_uri"),
    ("storage", "resume_checkpoint_uri"),
)


def resume_identity_sha256(document: Mapping[str, object]) -> str:
    """SHA-256 of the canonical runtime document without RESUME_VOLATILE_FIELDS."""
    stable = json.loads(json.dumps(document))
    for path in RESUME_VOLATILE_FIELDS:
        parent = stable
        for key in path[:-1]:
            parent = parent[key]
        parent.pop(path[-1], None)
    encoded = json.dumps(stable, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# The runner's checkpoint directory name (runner._checkpoint_name).
_CHECKPOINT_STEP = re.compile(r"-step-([0-9]{12})-gen-[0-9]{8}-[0-9a-f]{12}")


def checkpoint_step(uri: str) -> int:
    """Optimizer step of a published checkpoint, from its directory name."""
    match = _CHECKPOINT_STEP.search(uri.rsplit("/", 1)[-1])
    if match is None:
        raise RuntimeConfigError(f"not a training checkpoint name: {uri}")
    return int(match[1])


def _smoke_stop(
    value: object, experiment: ExperimentConfig, resume_uri: str | None = None
) -> int | None:
    """null for a full run; else the step the smoke stops at, at most the cap
    past its start (0, or the resume checkpoint's step: stopping there exports
    that checkpoint without training)."""
    if value is None:
        return None
    smoke = _object(value, "smoke", {"stop_after_updates"})
    stop = _positive_int(smoke["stop_after_updates"], "smoke.stop_after_updates")
    start = 0 if resume_uri is None else checkpoint_step(resume_uri)
    matrix_smoke = experiment.raw.get("matrix_smoke")
    cap = (
        matrix_smoke.get("max_optimizer_updates_per_configuration")
        if isinstance(matrix_smoke, Mapping)
        else None
    )
    if not isinstance(cap, int) or isinstance(cap, bool) or stop > start + cap:
        raise RuntimeConfigError(
            f"smoke.stop_after_updates {stop} exceeds the matrix smoke cap {cap}"
            f" past step {start}"
        )
    if stop < start:
        raise RuntimeConfigError(
            f"smoke.stop_after_updates {stop} precedes the resume step {start}"
        )
    return stop


def load_runtime_config(
    path: Path, experiment: ExperimentConfig
) -> ResolvedTrainingConfig:
    """Read a strict resolved JSON config; never treat experiments.json as runnable."""

    def object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise RuntimeConfigError(f"duplicate runtime config key: {key}")
            result[key] = value
        return result

    resolved = path.resolve(strict=True)
    try:
        document = json.loads(
            resolved.read_text(encoding="utf-8"),
            object_pairs_hook=object_without_duplicates,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeConfigError(f"cannot read runtime config {resolved}") from error
    return ResolvedTrainingConfig.from_document(
        document, source_path=resolved, experiment=experiment
    )
