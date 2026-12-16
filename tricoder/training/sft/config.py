"""Strict, side-effect-free resolution of the six planned training runs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from tricoder.data.audit import load_pinned_official_target_inventory
from tricoder.data.source_policy import load_pinned_source_policy_registry, SourceUse
from tricoder.training.sft.resources import (
    REMOTE_RESOURCE_ACCELERATORS,
    REMOTE_RESOURCE_GPU_COUNTS,
    REMOTE_RESOURCE_PRIORITY,
)


CONFIG_KEY_SCHEMA_SHA256 = (
    "62f53e3038aa1051725cc66437a9791fbb9eb1acaba1f1ff607b10c01dab443a"
)
_EXPECTED_RUN_IDS = (
    "A-full",
    "A-lora",
    "B-full",
    "B-lora",
    "C-full",
    "C-lora",
)
_EXPECTED_SETTINGS = {"A", "B", "C"}
_SHA1 = re.compile(r"[0-9a-f]{40}")
SUPPORTED_REMOTE_ACCELERATORS: tuple[str, ...] = ("GPU4", "GPU2")


def validate_remote_hardware_policy(hardware: Mapping[str, object]) -> None:
    """Reject policy edits before any model, data, or runtime side effects."""
    if (
        hardware.get("training_accelerator") != "NVIDIA 4-GPU host"
        or hardware.get("supported_training_accelerators")
        != list(SUPPORTED_REMOTE_ACCELERATORS)
        or hardware.get("remote_resource_priority") != list(REMOTE_RESOURCE_PRIORITY)
        or hardware.get("fallback_accelerator_allowed") is not False
    ):
        raise ValueError(
            "remote hardware policy requires GPU4 then GPU2, resources "
            "gpu4 then gpu2, and no fallback accelerator"
        )


def validate_remote_execution_policy(
    destination: object, resource_class: object, world_size: object
) -> str:
    """Require a supported, explicit destination/resource pairing; never guess."""
    if (
        not isinstance(resource_class, str)
        or resource_class not in REMOTE_RESOURCE_ACCELERATORS
    ):
        raise ValueError(
            "remote resource must be gpu4 or gpu2; fallback accelerators are forbidden"
        )
    accelerator = REMOTE_RESOURCE_ACCELERATORS[resource_class]
    if destination not in ("remote_gpu", "remote_" + accelerator.lower()):
        raise ValueError(
            "remote destination does not match the selected GPU resource"
        )
    if (
        isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size < 2
    ):
        raise ValueError("remote GPU world size must be an integer >= 2")
    if REMOTE_RESOURCE_GPU_COUNTS[resource_class] != world_size:
        raise ValueError("remote resource allocation GPU count differs from world size")
    return accelerator


class ExecutionBlockedError(RuntimeError):
    """Raised before any execution boundary when one or more launch gates remain."""

    def __init__(self, blockers: tuple[str, ...]) -> None:
        self.blockers = blockers
        super().__init__("training execution is blocked: " + "; ".join(blockers))


class ExecutionBackendUnavailableError(RuntimeError):
    """The production runner is deliberately not wired by synthetic CPU tasks."""


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    setting_id: str
    method: str
    model: str
    model_revision: str
    tokenizer_revision: str
    processor_revision: str
    mixture: Mapping[str, float]
    learning_rate: float | None
    lora_rank: int | None


@dataclass(frozen=True)
class ExperimentConfig:
    config_path: Path | None
    project_root: Path
    status: str
    training_started: bool
    accelerator: str
    fallback_accelerator_allowed: bool
    runs: tuple[RunConfig, ...]
    blockers: tuple[str, ...]
    schema_sha256: str
    raw: Mapping[str, object]

    @classmethod
    def from_document(
        cls,
        document: object,
        *,
        project_root: Path,
        config_path: Path | None = None,
    ) -> ExperimentConfig:
        if not isinstance(document, Mapping):
            raise ValueError("experiment config must be a JSON object")
        actual_schema_sha256 = _key_schema_sha256(document)
        if actual_schema_sha256 != CONFIG_KEY_SCHEMA_SHA256:
            raise ValueError(
                "experiment config field schema differs from the reviewed schema "
                f"pin (expected {CONFIG_KEY_SCHEMA_SHA256}, got "
                f"{actual_schema_sha256}); unknown, missing, or misplaced fields "
                "require a reviewed schema update"
            )

        status = _required_string(document, "status", "config")
        training_started = _required_bool(document, "training_started", "config")
        hardware = _required_mapping(document, "hardware", "config")
        validate_remote_hardware_policy(hardware)
        accelerator = _required_string(hardware, "training_accelerator", "hardware")
        fallback_accelerator_allowed = _required_bool(
            hardware, "fallback_accelerator_allowed", "hardware"
        )
        raw_runs = _required_list(document, "required_runs", "config")
        raw_experiments = _required_list(document, "experiments", "config")
        methods = _required_mapping(document, "methods", "config")

        experiments_by_id: dict[str, Mapping[str, object]] = {}
        for index, value in enumerate(raw_experiments):
            experiment = _as_mapping(value, f"experiments[{index}]")
            setting_id = _required_string(experiment, "id", f"experiments[{index}]")
            if setting_id in experiments_by_id:
                raise ValueError(f"duplicate experiment setting: {setting_id}")
            experiments_by_id[setting_id] = experiment
        if set(experiments_by_id) != _EXPECTED_SETTINGS:
            raise ValueError(
                "experiments must define exactly settings A, B, and C; got "
                f"{sorted(experiments_by_id)}"
            )

        runs: list[RunConfig] = []
        seen_ids: set[str] = set()
        for index, value in enumerate(raw_runs):
            run = _as_mapping(value, f"required_runs[{index}]")
            run_id = _required_string(run, "id", f"required_runs[{index}]")
            setting_id = _required_string(run, "setting", f"required_runs[{index}]")
            method = _required_string(run, "method", f"required_runs[{index}]")
            if run_id in seen_ids:
                raise ValueError(f"duplicate run ID: {run_id}")
            seen_ids.add(run_id)
            if setting_id not in experiments_by_id:
                raise ValueError(f"run {run_id} refers to unknown setting {setting_id}")
            if method not in ("full", "lora"):
                raise ValueError(f"run {run_id} has unsupported method {method}")
            expected_id = f"{setting_id}-{method}"
            if run_id != expected_id:
                raise ValueError(f"run ID {run_id} does not match {expected_id}")

            experiment = experiments_by_id[setting_id]
            model = _required_string(experiment, "model", f"experiment {setting_id}")
            model_revision = _required_revision(
                experiment, "model_revision", f"experiment {setting_id}"
            )
            tokenizer_revision = _required_revision(
                experiment, "tokenizer_revision", f"experiment {setting_id}"
            )
            processor_revision = _required_revision(
                experiment, "processor_revision", f"experiment {setting_id}"
            )
            mixture = _required_mapping(
                experiment, "mixture", f"experiment {setting_id}"
            )
            if set(mixture) != {"3d", "vinci_2d"}:
                raise ValueError(
                    f"experiment {setting_id} mixture must contain exactly 3d "
                    "and vinci_2d"
                )
            parsed_mixture = {
                name: _unit_interval_number(
                    mixture[name], f"experiment {setting_id}.mixture.{name}"
                )
                for name in ("3d", "vinci_2d")
            }
            if abs(sum(parsed_mixture.values()) - 1.0) > 1e-9:
                raise ValueError(f"experiment {setting_id} mixture must sum to 1")

            method_config = _required_mapping(methods, method, "methods")
            learning_rate = _optional_positive_number(
                method_config.get("learning_rate"), f"methods.{method}.learning_rate"
            )
            lora_rank: int | None = None
            if method == "lora":
                lora_rank_value = method_config.get("rank")
                if (
                    isinstance(lora_rank_value, bool)
                    or not isinstance(lora_rank_value, int)
                    or lora_rank_value <= 0
                ):
                    raise ValueError("methods.lora.rank must be a positive integer")
                lora_rank = lora_rank_value

            runs.append(
                RunConfig(
                    run_id=run_id,
                    setting_id=setting_id,
                    method=method,
                    model=model,
                    model_revision=model_revision,
                    tokenizer_revision=tokenizer_revision,
                    processor_revision=processor_revision,
                    mixture=parsed_mixture,
                    learning_rate=learning_rate,
                    lora_rank=lora_rank,
                )
            )

        if tuple(run.run_id for run in runs) != _EXPECTED_RUN_IDS:
            raise ValueError(
                "required_runs must preserve the reviewed six-run order: "
                + ", ".join(_EXPECTED_RUN_IDS)
            )

        blockers = _collect_launch_blockers(
            document,
            project_root=project_root,
            config_path=config_path,
            runs=tuple(runs),
            accelerator=accelerator,
            fallback_accelerator_allowed=fallback_accelerator_allowed,
        )
        return cls(
            config_path=config_path,
            project_root=project_root.resolve(),
            status=status,
            training_started=training_started,
            accelerator=accelerator,
            fallback_accelerator_allowed=fallback_accelerator_allowed,
            runs=tuple(runs),
            blockers=blockers,
            schema_sha256=actual_schema_sha256,
            raw=document,
        )


@dataclass(frozen=True)
class ExecutionHooks:
    """Instrumentable boundaries; this implementation never invokes them."""

    model_factory: Callable[[], object]
    dataset_iterator: Callable[[], object]
    device_initializer: Callable[[], object]
    process_group_initializer: Callable[[], object]
    artifact_fetcher: Callable[[], object]
    output_path_creator: Callable[[], object]
    job_submitter: Callable[[], object]


def _as_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object with string keys")
    return value


def _required_mapping(
    mapping: Mapping[str, object], key: str, prefix: str
) -> Mapping[str, object]:
    return _as_mapping(mapping.get(key), f"{prefix}.{key}")


def _required_list(
    mapping: Mapping[str, object], key: str, prefix: str
) -> list[object]:
    value = mapping.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{prefix}.{key} must be a list")
    return value


def _required_string(mapping: Mapping[str, object], key: str, prefix: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{prefix}.{key} must be a non-empty string")
    return value


def _required_bool(mapping: Mapping[str, object], key: str, prefix: str) -> bool:
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{prefix}.{key} must be a boolean")
    return value


def _required_revision(mapping: Mapping[str, object], key: str, prefix: str) -> str:
    value = _required_string(mapping, key, prefix)
    if not _SHA1.fullmatch(value):
        raise ValueError(f"{prefix}.{key} must be a pinned lowercase commit SHA-1")
    return value


def _unit_interval_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} must be a number in [0, 1]")
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise ValueError(f"{name} must be a number in [0, 1]")
    return parsed


def _optional_positive_number(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} must be a positive finite number or null")
    parsed = float(value)
    if parsed <= 0.0 or not (parsed < float("inf")):
        raise ValueError(f"{name} must be a positive finite number or null")
    return parsed


def _shape(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _shape(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        encoded = {
            json.dumps(_shape(item), sort_keys=True, separators=(",", ":"))
            for item in value
        }
        return [json.loads(item) for item in sorted(encoded)]
    return "*"


def _key_schema_sha256(document: Mapping[str, object]) -> str:
    encoded = json.dumps(
        _shape(document), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256((encoded + "\n").encode("utf-8")).hexdigest()


def _load_json_without_duplicate_keys(path: Path) -> object:
    def object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON object key: {key}")
            result[key] = value
        return result

    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=object_without_duplicates,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read experiment config: {path}") from error


def load_experiment_config(
    path: Path, *, project_root: Path | None = None
) -> ExperimentConfig:
    resolved_path = path.resolve(strict=True)
    root = project_root or resolved_path.parent.parent
    return ExperimentConfig.from_document(
        _load_json_without_duplicate_keys(resolved_path),
        project_root=root,
        config_path=resolved_path,
    )


def _collect_launch_blockers(
    document: Mapping[str, object],
    *,
    project_root: Path,
    config_path: Path | None,
    runs: tuple[RunConfig, ...],
    accelerator: str,
    fallback_accelerator_allowed: bool,
) -> tuple[str, ...]:
    blockers: list[str] = []
    if accelerator != "NVIDIA 4-GPU host":
        blockers.append("remote hardware must prefer GPU4 and support GPU2 second")
    if fallback_accelerator_allowed:
        blockers.append("fallback to another accelerator must remain forbidden")

    common = _required_mapping(document, "common", "config")
    for key in (
        "context_length_final",
        "effective_batch_size",
        "image_token_limit",
        "text_to_image_3d_mix",
        "dataset_manifest",
        "within_2d_subtask_weights",
    ):
        if common.get(key) is None:
            blockers.append(f"common.{key} is unresolved")
    if common.get("budget_status") != "coverage_audit_complete_and_frozen":
        blockers.append(
            "common token budget is provisional; processor coverage audit is pending"
        )
    if (
        common.get("freeze_vision_encoder") is not True
        or common.get("freeze_vision_projector") is not True
    ):
        blockers.append(
            "vision encoder and projector freeze policy must be explicitly true"
        )

    methods = _required_mapping(document, "methods", "config")
    for method_name in ("full", "lora"):
        method = _required_mapping(methods, method_name, "methods")
        if method.get("learning_rate") is None:
            blockers.append(f"methods.{method_name}.learning_rate is unresolved")

    data_split = _required_mapping(document, "data_split", "config")
    if data_split.get("status") != "approved_frozen_after_lineage_audit":
        blockers.append("split manifest and lineage audit are not frozen/approved")
    evidence = _required_mapping(data_split, "three_d_row_evidence", "data_split")
    profile = _required_mapping(evidence, "approved_isolation_profile", "3d evidence")
    if any(
        profile.get(field) is None for field in ("profile_id", "revision", "sha256")
    ):
        blockers.append(
            "3D row execution/alignment evidence isolation profile is unresolved"
        )
    controls = _required_mapping(profile, "controls", "isolation profile")
    for field in (
        "wall_time_seconds",
        "cpu_time_seconds",
        "memory_bytes",
        "max_processes",
        "max_output_bytes",
    ):
        if controls.get(field) is None:
            blockers.append(f"3D isolation profile {field} limit is unresolved")

    evaluation = _required_mapping(document, "evaluation", "config")
    if evaluation.get("selection_rule_status") != "verified_and_pinned":
        blockers.append("validation selection rule and scorer parity are not verified")
    if evaluation.get("use_official_test_for_selection") is not False:
        blockers.append("official test must remain inaccessible to selection")

    matrix_smoke = _required_mapping(document, "matrix_smoke", "config")
    if (
        matrix_smoke.get("optimizer_update_data_split") != "train"
        or matrix_smoke.get("validation_data_split") != "validation"
        or matrix_smoke.get("validation_access_phase") != "final_evaluator_only"
        or matrix_smoke.get("official_test_data_access") is not False
    ):
        raise ValueError(
            "matrix smoke split roles violate the train/validation/official-test "
            "isolation contract"
        )

    for run in runs:
        if run.learning_rate is None:
            blockers.append(f"{run.run_id} has no selected learning rate")
        experiment = next(
            item
            for item in _required_list(document, "experiments", "config")
            if isinstance(item, Mapping) and item.get("id") == run.setting_id
        )
        if experiment.get("runtime_compatibility_status") not in (
            "passed_on_gpu4",
            "passed_on_gpu2",
        ):
            blockers.append(
                f"{run.run_id} model/runtime compatibility is not verified on "
                "the selected GPU4 or GPU2 allocation"
            )
        if experiment.get("license_status") != "training_use_approved":
            blockers.append(
                f"{run.run_id} model license/training-use approval is unresolved"
            )

    if config_path is None:
        blockers.append(
            "pinned source-policy and official-inventory artifacts were not checked"
        )
    else:
        try:
            registry = load_pinned_source_policy_registry(config_path)
        except (OSError, ValueError) as error:
            blockers.append(f"source-use approval registry pin is invalid: {error}")
        else:
            for run in runs:
                source_id = f"hf://models/{run.model}"
                try:
                    registry.require_authorized(
                        source_id, run.model_revision, SourceUse.TRAINING
                    )
                except (PermissionError, ValueError) as error:
                    blockers.append(f"source-use approval blocks {run.run_id}: {error}")

            for source_id in (
                "hf://datasets/YipengGao/3DCode",
                "hf://datasets/DocTron-Hub/VinciCoder-1.6M-SFT",
            ):
                revisions = [
                    policy
                    for (policy_source, _), policy in registry.policies.items()
                    if policy_source == source_id
                ]
                if not revisions or not any(
                    policy.authorizations[SourceUse.TRAINING].value == "approved"
                    for policy in revisions
                ):
                    blockers.append(
                        f"source-use approval is missing for training data source {source_id}"
                    )
            try:
                load_pinned_official_target_inventory(config_path)
            except (OSError, ValueError) as error:
                blockers.append(
                    f"official-target inventory hash/source pin is invalid: {error}"
                )

    pilot = _required_mapping(document, "pilot", "config")
    protocol = _required_mapping(pilot, "lr_validation_protocol", "pilot")
    required_fields = pilot.get("lr_validation_protocol_required_non_null_fields", [])
    if not isinstance(required_fields, list):
        blockers.append("pilot LR validation required-field list is malformed")
        required_fields = []
    for field in required_fields:
        if isinstance(field, str) and protocol.get(field) is None:
            blockers.append(f"pilot LR validation identity {field} is unresolved")
    if pilot.get("lr_candidate_values") is None:
        blockers.append("pilot LR candidates are unresolved")
    return tuple(dict.fromkeys(blockers))


def render_plan(config: ExperimentConfig) -> str:
    """Render a deterministic JSON plan without creating files or touching runtime."""
    payload: dict[str, object] = {
        "mode": "plan-only",
        "status": config.status,
        "training_started": config.training_started,
        "hardware": {
            "preferred": "NVIDIA 4-GPU host",
            "supported_order": list(SUPPORTED_REMOTE_ACCELERATORS),
            "remote_resource_priority": list(REMOTE_RESOURCE_PRIORITY),
            "configured": config.accelerator,
            "fallback_accelerator": "allowed" if config.fallback_accelerator_allowed else "forbidden",
        },
        "runs": [
            {
                "id": run.run_id,
                "setting": run.setting_id,
                "method": run.method,
                "model": run.model,
                "model_revision": run.model_revision,
                "tokenizer_revision": run.tokenizer_revision,
                "processor_revision": run.processor_revision,
                "mixture": dict(run.mixture),
                "learning_rate": run.learning_rate,
                "lora_rank": run.lora_rank,
                "optimizer_update_split": "train",
                "validation_access": "final_evaluator_only",
                "official_test_access": False,
            }
            for run in config.runs
        ],
        "blockers": list(config.blockers),
        "config_schema_sha256": config.schema_sha256,
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def run_training(config: ExperimentConfig, hooks: ExecutionHooks | None = None) -> None:
    """Fail closed; production execution remains an explicitly separate task."""
    del hooks  # Hooks exist only so tests can prove blocked calls have no effects.
    if config.blockers:
        raise ExecutionBlockedError(config.blockers)
    raise ExecutionBackendUnavailableError(
        "the production backend is not connected by the synthetic CPU-only "
        "implementation; no training job was started"
    )
