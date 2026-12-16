"""Fail-closed cluster runner for the reviewed Qwen3-VL training matrix."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, cast, Mapping, TypeVar

import torch
import torch.distributed as distributed
from tricoder.data.schema import Split
from tricoder.training.sft.asset_store import StoreArtifactStore
from tricoder.training.sft.batches import TrainingBatch
from tricoder.training.sft.checkpoint import (
    CheckpointIdentity,
    CheckpointManager,
    CheckpointState,
    EventOutboxState,
    PeriodicEventScheduler,
)
from tricoder.training.sft.collator import collate_processed_examples
from tricoder.training.sft.config import (
    ExecutionBlockedError,
    ExperimentConfig,
    validate_remote_hardware_policy,
)
from tricoder.training.sft.dataset import (
    ManifestTrainingDataset,
    TokenMixtureBatchStream,
    validate_runtime_data,
)
from tricoder.training.sft.hardware import initialize_remote_gpu
from tricoder.training.sft.manifest import ApprovedIsolationProfile, IsolationControls
from tricoder.training.sft.modeling import (
    apply_trainable_parameter_policy,
    load_qwen3_vl,
    merge_lora_state_dict,
    wrap_qwen3_vl_fsdp,
)
from tricoder.training.sft.processor import QwenVLProcessorAdapter
from tricoder.training.sft.resources import REMOTE_RESOURCE_ACCELERATORS
from tricoder.training.sft.runtime_config import (
    load_runtime_config,
    ResolvedTrainingConfig,
    RuntimeRunConfig,
)
from tricoder.training.sft.trainer import (
    DeadlineGuard,
    run_optimizer_update,
    RunCounters,
    TorchBatchAdapter,
)
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel,
    StateDictType,
)
from torch.nn import functional
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR


_T = TypeVar("_T")


class ProductionTrainingError(RuntimeError):
    """Resolved configuration or runtime evidence is insufficient to train."""


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    model_id: str
    model_revision: str
    processor_revision: str
    runtime_config_sha256: str
    train_manifest_sha256: str
    optimizer_steps: int
    total_tokens: int
    supervised_output_tokens: int
    initial_validation_loss: float | None
    latest_validation_loss: float | None
    checkpoint_path: Path
    checkpoint_store_uri: str
    inference_artifact_path: Path
    inference_store_uri: str
    summary_store_uri: str
    pending_rendered_validation_events: tuple[str, ...]
    resource_class: str
    world_size: int
    device_names: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "processor_revision": self.processor_revision,
            "runtime_config_sha256": self.runtime_config_sha256,
            "train_manifest_sha256": self.train_manifest_sha256,
            "optimizer_steps": self.optimizer_steps,
            "total_tokens": self.total_tokens,
            "supervised_output_tokens": self.supervised_output_tokens,
            "initial_validation_loss": self.initial_validation_loss,
            "latest_validation_loss": self.latest_validation_loss,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_store_uri": self.checkpoint_store_uri,
            "inference_artifact_path": str(self.inference_artifact_path),
            "inference_store_uri": self.inference_store_uri,
            "summary_store_uri": self.summary_store_uri,
            "pending_rendered_validation_events": list(
                self.pending_rendered_validation_events
            ),
            "official_test_accessed": False,
            "training_accelerator": "NVIDIA "
            + REMOTE_RESOURCE_ACCELERATORS[self.resource_class],
            "execution_resource_class": self.resource_class,
            "world_size": self.world_size,
            "device_names": list(self.device_names),
        }


def _collective_local_call(
    operation: Callable[[], _T], *, phase: str, world_size: int
) -> _T:
    """Propagate rank-local CPU/I/O errors before any rank enters model collectives."""
    result: _T | None = None
    local_error: str | None = None
    try:
        result = operation()
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"

    if world_size == 1:
        if local_error is not None:
            raise ProductionTrainingError(f"{phase} failed: {local_error}")
        return cast(_T, result)
    if not distributed.is_initialized() or distributed.get_world_size() != world_size:
        raise ProductionTrainingError(
            f"{phase} cannot synchronize rank-local errors on the resolved process group"
        )

    rank = distributed.get_rank()
    local_status = None if local_error is None else f"rank {rank}: {local_error}"
    statuses: list[str | None] = [None] * world_size
    distributed.all_gather_object(statuses, local_status)
    errors = [status for status in statuses if status is not None]
    if errors:
        raise ProductionTrainingError(
            f"{phase} failed across ranks: {'; '.join(errors)}"
        )
    return cast(_T, result)


def _rank_zero_artifact_call(
    operation: Callable[[], str], *, rank: int, phase: str
) -> str:
    """Run a single-writer storage effect once and share its outcome."""
    result: list[object] = [None]
    if rank == 0:
        try:
            result[0] = {"ok": True, "uri": operation()}
        except Exception as error:
            result[0] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    distributed.broadcast_object_list(result, src=0)
    response = result[0]
    if not isinstance(response, Mapping) or response.get("ok") is not True:
        detail = (
            response.get("error", "invalid storage response")
            if isinstance(response, Mapping)
            else "invalid storage response"
        )
        raise ProductionTrainingError(f"{phase} failed: {detail}")
    uri = response.get("uri")
    if not isinstance(uri, str) or not uri.startswith("store://"):
        raise ProductionTrainingError(f"{phase} returned an invalid Store URI")
    return uri


def _preflight_output_paths(
    runtime: ResolvedTrainingConfig, *, run_id: str, resume_from: Path | None
) -> None:
    """Reject path collisions and symlink traversal before CUDA initialization."""
    output_root = runtime.output_dir
    if not output_root.is_absolute():
        raise ProductionTrainingError("training output directory must be absolute")
    for candidate in (output_root, *output_root.parents):
        if candidate.is_symlink():
            raise ProductionTrainingError(
                "training output path cannot traverse symlinks"
            )
    if output_root.exists() and not output_root.is_dir():
        raise ProductionTrainingError("training output root must be a directory")

    run_directory = output_root / run_id
    if run_directory.is_symlink():
        raise ProductionTrainingError("run output directory cannot be a symlink")
    if resume_from is None:
        if run_directory.exists():
            raise ProductionTrainingError(
                "fresh run output already exists; choose a new output directory or resume"
            )
        return

    checkpoint_root = run_directory / "checkpoints"
    if checkpoint_root.is_symlink() or not checkpoint_root.is_dir():
        raise ProductionTrainingError("resume checkpoint root is unavailable")
    if resume_from.is_symlink() or not resume_from.is_dir():
        raise ProductionTrainingError("resume checkpoint must be a real directory")
    try:
        if resume_from.parent.resolve(strict=True) != checkpoint_root.resolve(
            strict=True
        ):
            raise ProductionTrainingError(
                "resume checkpoint must be directly under this run's checkpoint root"
            )
    except OSError as error:
        raise ProductionTrainingError(
            "resume checkpoint path is unavailable"
        ) from error


def _validation_loss_from_references(
    references: tuple[str, ...], *, run_id: str
) -> tuple[float | None, float | None]:
    prefix = f"fast-validation://{run_id}/step-"
    losses: list[float] = []
    for reference in references:
        if not reference.startswith(prefix) or "/loss-" not in reference:
            continue
        try:
            value = float(reference.rsplit("/loss-", 1)[1])
        except ValueError as error:
            raise ProductionTrainingError(
                "checkpoint contains a malformed fast-validation reference"
            ) from error
        if not math.isfinite(value):
            raise ProductionTrainingError(
                "checkpoint contains a non-finite fast-validation loss"
            )
        losses.append(value)
    if not losses:
        return None, None
    return losses[0], losses[-1]


FAST_VALIDATION_DIVERGENCE_RATIO = 1.25


def _check_fast_validation(latest: float, best: float | None) -> float:
    """The new best fast-validation loss. Raises once `latest` exceeds
    FAST_VALIDATION_DIVERGENCE_RATIO x the best so far, before that step is
    checkpointed, so the newest checkpoint is the last good one (p2x43,
    2026-10-27: 0.849 at step 695, 6.47 at step 1385; healthy seeds stayed
    within 1.07x of their best)."""
    if best is not None and latest > FAST_VALIDATION_DIVERGENCE_RATIO * best:
        raise ProductionTrainingError(
            f"fast validation loss diverged: {latest:.6g} > "
            f"{FAST_VALIDATION_DIVERGENCE_RATIO} x best {best:.6g}"
        )
    return latest if best is None else min(best, latest)


def _approved_profile(experiment: ExperimentConfig) -> ApprovedIsolationProfile:
    data_split = experiment.raw.get("data_split")
    if not isinstance(data_split, Mapping):
        raise ProductionTrainingError("data_split evidence is absent")
    if data_split.get("status") != "approved_frozen_after_lineage_audit":
        raise ProductionTrainingError("data split/lineage approval is not frozen")
    evidence = data_split.get("three_d_row_evidence")
    if not isinstance(evidence, Mapping):
        raise ProductionTrainingError("3D row isolation evidence is absent")
    raw_profile = evidence.get("approved_isolation_profile")
    if not isinstance(raw_profile, Mapping):
        raise ProductionTrainingError("approved isolation profile is absent")
    profile_id = raw_profile.get("profile_id")
    revision = raw_profile.get("revision")
    digest = raw_profile.get("sha256")
    if any(
        not isinstance(value, str) or not value
        for value in (profile_id, revision, digest)
    ):
        raise ProductionTrainingError(
            "approved isolation profile identity is unresolved"
        )
    assert isinstance(profile_id, str)
    assert isinstance(revision, str)
    assert isinstance(digest, str)
    try:
        controls = IsolationControls.from_dict(raw_profile.get("controls"))
        profile = ApprovedIsolationProfile.create(
            profile_id,
            revision,
            controls,
            approved=True,
            immutable=True,
        )
        profile.validate(digest)
    except ValueError as error:
        raise ProductionTrainingError(
            "approved isolation profile is invalid"
        ) from error
    return profile


def _runtime_data_preflight(
    experiment: ExperimentConfig, runtime: ResolvedTrainingConfig
) -> ApprovedIsolationProfile:
    if experiment.blockers:
        raise ExecutionBlockedError(experiment.blockers)
    try:
        hardware = experiment.raw.get("hardware")
        if not isinstance(hardware, Mapping):
            raise ValueError("remote hardware policy is absent")
        validate_remote_hardware_policy(hardware)
    except ValueError as error:
        raise ProductionTrainingError(str(error)) from error
    profile = _approved_profile(experiment)
    checked: set[tuple[str, str, str, str]] = set()
    for run in runtime.runs:
        key = (
            str(run.processor_inventory_path),
            run.processor_inventory_sha256,
            run.processor_revision,
            run.preprocessing_fingerprint,
        )
        if key in checked:
            continue
        validate_runtime_data(
            train_path=runtime.train_manifest_path,
            train_sha256=runtime.train_manifest_sha256,
            validation_path=runtime.validation_manifest_path,
            validation_sha256=runtime.validation_manifest_sha256,
            inventory_path=run.processor_inventory_path,
            inventory_sha256=run.processor_inventory_sha256,
            processor_revision=run.processor_revision,
            preprocessing_fingerprint=run.preprocessing_fingerprint,
            approved_profile=profile,
            profile_sha256=profile.sha256,
            dataset_root=runtime.data_root,
        )
        checked.add(key)
    return profile


def _sum_int(device: torch.device, value: int) -> int:
    tensor = torch.tensor(value, dtype=torch.int64, device=device)
    distributed.all_reduce(tensor, op=distributed.ReduceOp.SUM)
    return int(tensor.item())


def _sum_float(device: torch.device, value: float) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    distributed.all_reduce(tensor, op=distributed.ReduceOp.SUM)
    return float(tensor.item())


def _validation_indices(
    dataset: ManifestTrainingDataset, *, token_limit: int, world_size: int
) -> tuple[int, ...]:
    selected: list[int] = []
    consumed = 0
    for index, row in enumerate(dataset.rows):
        if consumed + row.token_counts.total > token_limit:
            break
        selected.append(index)
        consumed += row.token_counts.total
    usable = len(selected) - len(selected) % world_size
    if usable == 0:
        raise ProductionTrainingError(
            "validation token budget does not contain at least one row per rank"
        )
    return tuple(selected[:usable])


def evaluate_fast_validation_loss(
    adapter: TorchBatchAdapter,
    dataset: ManifestTrainingDataset,
    processor: QwenVLProcessorAdapter,
    *,
    rank: int,
    world_size: int,
    token_limit: int,
    context_length: int,
    pad_token_id: int,
    microbatch_size: int,
    deadline: DeadlineGuard | None = None,
) -> dict[str, float | int]:
    """Compute globally token-normalized assistant loss on a pinned validation prefix."""
    if dataset.expected_split is not Split.VALIDATION:
        raise ProductionTrainingError("fast validation accepts validation rows only")
    if adapter.world_size != world_size or rank < 0 or rank >= world_size:
        raise ProductionTrainingError("validation rank/world size is inconsistent")
    indices = _validation_indices(
        dataset, token_limit=token_limit, world_size=world_size
    )
    local_indices = indices[rank::world_size]
    if len(local_indices) != len(indices) // world_size:
        raise ProductionTrainingError("validation partition is not rank-balanced")
    was_training = adapter.model.training
    adapter.model.eval()
    local_loss_sum = 0.0
    local_supervised_tokens = 0
    local_total_tokens = 0
    try:
        with torch.no_grad():
            for start in range(0, len(local_indices), microbatch_size):

                def prepare_batch(start: int = start) -> TrainingBatch:
                    if deadline is not None:
                        deadline.check("before fast validation batch")
                    processed = [
                        dataset.processed_example(index, processor=processor)
                        for index in local_indices[start : start + microbatch_size]
                    ]
                    return collate_processed_examples(
                        processed,
                        expected_processor_revision=processor.processor_revision,
                        context_length=context_length,
                        pad_token_id=pad_token_id,
                    )

                batch = _collective_local_call(
                    prepare_batch,
                    phase="fast-validation preprocessing",
                    world_size=world_size,
                )
                logits = adapter.forward(batch)
                if deadline is not None:
                    deadline.check("fast validation model forward")
                logits_valid = (
                    isinstance(logits, torch.Tensor)
                    and logits.ndim == 3
                    and tuple(logits.shape[:2])
                    == (len(batch.input_ids), len(batch.input_ids[0]))
                    and logits.shape[1] >= 2
                )
                valid_logits_ranks = adapter.all_reduce_sum_int(int(logits_valid))
                if valid_logits_ranks != world_size:
                    raise ProductionTrainingError(
                        "fast-validation logits shape failed on at least one rank"
                    )
                labels = torch.tensor(
                    batch.labels, dtype=torch.long, device=logits.device
                )
                loss_sum = functional.cross_entropy(
                    logits[:, :-1, :].contiguous().view(-1, logits.shape[-1]),
                    labels[:, 1:].contiguous().view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                finite_loss_ranks = adapter.all_reduce_sum_int(
                    int(bool(torch.isfinite(loss_sum)))
                )
                if finite_loss_ranks != world_size:
                    raise FloatingPointError(
                        "fast validation produced non-finite loss on at least one rank"
                    )
                local_loss_sum += float(loss_sum.detach().cpu())
                local_supervised_tokens += batch.token_counts.supervised_output
                local_total_tokens += batch.token_counts.total
    finally:
        adapter.model.train(was_training)
    global_loss_sum = adapter.all_reduce_sum_float(local_loss_sum)
    global_supervised = adapter.all_reduce_sum_int(local_supervised_tokens)
    global_tokens = adapter.all_reduce_sum_int(local_total_tokens)
    if (
        not math.isfinite(global_loss_sum)
        or global_supervised <= 0
        or global_tokens <= 0
    ):
        raise ProductionTrainingError("fast validation reductions are invalid")
    return {
        "loss": float(global_loss_sum) / global_supervised,
        "supervised_output_tokens": global_supervised,
        "total_tokens": global_tokens,
        "examples": len(indices),
    }


def _lr_multiplier(
    step: int, *, warmup_steps: int, total_steps: int, scheduler: str
) -> float:
    if warmup_steps and step < warmup_steps:
        return max(1, step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    if scheduler == "linear":
        return 1.0 - progress
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _make_scheduler(optimizer: Optimizer, runtime: ResolvedTrainingConfig) -> LambdaLR:
    return LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_multiplier(
            step,
            warmup_steps=runtime.warmup_steps,
            total_steps=runtime.total_optimizer_steps,
            scheduler=runtime.scheduler,
        ),
    )


def _capture_rng_state(device: torch.device, world_size: int) -> dict[str, str]:
    local = json.dumps(
        {
            "cpu": torch.get_rng_state().tolist(),
            "cuda": torch.cuda.get_rng_state(device).tolist(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    rank_states: list[str | None] = [None] * world_size
    distributed.all_gather_object(rank_states, local)
    if any(not isinstance(value, str) for value in rank_states):
        raise ProductionTrainingError("failed to gather per-rank RNG state")
    return {str(rank): str(value) for rank, value in enumerate(rank_states)}


def _restore_rng_state(
    state: CheckpointState, *, rank: int, device: torch.device
) -> None:
    try:
        decoded = json.loads(state.rank_rng_states[str(rank)])
    except (KeyError, json.JSONDecodeError) as error:
        raise ProductionTrainingError("checkpoint RNG state is malformed") from error
    if not isinstance(decoded, Mapping) or set(decoded) != {"cpu", "cuda"}:
        raise ProductionTrainingError("checkpoint RNG state fields are malformed")
    for name in ("cpu", "cuda"):
        values = decoded[name]
        if not isinstance(values, list) or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= 255
            for value in values
        ):
            raise ProductionTrainingError(f"checkpoint {name} RNG state is invalid")
    torch.set_rng_state(torch.tensor(decoded["cpu"], dtype=torch.uint8))
    torch.cuda.set_rng_state(
        torch.tensor(decoded["cuda"], dtype=torch.uint8), device=device
    )


def _ensure_output_directory(path: Path) -> None:
    if not path.is_absolute():
        raise ProductionTrainingError("training output directory must be absolute")
    for candidate in (path, *path.parents):
        if candidate.exists() and candidate.is_symlink():
            raise ProductionTrainingError(
                "training output path cannot traverse symlinks"
            )
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir() or path.is_symlink():
        raise ProductionTrainingError("training output path is not a real directory")


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(
                json.dumps(
                    payload,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                ).encode("utf-8")
                + b"\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _export_files_manifest(root: Path) -> list[dict[str, object]]:
    files: list[dict[str, object]] = []
    for directory, subdirectories, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        if any((current / name).is_symlink() for name in subdirectories):
            raise ProductionTrainingError(
                "inference export contains symlink directories"
            )
        subdirectories.sort()
        for filename in sorted(filenames):
            path = current / filename
            if path.is_symlink() or not path.is_file():
                raise ProductionTrainingError(
                    "inference export contains non-regular files"
                )
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            files.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": digest.hexdigest(),
                }
            )
    if not files:
        raise ProductionTrainingError("inference export contains no model files")
    return files


def export_qwen3_vl_inference_artifact(
    model: FullyShardedDataParallel,
    processor: object,
    *,
    method: str,
    target: Path,
    identity: CheckpointIdentity,
    rank: int,
    deadline: DeadlineGuard,
) -> Path:
    """Gather, optionally merge LoRA, and atomically publish a standard HF model."""
    if not distributed.is_initialized():
        raise ProductionTrainingError(
            "model export requires an initialized process group"
        )
    world_size = distributed.get_world_size()
    if rank != distributed.get_rank() or world_size != identity.world_size:
        raise ProductionTrainingError(
            "model export rank/topology differs from run identity"
        )
    if method not in {"full", "lora"}:
        raise ProductionTrainingError("unsupported inference export method")
    _ensure_output_directory(target.parent)
    setup: list[object] = [None]
    staging: Path | None = None
    if rank == 0:
        try:
            if target.exists() or target.is_symlink():
                marker = target / "TRAINING_ARTIFACT.json"
                if (
                    target.is_symlink()
                    or not target.is_dir()
                    or marker.is_symlink()
                    or not marker.is_file()
                ):
                    raise ProductionTrainingError(
                        "existing inference artifact is unverified"
                    )
                metadata = json.loads(marker.read_text(encoding="utf-8"))
                if (
                    not isinstance(metadata, Mapping)
                    or metadata.get("schema_version") != 1
                    or metadata.get("checkpoint_identity") != identity.to_dict()
                    or metadata.get("method") != method
                    or not isinstance(metadata.get("files"), list)
                ):
                    raise ProductionTrainingError(
                        "existing inference artifact has a different identity"
                    )
                actual_files = [
                    item
                    for item in _export_files_manifest(target)
                    if item.get("path") != "TRAINING_ARTIFACT.json"
                ]
                if metadata["files"] != actual_files:
                    raise ProductionTrainingError(
                        "existing inference artifact file inventory/digests differ"
                    )
                setup[0] = {"ok": True, "existing": True}
            else:
                staging = Path(
                    tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent)
                )
                setup[0] = {"ok": True, "existing": False, "staging": str(staging)}
        except Exception as error:
            setup[0] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    distributed.broadcast_object_list(setup, src=0)
    setup_result = setup[0]
    if not isinstance(setup_result, Mapping) or setup_result.get("ok") is not True:
        detail = (
            setup_result.get("error", "invalid export setup response")
            if isinstance(setup_result, Mapping)
            else "invalid export setup response"
        )
        raise ProductionTrainingError(f"cannot prepare inference artifact: {detail}")
    if setup_result.get("existing") is True:
        return target
    staging = Path(str(setup_result["staging"]))

    deadline.check("before full FSDP model-state gather")
    with FullyShardedDataParallel.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        full_state = model.state_dict()
    deadline.check("full FSDP model-state gather")
    result: list[object] = [None]
    if rank == 0:
        try:
            underlying_model = model.module
            export_state = (
                merge_lora_state_dict(underlying_model, full_state)
                if method == "lora"
                else dict(full_state)
            )
            save_model = getattr(underlying_model, "save_pretrained", None)
            save_processor = getattr(processor, "save_pretrained", None)
            if not callable(save_model) or not callable(save_processor):
                raise ProductionTrainingError(
                    "pinned model/processor do not support Hugging Face export"
                )
            save_model(
                str(staging),
                state_dict=export_state,
                safe_serialization=True,
                max_shard_size="5GB",
            )
            save_processor(str(staging))
            file_manifest = _export_files_manifest(staging)
            _atomic_write_json(
                staging / "TRAINING_ARTIFACT.json",
                {
                    "schema_version": 1,
                    "checkpoint_identity": identity.to_dict(),
                    "method": method,
                    "files": file_manifest,
                    "official_test_accessed": False,
                },
            )
            deadline.check("before inference artifact publication")
            os.replace(staging, target)
            parent_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
            result[0] = {"ok": True}
        except Exception as error:
            if staging.exists():
                shutil.rmtree(staging)
            result[0] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    distributed.broadcast_object_list(result, src=0)
    export_result = result[0]
    if not isinstance(export_result, Mapping) or export_result.get("ok") is not True:
        detail = (
            export_result.get("error", "invalid export response")
            if isinstance(export_result, Mapping)
            else "invalid export response"
        )
        raise ProductionTrainingError(f"inference artifact export failed: {detail}")
    return target


def _identity(
    experiment: ExperimentConfig,
    runtime: ResolvedTrainingConfig,
    run: RuntimeRunConfig,
) -> CheckpointIdentity:
    plan = {
        "run_id": run.run_id,
        "method": run.method,
        "model_id": run.model_id,
        "model_revision": run.model_revision,
        "processor_revision": run.processor_revision,
        "mixture": dict(run.mixture),
        "task_weights": {task.value: value for task, value in run.task_weights.items()},
        "learning_rate": run.learning_rate,
        "seed": run.seed,
        "target_total_tokens": runtime.target_total_tokens,
        "experiment_schema_sha256": experiment.schema_sha256,
    }
    plan_sha = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return CheckpointIdentity(
        run_id=run.run_id,
        model_revision=run.model_revision,
        processor_revision=run.processor_revision,
        manifest_sha256=runtime.train_manifest_sha256,
        plan_sha256=plan_sha,
        config_sha256=runtime.resume_identity_sha256,
        world_size=runtime.world_size,
    )


def _checkpoint_name(
    identity: CheckpointIdentity, counters: RunCounters, generation: int
) -> str:
    return (
        f"{identity.run_id}-step-{counters.optimizer_step:012d}-"
        f"gen-{generation:08d}-{identity.config_sha256[:12]}"
    )


def _trainable_fsdp_parameters(
    model: FullyShardedDataParallel, *, device: torch.device, expected_count: int
) -> list[torch.nn.Parameter]:
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    # use_orig_params exposes local shards (some empty), not the full count.
    count = _sum_int(device, sum(parameter.numel() for parameter in trainable))
    if not trainable or count != expected_count:
        raise ProductionTrainingError(
            "FSDP changed the resolved trainable-parameter policy"
        )
    return trainable


def _run_one(
    experiment: ExperimentConfig,
    runtime: ResolvedTrainingConfig,
    run: RuntimeRunConfig,
    *,
    profile: ApprovedIsolationProfile,
    device: torch.device,
    rank: int,
    device_names: tuple[str, ...],
    resource_class: str,
    artifact_store: StoreArtifactStore,
    logger: bool,
    resume_from: Path | None,
) -> RunOutcome:
    deadline = DeadlineGuard(time.monotonic() + runtime.max_wall_seconds)
    run_directory = runtime.output_dir / run.run_id
    if run_directory.is_symlink():
        raise ProductionTrainingError("run output directory cannot be a symlink")
    if resume_from is None and run_directory.exists():
        raise ProductionTrainingError(
            "fresh run output already exists; choose a new output directory or resume"
        )
    if resume_from is not None:
        checkpoint_root = run_directory / "checkpoints"
        if checkpoint_root.is_symlink() or not checkpoint_root.is_dir():
            raise ProductionTrainingError("resume checkpoint root is unavailable")
        try:
            if resume_from.parent.resolve(strict=True) != checkpoint_root.resolve(
                strict=True
            ):
                raise ProductionTrainingError(
                    "resume checkpoint must be directly under this run's checkpoint root"
                )
        except OSError as error:
            raise ProductionTrainingError(
                "resume checkpoint path is unavailable"
            ) from error
    # Equal seeds make the unsharded base and newly initialized adapters identical
    # on every rank. FSDP then synchronizes and shards the same model topology.
    torch.manual_seed(run.seed)
    torch.cuda.manual_seed_all(run.seed)
    model, raw_processor = load_qwen3_vl(
        run.model_id,
        model_path=run.model_path,
        processor_path=run.processor_path,
        model_revision=run.model_revision,
        processor_revision=run.processor_revision,
        attention_implementation=runtime.attention_implementation,
        # FP32 masters (FSDP computes in BF16), as in the LR trials that picked the
        # LRs: BF16 weights would round away most small-LR AdamW updates.
        parameter_dtype=torch.float32,
        explicit_pixel_limits=runtime.explicit_pixel_limits,
        max_image_tokens=runtime.max_image_tokens,
    )
    deadline.check("model and processor load")
    policy = apply_trainable_parameter_policy(
        model,
        method=run.method,
        lora_rank=run.lora_rank,
        lora_alpha=run.lora_alpha,
        lora_dropout=run.lora_dropout,
    )
    if runtime.gradient_checkpointing:
        enable_checkpointing = getattr(model, "gradient_checkpointing_enable", None)
        if not callable(enable_checkpointing):
            raise ProductionTrainingError(
                "model does not support gradient checkpointing"
            )
        enable_checkpointing(gradient_checkpointing_kwargs={"use_reentrant": False})
        if run.method == "lora":
            enable_input_grads = getattr(model, "enable_input_require_grads", None)
            if not callable(enable_input_grads):
                raise ProductionTrainingError(
                    "LoRA with gradient checkpointing requires input-gradient support"
                )
            enable_input_grads()
    model_config = getattr(model, "config", None)
    if model_config is not None and hasattr(model_config, "use_cache"):
        model_config.use_cache = False
    fsdp_model = wrap_qwen3_vl_fsdp(model)
    deadline.check("FSDP model initialization")
    trainable = _trainable_fsdp_parameters(
        fsdp_model, device=device, expected_count=policy.trainable_parameter_count
    )
    if not torch.cuda.is_bf16_supported():
        raise ProductionTrainingError(
            "the selected GPU runtime lacks BF16 support"
        )

    raw_tokenizer = getattr(raw_processor, "tokenizer", None)
    pad_token_id = getattr(raw_tokenizer, "pad_token_id", None)
    if (
        isinstance(pad_token_id, bool)
        or not isinstance(pad_token_id, int)
        or pad_token_id < 0
    ):
        raise ProductionTrainingError("pinned processor has no valid pad_token_id")
    processor = QwenVLProcessorAdapter(
        processor=raw_processor,
        processor_revision=run.processor_revision,
        data_root=runtime.data_root,
    )
    common_data_args = {
        "inventory_path": run.processor_inventory_path,
        "processor_revision": run.processor_revision,
        "preprocessing_fingerprint": run.preprocessing_fingerprint,
        "dataset_root": runtime.data_root,
        "approved_profile": profile,
        "profile_sha256": profile.sha256,
        "context_length": runtime.context_length,
        "max_image_count": runtime.max_image_count,
        "max_image_tokens": runtime.max_image_tokens,
    }
    train_dataset = ManifestTrainingDataset(
        runtime.train_manifest_path,
        expected_manifest_sha256=runtime.train_manifest_sha256,
        **common_data_args,
    )
    validation_dataset = ManifestTrainingDataset(
        runtime.validation_manifest_path,
        expected_manifest_sha256=runtime.validation_manifest_sha256,
        expected_split=Split.VALIDATION,
        **common_data_args,
    )
    optimizer = AdamW(
        trainable,
        lr=run.learning_rate,
        betas=(runtime.beta1, runtime.beta2),
        eps=runtime.epsilon,
        weight_decay=runtime.weight_decay,
        foreach=False,
    )
    scheduler = _make_scheduler(optimizer, runtime)
    adapter = TorchBatchAdapter(
        model=fsdp_model,
        optimizer=optimizer,
        device=device,
        world_size=runtime.world_size,
        reduce_int_fn=lambda value: _sum_int(device, value),
        reduce_float_fn=lambda value: _sum_float(device, value),
        autocast_dtype=torch.bfloat16,
    )
    stream = TokenMixtureBatchStream(
        train_dataset,
        run=run,
        seed=run.seed,
        world_size=runtime.world_size,
        rank=rank,
        microbatch_size=runtime.per_device_microbatch,
        gradient_accumulation_steps=runtime.gradient_accumulation_steps,
        context_length=runtime.context_length,
        pad_token_id=pad_token_id,
        processor=processor,
    )

    _ensure_output_directory(run_directory)
    checkpoint_manager = CheckpointManager(run_directory / "checkpoints")
    identity = _identity(experiment, runtime, run)
    counters = RunCounters()
    event_scheduler = PeriodicEventScheduler(
        run.run_id,
        {
            "checkpoint": runtime.checkpoint_every_tokens,
            "fast_validation": runtime.fast_validation_every_tokens,
            "rendered_validation": runtime.rendered_validation_every_tokens,
        },
    )
    outbox = EventOutboxState()
    evaluation_references: list[str] = []
    checkpoint_generation = 0
    checkpoint_path: Path | None = None
    checkpoint_store_uri = runtime.storage.resume_checkpoint_uri
    initial_validation_loss: float | None = None
    latest_validation_loss: float | None = None
    best_validation_loss: float | None = None
    if resume_from is not None:
        restored = checkpoint_manager.load_fsdp(
            resume_from,
            fsdp_model,
            optimizer,
            expected_identity=identity,
        )
        if set(restored.scheduler_state) != {"lr_scheduler"}:
            raise ProductionTrainingError("checkpoint scheduler state is incomplete")
        scheduler_state = restored.scheduler_state["lr_scheduler"]
        if not isinstance(scheduler_state, Mapping):
            raise ProductionTrainingError("checkpoint LR scheduler state is malformed")
        scheduler.load_state_dict(dict(scheduler_state))
        stream.load_state_dict(restored.sampler_state)
        event_scheduler = PeriodicEventScheduler(
            run.run_id,
            {
                "checkpoint": runtime.checkpoint_every_tokens,
                "fast_validation": runtime.fast_validation_every_tokens,
                "rendered_validation": runtime.rendered_validation_every_tokens,
            },
            restored.event_state,
        )
        counters = restored.counters
        outbox = restored.outbox_state
        evaluation_references = list(restored.evaluation_references)
        checkpoint_generation = restored.checkpoint_generation + 1
        checkpoint_path = resume_from
        if checkpoint_store_uri is None:
            raise ProductionTrainingError(
                "resume checkpoint has no pinned Store source URI"
            )
        _restore_rng_state(restored, rank=rank, device=device)
        initial_validation_loss, latest_validation_loss = (
            _validation_loss_from_references(
                restored.evaluation_references, run_id=run.run_id
            )
        )
        for loss in (initial_validation_loss, latest_validation_loss):
            if loss is not None:
                best_validation_loss = _check_fast_validation(loss, best_validation_loss)
    else:
        baseline = evaluate_fast_validation_loss(
            adapter,
            validation_dataset,
            processor,
            rank=rank,
            world_size=runtime.world_size,
            token_limit=runtime.fast_validation_max_total_tokens,
            context_length=runtime.context_length,
            pad_token_id=pad_token_id,
            microbatch_size=runtime.per_device_microbatch,
            deadline=deadline,
        )
        initial_validation_loss = float(baseline["loss"])
        latest_validation_loss = initial_validation_loss
        best_validation_loss = initial_validation_loss
        evaluation_references.append(
            f"fast-validation://{run.run_id}/step-0/loss-{initial_validation_loss:.9g}"
        )
        fsdp_model.train()

    strict_token_cap = runtime.target_total_tokens + runtime.max_update_total_tokens
    smoke_stop = runtime.smoke_stop_after_updates
    while counters.total_tokens < runtime.target_total_tokens:
        deadline.check("before sampling optimizer update")
        if counters.optimizer_step >= runtime.total_optimizer_steps or (
            smoke_stop is not None and counters.optimizer_step >= smoke_stop
        ):
            break
        microbatches = _collective_local_call(
            stream.next_microbatches,
            phase="training sample preprocessing",
            world_size=runtime.world_size,
        )
        local_update_tokens = sum(batch.token_counts.total for batch in microbatches)
        global_update_tokens = adapter.all_reduce_sum_int(local_update_tokens)
        if global_update_tokens > runtime.max_update_total_tokens:
            raise ProductionTrainingError(
                "materialized optimizer update exceeds the configured maximum token budget"
            )
        update, counters = run_optimizer_update(
            adapter,
            microbatches,
            counters,
            strict_total_token_cap=strict_token_cap,
            expected_global_total_tokens=global_update_tokens,
            max_gradient_norm=runtime.max_grad_norm,
            deadline=deadline,
        )
        scheduler.step()
        due = event_scheduler.complete_step(
            counters.optimizer_step, counters.total_tokens
        )
        due_streams = {event_id.split(":")[1] for event_id in due.event_ids}
        outbox = outbox.enqueue(
            tuple(
                event_id
                for event_id in due.event_ids
                if event_id.split(":")[1] == "rendered_validation"
            )
        )
        rendered_validation_due = "rendered_validation" in due_streams
        smoke_done = smoke_stop is not None and counters.optimizer_step >= smoke_stop
        if (
            "fast_validation" in due_streams
            or counters.total_tokens >= runtime.target_total_tokens
            or smoke_done
        ):
            metrics = evaluate_fast_validation_loss(
                adapter,
                validation_dataset,
                processor,
                rank=rank,
                world_size=runtime.world_size,
                token_limit=runtime.fast_validation_max_total_tokens,
                context_length=runtime.context_length,
                pad_token_id=pad_token_id,
                microbatch_size=runtime.per_device_microbatch,
                deadline=deadline,
            )
            latest_validation_loss = float(metrics["loss"])
            best_validation_loss = _check_fast_validation(
                latest_validation_loss, best_validation_loss
            )
            evaluation_references.append(
                f"fast-validation://{run.run_id}/step-{counters.optimizer_step}/"
                f"loss-{latest_validation_loss:.9g}"
            )
            fsdp_model.train()
        should_checkpoint = (
            "checkpoint" in due_streams
            or "fast_validation" in due_streams
            or rendered_validation_due
            or counters.total_tokens >= runtime.target_total_tokens
            or counters.optimizer_step >= runtime.total_optimizer_steps
            or smoke_done
        )
        if should_checkpoint:
            checkpoint_generation += 1
            checkpoint_name = _checkpoint_name(
                identity, counters, checkpoint_generation
            )
            evaluation_references.append(f"checkpoint://{checkpoint_name}")
            state = CheckpointState(
                identity=identity,
                counters=counters,
                scheduler_state={"lr_scheduler": scheduler.state_dict()},
                sampler_state=stream.state_dict(),
                mixture_state=dict(run.mixture),
                rank_rng_states=_capture_rng_state(device, runtime.world_size),
                event_state=event_scheduler.state(),
                evaluation_references=tuple(evaluation_references),
                checkpoint_generation=checkpoint_generation,
                outbox_state=outbox,
            )
            checkpoint_path = checkpoint_manager.save_fsdp(
                fsdp_model,
                optimizer,
                state,
                deadline=deadline,
            )
            checkpoint_store_uri = _rank_zero_artifact_call(
                lambda path=cast(
                    Path, checkpoint_path
                ): artifact_store.publish_directory(
                    path,
                    run.run_id,
                    "checkpoints",
                    path.name,
                ),
                rank=rank,
                phase="durable checkpoint publication",
            )
        if logger and rank == 0:
            print(
                json.dumps(
                    {
                        "event": "optimizer_update",
                        "run_id": run.run_id,
                        "step": update.optimizer_step,
                        "total_tokens": counters.total_tokens,
                        "update_tokens": update.total_tokens,
                        "loss": update.token_normalized_loss,
                        "gradient_norm": update.gradient_norm,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "fast_validation_loss": latest_validation_loss,
                        "checkpoint": str(checkpoint_path) if checkpoint_path else None,
                        "checkpoint_store_uri": checkpoint_store_uri,
                    },
                    sort_keys=True,
                    allow_nan=False,
                ),
                flush=True,
            )

    reached_target = counters.total_tokens >= runtime.target_total_tokens
    if not reached_target and smoke_stop is None:
        raise ProductionTrainingError(
            "optimizer-step limit was reached before the configured token target: "
            f"{counters.optimizer_step}/{runtime.total_optimizer_steps} steps, "
            f"{counters.total_tokens}/{runtime.target_total_tokens} tokens"
        )
    if checkpoint_path is None:
        raise ProductionTrainingError("completed run has no durable checkpoint")
    if checkpoint_store_uri is None:
        raise ProductionTrainingError(
            "completed run has no durable Store checkpoint"
        )
    inference_artifact_path = export_qwen3_vl_inference_artifact(
        fsdp_model,
        raw_processor,
        method=run.method,
        target=run_directory / "inference_model",
        identity=identity,
        rank=rank,
        deadline=deadline,
    )
    inference_store_uri = _rank_zero_artifact_call(
        lambda: artifact_store.publish_directory(
            inference_artifact_path, run.run_id, "inference_model"
        ),
        rank=rank,
        phase="inference artifact publication",
    )
    summary_store_uri = artifact_store.artifact_uri(
        run.run_id, "training_summary.json"
    )
    pending_rendered = tuple(
        event_id
        for event_id in outbox.pending_event_ids
        if event_id.split(":")[1] == "rendered_validation"
    )
    outcome = RunOutcome(
        run_id=run.run_id,
        model_id=run.model_id,
        model_revision=run.model_revision,
        processor_revision=run.processor_revision,
        runtime_config_sha256=runtime.config_sha256,
        train_manifest_sha256=runtime.train_manifest_sha256,
        optimizer_steps=counters.optimizer_step,
        total_tokens=counters.total_tokens,
        supervised_output_tokens=counters.supervised_output_tokens,
        initial_validation_loss=initial_validation_loss,
        latest_validation_loss=latest_validation_loss,
        checkpoint_path=checkpoint_path,
        checkpoint_store_uri=checkpoint_store_uri,
        inference_artifact_path=inference_artifact_path,
        inference_store_uri=inference_store_uri,
        summary_store_uri=summary_store_uri,
        pending_rendered_validation_events=pending_rendered,
        resource_class=resource_class,
        world_size=runtime.world_size,
        device_names=device_names,
    )
    _rank_zero_artifact_call(
        lambda: _publish_training_summary(
            artifact_store,
            run_directory / "training_summary.json",
            outcome.to_dict(),
            run.run_id,
        ),
        rank=rank,
        phase="training summary publication",
    )
    return outcome


def _publish_training_summary(
    artifact_store: StoreArtifactStore,
    summary_path: Path,
    payload: Mapping[str, object],
    run_id: str,
) -> str:
    _atomic_write_json(summary_path, payload)
    return artifact_store.publish_file(summary_path, run_id, "training_summary.json")


def execute_training_matrix(
    experiment: ExperimentConfig,
    *,
    runtime_config_path: Path,
    run_id: str | None = None,
    resume_from: Path | None = None,
    logger: bool = True,
) -> tuple[RunOutcome, ...]:
    """Validate approvals/assets before NCCL, then train on the allocated cluster hosts."""
    # This check intentionally precedes opening the external runtime config, hashing
    # model weights, reading manifests, touching CUDA, or creating output paths.
    if experiment.blockers:
        raise ExecutionBlockedError(experiment.blockers)
    if experiment.training_started:
        raise ProductionTrainingError(
            "tracked experiment config must remain a plan; training state is runtime-only"
        )
    if experiment.config_path is None:
        raise ProductionTrainingError("training requires the tracked experiment config")
    if run_id is None:
        raise ProductionTrainingError(
            "remote production execution requires one --run-id per GPU job"
        )
    if run_id not in {run.run_id for run in experiment.runs}:
        raise ProductionTrainingError(f"unknown run ID: {run_id}")
    runtime = load_runtime_config(runtime_config_path, experiment)
    profile = _runtime_data_preflight(experiment, runtime)
    if (resume_from is None) != (runtime.storage.resume_checkpoint_uri is None):
        raise ProductionTrainingError(
            "resume path and pinned storage.resume_checkpoint_uri must be provided together"
        )
    _preflight_output_paths(runtime, run_id=run_id, resume_from=resume_from)

    distributed_runtime = initialize_remote_gpu(
        expected_world_size=runtime.world_size,
        resource_class=runtime.execution_resource_class,
        timeout_seconds=runtime.max_wall_seconds,
    )
    selected_runs = tuple(run for run in runtime.runs if run.run_id == run_id)
    artifact_store = StoreArtifactStore(runtime.storage.output_uri)
    outcomes: list[RunOutcome] = []
    try:
        for run in selected_runs:
            outcome = _run_one(
                experiment,
                runtime,
                run,
                profile=profile,
                device=distributed_runtime.device,
                rank=distributed_runtime.rank,
                device_names=distributed_runtime.device_names,
                resource_class=distributed_runtime.resource_class,
                artifact_store=artifact_store,
                logger=logger,
                resume_from=resume_from if run_id == run.run_id else None,
            )
            outcomes.append(outcome)
    finally:
        if distributed.is_initialized():
            distributed.destroy_process_group()
    return tuple(outcomes)
