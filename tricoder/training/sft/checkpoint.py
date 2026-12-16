"""Integrity-pinned atomic checkpoints and exactly-once periodic-event state."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import re
import shutil
import stat
import tempfile
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, cast, Mapping

import torch
import torch.distributed as distributed
from tricoder.training.sft.trainer import DeadlineExceeded, DeadlineGuard, RunCounters
from torch import nn
from torch.distributed.fsdp import FlatParameter, FullyShardedDataParallel
from torch.optim import Optimizer


_CHECKPOINT_SCHEMA_VERSION = 2
_SAFE_RUN_ID = re.compile(r"[A-Za-z0-9_-]+")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class CheckpointContractError(ValueError):
    """Checkpoint content, integrity, or identity does not satisfy the contract."""


def _fsdp_local_tensors(
    model: FullyShardedDataParallel,
) -> dict[str, dict[str, torch.Tensor]]:
    """Snapshot original local shards with plain tensors, without an all-gather.

    use_orig_params=True exposes each rank's original parameter shards between
    completed updates, including empty tensors. LOCAL_STATE_DICT constructs
    ShardedTensor objects whose metadata/offload behavior and weights-only
    serialization are incompatible with the pinned Torch 2.8 runtime. This
    format deliberately requires the same wrapping and rank topology on resume.
    """
    parameters = dict(model.named_parameters())
    if any(isinstance(value, FlatParameter) for value in parameters.values()):
        raise CheckpointContractError(
            "local tensor checkpoints require use_orig_params=True"
        )
    return {
        "parameters": {
            name: value.detach().cpu().clone() for name, value in parameters.items()
        },
        "buffers": {
            name: value.detach().cpu().clone() for name, value in model.named_buffers()
        },
    }


def _apply_fsdp_local_tensors(model: FullyShardedDataParallel, saved: object) -> None:
    if not isinstance(saved, Mapping) or set(saved) != {"parameters", "buffers"}:
        raise CheckpointContractError("FSDP local tensor inventory is invalid")
    current = {
        "parameters": dict(model.named_parameters()),
        "buffers": dict(model.named_buffers()),
    }
    # Validate every entry before mutating any parameter or buffer.
    for group, tensors in current.items():
        values = saved[group]
        if not isinstance(values, Mapping) or set(values) != set(tensors):
            raise CheckpointContractError(f"FSDP local {group} names differ")
        for name, tensor in tensors.items():
            value = values[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != tensor.shape
                or value.dtype != tensor.dtype
            ):
                raise CheckpointContractError(
                    f"FSDP local tensor shape/dtype differs: {name}"
                )
    with torch.no_grad():
        for group, tensors in current.items():
            values = cast(Mapping[str, torch.Tensor], saved[group])
            for name, tensor in tensors.items():
                tensor.copy_(values[name])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Mapping[str, object]) -> bytes:
    def normalize(item: object) -> object:
        if isinstance(item, Mapping):
            if any(not isinstance(key, str) for key in item):
                raise CheckpointContractError(
                    "checkpoint metadata object keys must be strings"
                )
            return {key: normalize(child) for key, child in item.items()}
        if isinstance(item, list):
            return [normalize(child) for child in item]
        return item

    try:
        return json.dumps(
            normalize(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise CheckpointContractError(
            "checkpoint metadata is not strict JSON"
        ) from error


def _reject_json_constant(value: str) -> None:
    raise CheckpointContractError(f"non-standard JSON constant is not allowed: {value}")


def _validate_json_value(value: object, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if math.isfinite(value):
            return
        raise CheckpointContractError(f"{path} contains a non-finite number")
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CheckpointContractError(f"{path} has a non-string object key")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise CheckpointContractError(f"{path} contains a value that is not JSON-safe")


def _file_sha256(value: str, name: str) -> str:
    if not _SHA256.fullmatch(value):
        raise CheckpointContractError(f"{name} must be lowercase SHA-256")
    return value


def _require_nonempty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise CheckpointContractError(f"{name} must be a non-empty trimmed string")
    return value


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CheckpointContractError(f"{name} must be a positive integer")
    return value


def _json_object_without_duplicates(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointContractError(f"duplicate checkpoint metadata key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> object:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_json_object_without_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CheckpointContractError(
            f"cannot read checkpoint JSON: {path.name}"
        ) from error


@dataclass(frozen=True)
class CheckpointIdentity:
    run_id: str
    model_revision: str
    processor_revision: str
    manifest_sha256: str
    plan_sha256: str
    config_sha256: str
    world_size: int

    def __post_init__(self) -> None:
        if not _SAFE_RUN_ID.fullmatch(self.run_id):
            raise CheckpointContractError("run_id is not a safe artifact identifier")
        if not _SHA1.fullmatch(self.model_revision):
            raise CheckpointContractError(
                "model_revision must be a pinned commit SHA-1"
            )
        if not _SHA1.fullmatch(self.processor_revision):
            raise CheckpointContractError(
                "processor_revision must be a pinned commit SHA-1"
            )
        _file_sha256(self.manifest_sha256, "manifest_sha256")
        _file_sha256(self.plan_sha256, "plan_sha256")
        _file_sha256(self.config_sha256, "config_sha256")
        _require_positive_int(self.world_size, "world_size")

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "model_revision": self.model_revision,
            "processor_revision": self.processor_revision,
            "manifest_sha256": self.manifest_sha256,
            "plan_sha256": self.plan_sha256,
            "config_sha256": self.config_sha256,
            "world_size": self.world_size,
        }

    @classmethod
    def from_dict(cls, value: object) -> CheckpointIdentity:
        if not isinstance(value, Mapping):
            raise CheckpointContractError("checkpoint identity must be an object")
        fields = {
            "run_id",
            "model_revision",
            "processor_revision",
            "manifest_sha256",
            "plan_sha256",
            "config_sha256",
            "world_size",
        }
        if set(value) != fields:
            raise CheckpointContractError(
                "checkpoint identity fields are incomplete or unknown"
            )
        return cls(
            run_id=_require_nonempty_string(value["run_id"], "run_id"),
            model_revision=_require_nonempty_string(
                value["model_revision"], "model_revision"
            ),
            processor_revision=_require_nonempty_string(
                value["processor_revision"], "processor_revision"
            ),
            manifest_sha256=_require_nonempty_string(
                value["manifest_sha256"], "manifest_sha256"
            ),
            plan_sha256=_require_nonempty_string(value["plan_sha256"], "plan_sha256"),
            config_sha256=_require_nonempty_string(
                value["config_sha256"], "config_sha256"
            ),
            world_size=_require_positive_int(value["world_size"], "world_size"),
        )


@dataclass(frozen=True)
class EventSchedulerState:
    next_thresholds: Mapping[str, int]
    emitted_event_ids: tuple[str, ...] = ()
    skipped_event_ids: tuple[str, ...] = ()
    last_processed_step: int = 0
    last_processed_total_tokens: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.next_thresholds, Mapping):
            raise CheckpointContractError("next event thresholds must be a mapping")
        if not isinstance(self.emitted_event_ids, (tuple, list)) or not isinstance(
            self.skipped_event_ids, (tuple, list)
        ):
            raise CheckpointContractError("event IDs must be sequences")
        object.__setattr__(self, "emitted_event_ids", tuple(self.emitted_event_ids))
        object.__setattr__(self, "skipped_event_ids", tuple(self.skipped_event_ids))
        if any(
            not isinstance(name, str)
            or not name
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            for name, value in self.next_thresholds.items()
        ):
            raise CheckpointContractError(
                "next event thresholds must be positive integers"
            )
        if any(
            not isinstance(event_id, str) or not event_id
            for event_id in (*self.emitted_event_ids, *self.skipped_event_ids)
        ):
            raise CheckpointContractError("event IDs must be non-empty strings")
        if len(set(self.emitted_event_ids)) != len(self.emitted_event_ids):
            raise CheckpointContractError("emitted event IDs must be unique")
        if len(set(self.skipped_event_ids)) != len(self.skipped_event_ids):
            raise CheckpointContractError("skipped event IDs must be unique")
        if set(self.emitted_event_ids) & set(self.skipped_event_ids):
            raise CheckpointContractError(
                "an event ID cannot be both emitted and skipped"
            )
        _nonnegative_int(self.last_processed_step, "last_processed_step")
        _nonnegative_int(
            self.last_processed_total_tokens, "last_processed_total_tokens"
        )
        object.__setattr__(
            self, "next_thresholds", MappingProxyType(dict(self.next_thresholds))
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "next_thresholds": dict(sorted(self.next_thresholds.items())),
            "emitted_event_ids": list(self.emitted_event_ids),
            "skipped_event_ids": list(self.skipped_event_ids),
            "last_processed_step": self.last_processed_step,
            "last_processed_total_tokens": self.last_processed_total_tokens,
        }

    @classmethod
    def from_dict(cls, value: object) -> EventSchedulerState:
        if not isinstance(value, Mapping) or set(value) != {
            "next_thresholds",
            "emitted_event_ids",
            "skipped_event_ids",
            "last_processed_step",
            "last_processed_total_tokens",
        }:
            raise CheckpointContractError(
                "event scheduler state is incomplete or unknown"
            )
        thresholds = value["next_thresholds"]
        emitted = value["emitted_event_ids"]
        skipped = value["skipped_event_ids"]
        if (
            not isinstance(thresholds, Mapping)
            or not isinstance(emitted, list)
            or not isinstance(skipped, list)
        ):
            raise CheckpointContractError(
                "event scheduler state has invalid collection types"
            )
        if any(not isinstance(item, str) for item in (*emitted, *skipped)):
            raise CheckpointContractError("event IDs must be strings")
        return cls(
            next_thresholds=MappingProxyType(dict(thresholds)),
            emitted_event_ids=tuple(emitted),
            skipped_event_ids=tuple(skipped),
            last_processed_step=_nonnegative_int(
                value["last_processed_step"], "last_processed_step"
            ),
            last_processed_total_tokens=_nonnegative_int(
                value["last_processed_total_tokens"], "last_processed_total_tokens"
            ),
        )


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CheckpointContractError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class EventBatch:
    state_id: str
    optimizer_step: int
    event_ids: tuple[str, ...]
    skipped_event_ids: tuple[str, ...]


class PeriodicEventScheduler:
    """Coalesce crossed periodic thresholds at completed optimizer-step boundaries."""

    def __init__(
        self,
        run_id: str,
        cadences: Mapping[str, int],
        state: EventSchedulerState | None = None,
    ) -> None:
        if not _SAFE_RUN_ID.fullmatch(run_id):
            raise CheckpointContractError("run_id is not a safe identifier")
        if not cadences:
            raise CheckpointContractError(
                "at least one periodic event cadence is required"
            )
        normalized: dict[str, int] = {}
        for name, cadence in cadences.items():
            if (
                not isinstance(name, str)
                or not name
                or isinstance(cadence, bool)
                or not isinstance(cadence, int)
                or cadence <= 0
            ):
                raise CheckpointContractError(
                    "event cadences must be named positive integers"
                )
            normalized[name] = cadence
        self.run_id = run_id
        self.cadences = MappingProxyType(normalized)
        if state is None:
            self.next_thresholds = {
                name: cadence for name, cadence in normalized.items()
            }
            self.emitted: list[str] = []
            self.skipped: list[str] = []
            self.last_processed_step = 0
            self.last_processed_total_tokens = 0
        else:
            if set(state.next_thresholds) != set(normalized):
                raise CheckpointContractError(
                    "resumed event schedule differs from configured event names"
                )
            self.next_thresholds = dict(state.next_thresholds)
            self.emitted = list(state.emitted_event_ids)
            self.skipped = list(state.skipped_event_ids)
            self.last_processed_step = state.last_processed_step
            self.last_processed_total_tokens = state.last_processed_total_tokens

    def state(self) -> EventSchedulerState:
        return EventSchedulerState(
            next_thresholds=MappingProxyType(dict(self.next_thresholds)),
            emitted_event_ids=tuple(self.emitted),
            skipped_event_ids=tuple(self.skipped),
            last_processed_step=self.last_processed_step,
            last_processed_total_tokens=self.last_processed_total_tokens,
        )

    def complete_step(self, optimizer_step: int, total_tokens: int) -> EventBatch:
        if (
            isinstance(optimizer_step, bool)
            or not isinstance(optimizer_step, int)
            or optimizer_step <= 0
            or isinstance(total_tokens, bool)
            or not isinstance(total_tokens, int)
            or total_tokens <= 0
        ):
            raise CheckpointContractError(
                "events are evaluated only after a completed optimizer step"
            )
        if optimizer_step <= self.last_processed_step:
            raise CheckpointContractError(
                "event scheduler cannot process an optimizer step twice or move backward"
            )
        if total_tokens <= self.last_processed_total_tokens:
            raise CheckpointContractError(
                "event scheduler token totals must increase monotonically"
            )
        event_ids: list[str] = []
        skipped_ids: list[str] = []
        already_recorded = set(self.emitted) | set(self.skipped)
        for name in sorted(self.cadences):
            threshold = self.next_thresholds[name]
            crossed: list[int] = []
            while threshold <= total_tokens:
                crossed.append(threshold)
                threshold += self.cadences[name]
            if not crossed:
                continue
            self.next_thresholds[name] = threshold
            for missed in crossed[:-1]:
                event_id = f"{self.run_id}:{name}:{missed}"
                if event_id not in already_recorded:
                    skipped_ids.append(event_id)
                    already_recorded.add(event_id)
            due_id = f"{self.run_id}:{name}:{crossed[-1]}"
            if due_id not in already_recorded:
                event_ids.append(due_id)
                already_recorded.add(due_id)
        self.emitted.extend(event_ids)
        self.skipped.extend(skipped_ids)
        self.last_processed_step = optimizer_step
        self.last_processed_total_tokens = total_tokens
        return EventBatch(
            state_id=f"{self.run_id}:step:{optimizer_step}",
            optimizer_step=optimizer_step,
            event_ids=tuple(event_ids),
            skipped_event_ids=tuple(skipped_ids),
        )


@dataclass(frozen=True)
class EventOutboxState:
    """Checkpointed pending intents and durable results for idempotent dispatch."""

    pending_event_ids: tuple[str, ...] = ()
    completed_event_results: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if not isinstance(self.pending_event_ids, (tuple, list)):
            raise CheckpointContractError("pending event IDs must be a sequence")
        if not isinstance(self.completed_event_results, Mapping):
            raise CheckpointContractError("completed event results must be a mapping")
        object.__setattr__(self, "pending_event_ids", tuple(self.pending_event_ids))
        if any(
            not isinstance(event_id, str) or not event_id
            for event_id in self.pending_event_ids
        ):
            raise CheckpointContractError("pending event IDs must be non-empty strings")
        if len(set(self.pending_event_ids)) != len(self.pending_event_ids):
            raise CheckpointContractError("pending event IDs must be unique")
        for event_id, result_reference in self.completed_event_results.items():
            _require_nonempty_string(event_id, "completed event ID")
            _require_nonempty_string(result_reference, "event result reference")
        if set(self.pending_event_ids) & set(self.completed_event_results):
            raise CheckpointContractError("an event cannot be pending and completed")
        object.__setattr__(
            self,
            "completed_event_results",
            MappingProxyType(dict(self.completed_event_results)),
        )

    def enqueue(self, event_ids: tuple[str, ...]) -> EventOutboxState:
        pending = list(self.pending_event_ids)
        known = set(pending) | set(self.completed_event_results)
        for event_id in event_ids:
            _require_nonempty_string(event_id, "event ID")
            if event_id not in known:
                pending.append(event_id)
                known.add(event_id)
        return EventOutboxState(tuple(pending), self.completed_event_results)

    def acknowledge(self, event_id: str, result_reference: str) -> EventOutboxState:
        _require_nonempty_string(event_id, "event ID")
        _require_nonempty_string(result_reference, "event result reference")
        completed = dict(self.completed_event_results)
        if event_id in completed:
            if completed[event_id] != result_reference:
                raise CheckpointContractError(
                    "event retry returned a different committed result"
                )
            return self
        if event_id not in self.pending_event_ids:
            raise CheckpointContractError(
                "cannot acknowledge an event without pending intent"
            )
        completed[event_id] = result_reference
        pending = tuple(value for value in self.pending_event_ids if value != event_id)
        return EventOutboxState(pending, MappingProxyType(completed))

    def to_dict(self) -> dict[str, object]:
        return {
            "pending_event_ids": list(self.pending_event_ids),
            "completed_event_results": dict(
                sorted(self.completed_event_results.items())
            ),
        }

    @classmethod
    def from_dict(cls, value: object) -> EventOutboxState:
        if not isinstance(value, Mapping) or set(value) != {
            "pending_event_ids",
            "completed_event_results",
        }:
            raise CheckpointContractError("event outbox state is incomplete or unknown")
        pending = value["pending_event_ids"]
        completed = value["completed_event_results"]
        if not isinstance(pending, list) or any(
            not isinstance(item, str) for item in pending
        ):
            raise CheckpointContractError("pending event IDs must be a string list")
        if not isinstance(completed, Mapping) or any(
            not isinstance(event_id, str) or not isinstance(reference, str)
            for event_id, reference in completed.items()
        ):
            raise CheckpointContractError(
                "completed event results must be a string object"
            )
        return cls(
            pending_event_ids=tuple(pending),
            completed_event_results=MappingProxyType(dict(completed)),
        )


def dispatch_pending_events(
    outbox: EventOutboxState,
    *,
    persist: Callable[[EventOutboxState], None],
    commit: Callable[[str], str],
) -> EventOutboxState:
    """Persist intent before at-least-once idempotent sink calls and durable ack."""
    current = outbox
    if not current.pending_event_ids:
        return current
    persist(current)
    for event_id in current.pending_event_ids:
        result_reference = _require_nonempty_string(
            commit(event_id), "event sink result reference"
        )
        current = current.acknowledge(event_id, result_reference)
        persist(current)
    return current


@dataclass(frozen=True)
class CheckpointState:
    identity: CheckpointIdentity
    counters: RunCounters
    scheduler_state: Mapping[str, object]
    sampler_state: Mapping[str, object]
    mixture_state: Mapping[str, object]
    rank_rng_states: Mapping[str, str]
    event_state: EventSchedulerState
    evaluation_references: tuple[str, ...]
    checkpoint_generation: int = 0
    outbox_state: EventOutboxState = field(default_factory=EventOutboxState)

    def __post_init__(self) -> None:
        if not isinstance(self.identity, CheckpointIdentity):
            raise CheckpointContractError("checkpoint identity has an invalid type")
        if not isinstance(self.counters, RunCounters):
            raise CheckpointContractError("checkpoint counters must be RunCounters")
        if not isinstance(self.event_state, EventSchedulerState):
            raise CheckpointContractError("checkpoint event state has an invalid type")
        if not isinstance(self.outbox_state, EventOutboxState):
            raise CheckpointContractError("checkpoint outbox state has an invalid type")
        _require_positive_int(self.counters.optimizer_step, "optimizer_step")
        for name in (
            "total_tokens",
            "input_text_tokens",
            "visual_tokens",
            "output_text_tokens",
            "supervised_output_tokens",
        ):
            _nonnegative_int(getattr(self.counters, name), name)
        if self.counters.total_tokens != (
            self.counters.input_text_tokens
            + self.counters.visual_tokens
            + self.counters.output_text_tokens
        ):
            raise CheckpointContractError("checkpoint token counters do not reconcile")
        if self.counters.supervised_output_tokens > self.counters.output_text_tokens:
            raise CheckpointContractError("supervised tokens exceed output tokens")
        if not isinstance(self.counters.supervised_output_tokens_by_task, Mapping):
            raise CheckpointContractError("per-task token counters must be a mapping")
        task_tokens: dict[str, int] = {}
        for task, count in self.counters.supervised_output_tokens_by_task.items():
            task_tokens[_require_nonempty_string(task, "task token key")] = (
                _nonnegative_int(count, "task token count")
            )
        if sum(task_tokens.values()) != self.counters.supervised_output_tokens:
            raise CheckpointContractError("per-task token totals do not reconcile")
        object.__setattr__(
            self,
            "counters",
            RunCounters(
                optimizer_step=self.counters.optimizer_step,
                total_tokens=self.counters.total_tokens,
                input_text_tokens=self.counters.input_text_tokens,
                visual_tokens=self.counters.visual_tokens,
                output_text_tokens=self.counters.output_text_tokens,
                supervised_output_tokens=self.counters.supervised_output_tokens,
                supervised_output_tokens_by_task=MappingProxyType(task_tokens),
            ),
        )
        _nonnegative_int(self.checkpoint_generation, "checkpoint_generation")
        if self.event_state.last_processed_step > self.counters.optimizer_step:
            raise CheckpointContractError(
                "event progress is ahead of the checkpoint optimizer step"
            )
        if self.event_state.last_processed_total_tokens > self.counters.total_tokens:
            raise CheckpointContractError(
                "event progress is ahead of the checkpoint token count"
            )
        event_ids = set(self.event_state.emitted_event_ids)
        outbox_ids = set(self.outbox_state.pending_event_ids) | set(
            self.outbox_state.completed_event_results
        )
        if not outbox_ids <= event_ids:
            raise CheckpointContractError(
                "outbox contains an event absent from emitted scheduler state"
            )
        for field_name, field_value in (
            ("scheduler_state", self.scheduler_state),
            ("sampler_state", self.sampler_state),
            ("mixture_state", self.mixture_state),
        ):
            if not isinstance(field_value, Mapping):
                raise CheckpointContractError(f"{field_name} must be a mapping")
            _validate_json_value(field_value, field_name)
        if not isinstance(self.rank_rng_states, Mapping):
            raise CheckpointContractError("rank RNG states must be a mapping")
        if any(not isinstance(rank, str) for rank in self.rank_rng_states):
            raise CheckpointContractError("rank RNG state keys must be strings")
        object.__setattr__(
            self, "rank_rng_states", MappingProxyType(dict(self.rank_rng_states))
        )
        if not isinstance(self.evaluation_references, (tuple, list)):
            raise CheckpointContractError("evaluation references must be a sequence")
        for reference in self.evaluation_references:
            _require_nonempty_string(reference, "evaluation reference")
        object.__setattr__(
            self, "scheduler_state", MappingProxyType(dict(self.scheduler_state))
        )
        object.__setattr__(
            self, "sampler_state", MappingProxyType(dict(self.sampler_state))
        )
        object.__setattr__(
            self, "mixture_state", MappingProxyType(dict(self.mixture_state))
        )
        object.__setattr__(
            self, "evaluation_references", tuple(self.evaluation_references)
        )
        expected_ranks = {str(rank) for rank in range(self.identity.world_size)}
        if set(self.rank_rng_states) != expected_ranks:
            raise CheckpointContractError(
                "checkpoint must contain RNG state for every rank"
            )
        if any(
            not isinstance(value, str) or not value
            for value in self.rank_rng_states.values()
        ):
            raise CheckpointContractError(
                "per-rank RNG states must be serialized non-empty strings"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": _CHECKPOINT_SCHEMA_VERSION,
            "identity": self.identity.to_dict(),
            "counters": {
                "optimizer_step": self.counters.optimizer_step,
                "total_tokens": self.counters.total_tokens,
                "input_text_tokens": self.counters.input_text_tokens,
                "visual_tokens": self.counters.visual_tokens,
                "output_text_tokens": self.counters.output_text_tokens,
                "supervised_output_tokens": self.counters.supervised_output_tokens,
                "supervised_output_tokens_by_task": dict(
                    sorted(self.counters.supervised_output_tokens_by_task.items())
                ),
            },
            "scheduler_state": dict(self.scheduler_state),
            "sampler_state": dict(self.sampler_state),
            "mixture_state": dict(self.mixture_state),
            "rank_rng_states": dict(sorted(self.rank_rng_states.items())),
            "event_state": self.event_state.to_dict(),
            "evaluation_references": list(self.evaluation_references),
            "checkpoint_generation": self.checkpoint_generation,
            "outbox_state": self.outbox_state.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: object) -> CheckpointState:
        if not isinstance(value, Mapping):
            raise CheckpointContractError("checkpoint metadata state must be an object")
        expected_fields = {
            "schema_version",
            "identity",
            "counters",
            "scheduler_state",
            "sampler_state",
            "mixture_state",
            "rank_rng_states",
            "event_state",
            "evaluation_references",
            "checkpoint_generation",
            "outbox_state",
        }
        if (
            set(value) != expected_fields
            or isinstance(value["schema_version"], bool)
            or value["schema_version"] != _CHECKPOINT_SCHEMA_VERSION
        ):
            raise CheckpointContractError(
                "checkpoint metadata schema/fields are invalid"
            )
        identity = CheckpointIdentity.from_dict(value["identity"])
        counters_raw = value["counters"]
        if not isinstance(counters_raw, Mapping) or set(counters_raw) != {
            "optimizer_step",
            "total_tokens",
            "input_text_tokens",
            "visual_tokens",
            "output_text_tokens",
            "supervised_output_tokens",
            "supervised_output_tokens_by_task",
        }:
            raise CheckpointContractError(
                "checkpoint token counters are incomplete or unknown"
            )
        task_tokens = counters_raw["supervised_output_tokens_by_task"]
        if not isinstance(task_tokens, Mapping):
            raise CheckpointContractError("per-task token counters must be an object")
        parsed_task_tokens = {
            _require_nonempty_string(task, "task token key"): _nonnegative_int(
                count, "task token count"
            )
            for task, count in task_tokens.items()
        }
        counters = RunCounters(
            optimizer_step=_nonnegative_int(
                counters_raw["optimizer_step"], "optimizer_step"
            ),
            total_tokens=_nonnegative_int(counters_raw["total_tokens"], "total_tokens"),
            input_text_tokens=_nonnegative_int(
                counters_raw["input_text_tokens"], "input_text_tokens"
            ),
            visual_tokens=_nonnegative_int(
                counters_raw["visual_tokens"], "visual_tokens"
            ),
            output_text_tokens=_nonnegative_int(
                counters_raw["output_text_tokens"], "output_text_tokens"
            ),
            supervised_output_tokens=_nonnegative_int(
                counters_raw["supervised_output_tokens"], "supervised_output_tokens"
            ),
            supervised_output_tokens_by_task=MappingProxyType(parsed_task_tokens),
        )
        if not all(
            isinstance(value[key], Mapping)
            for key in (
                "scheduler_state",
                "sampler_state",
                "mixture_state",
                "rank_rng_states",
            )
        ):
            raise CheckpointContractError(
                "checkpoint scheduler/sampler/mixture/RNG fields must be objects"
            )
        rng_states = value["rank_rng_states"]
        if any(
            not isinstance(rank, str) or not isinstance(state, str)
            for rank, state in rng_states.items()
        ):
            raise CheckpointContractError("rank RNG state keys/values must be strings")
        references = value["evaluation_references"]
        if not isinstance(references, list) or any(
            not isinstance(item, str) for item in references
        ):
            raise CheckpointContractError("evaluation references must be a string list")
        return cls(
            identity=identity,
            counters=counters,
            scheduler_state=MappingProxyType(dict(value["scheduler_state"])),
            sampler_state=MappingProxyType(dict(value["sampler_state"])),
            mixture_state=MappingProxyType(dict(value["mixture_state"])),
            rank_rng_states=MappingProxyType(dict(rng_states)),
            event_state=EventSchedulerState.from_dict(value["event_state"]),
            evaluation_references=tuple(references),
            checkpoint_generation=_nonnegative_int(
                value["checkpoint_generation"], "checkpoint_generation"
            ),
            outbox_state=EventOutboxState.from_dict(value["outbox_state"]),
        )


class CheckpointManager:
    """Write immutable step directories; publish the completion marker by rename."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _validate_managed_path(self, checkpoint_path: Path) -> None:
        if self.root.is_symlink() or not self.root.is_dir():
            raise CheckpointContractError(
                "checkpoint manager root must be a real directory"
            )
        if checkpoint_path.is_symlink():
            raise CheckpointContractError("checkpoint path cannot be a symlink")
        try:
            expected_root = self.root.resolve(strict=True)
            actual_parent = checkpoint_path.parent.resolve(strict=True)
        except OSError as error:
            raise CheckpointContractError(
                "checkpoint path or manager root is unavailable"
            ) from error
        if actual_parent != expected_root:
            raise CheckpointContractError(
                "checkpoint path must be directly under the manager root"
            )

    @staticmethod
    def _checkpoint_name(state: CheckpointState) -> str:
        return (
            f"{state.identity.run_id}-step-{state.counters.optimizer_step:012d}-"
            f"gen-{state.checkpoint_generation:08d}-{state.identity.config_sha256[:12]}"
        )

    def save(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        state: CheckpointState,
        *,
        deadline: DeadlineGuard | None = None,
    ) -> Path:
        if deadline is not None:
            deadline.check("before checkpoint save")
        if self.root.is_symlink():
            raise CheckpointContractError("checkpoint root cannot be a symlink")
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.root.is_dir() or self.root.is_symlink():
            raise CheckpointContractError("checkpoint root must be a real directory")
        checkpoint_name = self._checkpoint_name(state)
        target = self.root / checkpoint_name
        if target.exists() or target.is_symlink():
            raise FileExistsError(
                f"immutable checkpoint already exists: {checkpoint_name}"
            )

        staging = Path(tempfile.mkdtemp(prefix=f".{checkpoint_name}.", dir=self.root))
        try:
            tensor_state_path = staging / "training_state.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                tensor_state_path,
            )
            with tensor_state_path.open("rb") as stream:
                os.fsync(stream.fileno())
            tensor_state_sha256 = _sha256_file(tensor_state_path)

            metadata_path = staging / "metadata.json"
            metadata_bytes = _canonical_json(state.to_dict())
            with metadata_path.open("xb") as stream:
                stream.write(metadata_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            metadata_sha256 = hashlib.sha256(metadata_bytes).hexdigest()

            complete_path = staging / "COMPLETE.json"
            completion = {
                "complete": True,
                "metadata_sha256": metadata_sha256,
                "training_state_sha256": tensor_state_sha256,
            }
            with complete_path.open("xb") as stream:
                stream.write(_canonical_json(completion))
                stream.flush()
                os.fsync(stream.fileno())
            if deadline is not None:
                deadline.check("before atomic checkpoint publication")
            staging_fd = os.open(staging, os.O_RDONLY)
            try:
                os.fsync(staging_fd)
            finally:
                os.close(staging_fd)
            os.replace(staging, target)
            directory_fd = os.open(self.root, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            return target
        except BaseException:
            if staging.exists():
                shutil.rmtree(staging)
            raise

    def save_fsdp(
        self,
        model: FullyShardedDataParallel,
        optimizer: Optimizer,
        state: CheckpointState,
        *,
        deadline: DeadlineGuard | None = None,
    ) -> Path:
        """Atomically publish one topology-pinned local-shard bundle collectively."""
        if not distributed.is_initialized():
            raise CheckpointContractError(
                "FSDP checkpoint save requires a process group"
            )
        rank = distributed.get_rank()
        world_size = distributed.get_world_size()
        if world_size != state.identity.world_size:
            raise CheckpointContractError(
                "checkpoint identity differs from FSDP world size"
            )
        if deadline is not None:
            deadline.check("before FSDP checkpoint save")

        metadata_bytes = _canonical_json(state.to_dict())
        metadata_hashes: list[str | None] = [None] * world_size
        distributed.all_gather_object(
            metadata_hashes, hashlib.sha256(metadata_bytes).hexdigest()
        )
        if len(set(metadata_hashes)) != 1:
            raise CheckpointContractError("FSDP ranks disagree on checkpoint metadata")

        target = self.root / self._checkpoint_name(state)
        setup: list[object] = [None]
        if rank == 0:
            try:
                if self.root.is_symlink():
                    raise CheckpointContractError("checkpoint root cannot be a symlink")
                self.root.mkdir(parents=True, exist_ok=True)
                if not self.root.is_dir() or self.root.is_symlink():
                    raise CheckpointContractError(
                        "checkpoint root must be a real directory"
                    )
                if target.exists() or target.is_symlink():
                    raise FileExistsError(
                        f"immutable checkpoint already exists: {target.name}"
                    )
                staging = Path(
                    tempfile.mkdtemp(prefix=f".{target.name}.", dir=self.root)
                )
                setup[0] = {"ok": True, "staging": str(staging)}
            except Exception as error:
                setup[0] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        distributed.broadcast_object_list(setup, src=0)
        setup_result = setup[0]
        if not isinstance(setup_result, Mapping) or setup_result.get("ok") is not True:
            detail = (
                setup_result.get("error", "invalid setup response")
                if isinstance(setup_result, Mapping)
                else "invalid setup response"
            )
            raise CheckpointContractError(f"cannot prepare FSDP checkpoint: {detail}")
        staging = Path(str(setup_result["staging"]))

        local_error: str | None = None
        shard_name = f"training_state_rank_{rank:05d}.pt"
        shard_path = staging / shard_name
        try:
            if deadline is not None:
                deadline.check("before FSDP shard materialization")
            local_state = {
                "format": "fsdp-orig-local-v1",
                "model_state_dict": _fsdp_local_tensors(model),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            with shard_path.open("xb") as stream:
                torch.save(local_state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            if deadline is not None:
                deadline.check("FSDP shard write")
            local_shard = {
                "rank": rank,
                "name": shard_name,
                "sha256": _sha256_file(shard_path),
            }
        except Exception as error:
            local_error = f"rank {rank}: {type(error).__name__}: {error}"
            local_shard = {"rank": rank, "name": shard_name, "sha256": ""}

        shard_results: list[object] = [None] * world_size
        distributed.all_gather_object(shard_results, (local_error, local_shard))
        typed_shard_results: list[tuple[object, object]] = []
        for result in shard_results:
            if not isinstance(result, tuple) or len(result) != 2:
                raise CheckpointContractError("rank shard result is malformed")
            typed_shard_results.append((result[0], result[1]))
        errors = [error for error, _ in typed_shard_results if isinstance(error, str)]
        if any(
            error is not None and not isinstance(error, str)
            for error, _ in typed_shard_results
        ):
            raise CheckpointContractError("rank shard error status is malformed")
        commit_result: list[object] = [None]
        if rank == 0:
            try:
                if errors:
                    raise CheckpointContractError(
                        "; ".join(str(item) for item in errors)
                    )
                shard_manifest: dict[str, str] = {}
                for _, shard in typed_shard_results:
                    if not isinstance(shard, Mapping):
                        raise CheckpointContractError("rank shard metadata is invalid")
                    shard_manifest[str(shard["name"])] = _file_sha256(
                        str(shard["sha256"]), "shard SHA-256"
                    )
                if set(shard_manifest) != {
                    f"training_state_rank_{item:05d}.pt" for item in range(world_size)
                }:
                    raise CheckpointContractError(
                        "FSDP checkpoint rank coverage is incomplete"
                    )
                with (staging / "metadata.json").open("xb") as stream:
                    stream.write(metadata_bytes)
                    stream.flush()
                    os.fsync(stream.fileno())
                completion = {
                    "complete": True,
                    "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
                    "shards": dict(sorted(shard_manifest.items())),
                }
                with (staging / "COMPLETE.json").open("xb") as stream:
                    stream.write(_canonical_json(completion))
                    stream.flush()
                    os.fsync(stream.fileno())
                if deadline is not None:
                    deadline.check("before FSDP checkpoint publication")
                staging_fd = os.open(staging, os.O_RDONLY)
                try:
                    os.fsync(staging_fd)
                finally:
                    os.close(staging_fd)
                os.replace(staging, target)
                root_fd = os.open(self.root, os.O_RDONLY)
                try:
                    os.fsync(root_fd)
                finally:
                    os.close(root_fd)
                commit_result[0] = {"ok": True}
            except Exception as error:
                if staging.exists():
                    shutil.rmtree(staging)
                commit_result[0] = {
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                }
        distributed.broadcast_object_list(commit_result, src=0)
        result = commit_result[0]
        if not isinstance(result, Mapping) or result.get("ok") is not True:
            detail = (
                result.get("error", "invalid commit response")
                if isinstance(result, Mapping)
                else "invalid commit response"
            )
            raise CheckpointContractError(
                f"FSDP checkpoint publication failed: {detail}"
            )
        return target

    def load(
        self,
        checkpoint_path: Path,
        model: nn.Module,
        optimizer: Optimizer,
        *,
        expected_identity: CheckpointIdentity,
        deadline: DeadlineGuard | None = None,
    ) -> CheckpointState:
        if deadline is not None:
            deadline.check("before checkpoint reload")
        self._validate_managed_path(checkpoint_path)
        if not checkpoint_path.is_dir():
            raise CheckpointContractError("checkpoint path must be a real directory")
        metadata_path = checkpoint_path / "metadata.json"
        state_path = checkpoint_path / "training_state.pt"
        complete_path = checkpoint_path / "COMPLETE.json"
        for path in (metadata_path, state_path, complete_path):
            try:
                mode = path.lstat().st_mode
            except OSError as error:
                raise CheckpointContractError(
                    f"checkpoint file is missing: {path.name}"
                ) from error
            if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
                raise CheckpointContractError(
                    f"checkpoint file must be regular, not symlink: {path.name}"
                )

        completion = _read_json(complete_path)
        metadata = _read_json(metadata_path)
        if not isinstance(metadata, Mapping) or any(
            not isinstance(key, str) for key in metadata
        ):
            raise CheckpointContractError(
                "checkpoint metadata must be a string-keyed object"
            )
        if not isinstance(completion, Mapping) or set(completion) != {
            "complete",
            "metadata_sha256",
            "training_state_sha256",
        }:
            raise CheckpointContractError("checkpoint completion marker is invalid")
        if completion.get("complete") is not True:
            raise CheckpointContractError("checkpoint is incomplete")
        metadata_mapping = cast(Mapping[str, object], metadata)
        if hashlib.sha256(
            _canonical_json(metadata_mapping)
        ).hexdigest() != completion.get("metadata_sha256"):
            raise CheckpointContractError(
                "checkpoint metadata integrity digest mismatch"
            )
        if _sha256_file(state_path) != completion.get("training_state_sha256"):
            raise CheckpointContractError(
                "checkpoint tensor-state integrity digest mismatch"
            )

        state = CheckpointState.from_dict(metadata)
        if state.identity != expected_identity:
            if state.identity.world_size != expected_identity.world_size:
                raise CheckpointContractError(
                    "checkpoint topology/world size differs from requested resume"
                )
            raise CheckpointContractError(
                "checkpoint run/model/data/config identity differs from requested resume"
            )
        if state.counters.optimizer_step <= 0:
            raise CheckpointContractError(
                "checkpoint does not contain a completed optimizer update"
            )
        if deadline is not None:
            deadline.check("before loading checkpoint tensor state")
        try:
            tensor_state = torch.load(state_path, map_location="cpu", weights_only=True)
        except (
            OSError,
            RuntimeError,
            ValueError,
            EOFError,
            TypeError,
            pickle.UnpicklingError,
        ) as error:
            raise CheckpointContractError(
                "checkpoint tensor state is corrupt or unsupported"
            ) from error
        if deadline is not None:
            deadline.check("checkpoint tensor load")
        if not isinstance(tensor_state, Mapping) or set(tensor_state) != {
            "model_state_dict",
            "optimizer_state_dict",
        }:
            raise CheckpointContractError(
                "checkpoint tensor payload fields are invalid"
            )
        model_state = tensor_state["model_state_dict"]
        optimizer_state = tensor_state["optimizer_state_dict"]
        if not isinstance(model_state, Mapping) or not isinstance(
            optimizer_state, Mapping
        ):
            raise CheckpointContractError(
                "checkpoint model/optimizer state must be objects"
            )
        current_state = model.state_dict()
        if set(current_state) != set(model_state):
            raise CheckpointContractError("checkpoint model parameter names differ")
        for name, current_tensor in current_state.items():
            saved_tensor = model_state[name]
            if (
                not isinstance(saved_tensor, torch.Tensor)
                or saved_tensor.shape != current_tensor.shape
                or saved_tensor.dtype != current_tensor.dtype
            ):
                raise CheckpointContractError(
                    f"checkpoint model tensor shape/dtype differs: {name}"
                )
        if deadline is not None:
            deadline.check("before applying checkpoint state")
        model_before = {
            name: tensor.detach().clone() for name, tensor in current_state.items()
        }
        optimizer_before = deepcopy(optimizer.state_dict())
        try:
            model.load_state_dict(model_state, strict=True)
            optimizer.load_state_dict(cast(dict[str, Any], dict(optimizer_state)))
            if deadline is not None:
                deadline.check("checkpoint state application")
        except DeadlineExceeded:
            model.load_state_dict(model_before, strict=True)
            optimizer.load_state_dict(optimizer_before)
            raise
        except (RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
            model.load_state_dict(model_before, strict=True)
            optimizer.load_state_dict(optimizer_before)
            raise CheckpointContractError(
                "checkpoint state is incompatible with model/optimizer"
            ) from error
        return state

    def load_fsdp(
        self,
        checkpoint_path: Path,
        model: FullyShardedDataParallel,
        optimizer: Optimizer,
        *,
        expected_identity: CheckpointIdentity,
        deadline: DeadlineGuard | None = None,
    ) -> CheckpointState:
        """Restore the calling rank's shard; resume is pinned to the same topology."""
        if not distributed.is_initialized():
            raise CheckpointContractError(
                "FSDP checkpoint load requires a process group"
            )
        if deadline is not None:
            deadline.check("before FSDP checkpoint reload")
        self._validate_managed_path(checkpoint_path)
        rank = distributed.get_rank()
        world_size = distributed.get_world_size()
        if world_size != expected_identity.world_size:
            raise CheckpointContractError(
                "resume topology differs from checkpoint identity"
            )
        metadata_path = checkpoint_path / "metadata.json"
        complete_path = checkpoint_path / "COMPLETE.json"
        for path in (metadata_path, complete_path):
            try:
                mode = path.lstat().st_mode
            except OSError as error:
                raise CheckpointContractError(
                    f"FSDP checkpoint file is missing: {path.name}"
                ) from error
            if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
                raise CheckpointContractError(
                    f"FSDP checkpoint file must be regular, not symlink: {path.name}"
                )

        completion = _read_json(complete_path)
        metadata = _read_json(metadata_path)
        if not isinstance(metadata, Mapping) or any(
            not isinstance(key, str) for key in metadata
        ):
            raise CheckpointContractError("FSDP metadata must be a string-keyed object")
        if not isinstance(completion, Mapping) or set(completion) != {
            "complete",
            "metadata_sha256",
            "shards",
        }:
            raise CheckpointContractError("FSDP completion marker is invalid")
        if completion.get("complete") is not True:
            raise CheckpointContractError("FSDP checkpoint is incomplete")
        metadata_digest = completion.get("metadata_sha256")
        if not isinstance(metadata_digest, str) or not _SHA256.fullmatch(
            metadata_digest
        ):
            raise CheckpointContractError("FSDP metadata digest is invalid")
        metadata_mapping = cast(Mapping[str, object], metadata)
        if (
            hashlib.sha256(_canonical_json(metadata_mapping)).hexdigest()
            != metadata_digest
        ):
            raise CheckpointContractError("FSDP metadata integrity digest mismatch")
        state = CheckpointState.from_dict(metadata)
        if state.identity != expected_identity:
            if state.identity.world_size != expected_identity.world_size:
                raise CheckpointContractError("checkpoint topology/world size differs")
            raise CheckpointContractError(
                "checkpoint run/model/data/config identity differs from requested resume"
            )
        if state.counters.optimizer_step <= 0:
            raise CheckpointContractError(
                "checkpoint has no completed optimizer update"
            )
        shards = completion.get("shards")
        expected_names = {
            f"training_state_rank_{item:05d}.pt" for item in range(world_size)
        }
        if not isinstance(shards, Mapping) or set(shards) != expected_names:
            raise CheckpointContractError("FSDP checkpoint shard inventory is invalid")
        shard_name = f"training_state_rank_{rank:05d}.pt"
        shard_path = checkpoint_path / shard_name
        try:
            mode = shard_path.lstat().st_mode
        except OSError as error:
            raise CheckpointContractError("FSDP rank shard is missing") from error
        if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
            raise CheckpointContractError("FSDP rank shard must be a regular file")
        shard_digest = shards[shard_name]
        if not isinstance(shard_digest, str) or not _SHA256.fullmatch(shard_digest):
            raise CheckpointContractError("FSDP rank shard digest is invalid")
        if _sha256_file(shard_path) != shard_digest:
            raise CheckpointContractError("FSDP rank shard integrity digest mismatch")
        if deadline is not None:
            deadline.check("before loading FSDP rank shard")
        try:
            tensor_state = torch.load(shard_path, map_location="cpu", weights_only=True)
        except (
            OSError,
            RuntimeError,
            ValueError,
            EOFError,
            TypeError,
            pickle.UnpicklingError,
        ) as error:
            raise CheckpointContractError(
                "FSDP rank shard is corrupt or unsupported"
            ) from error
        if not isinstance(tensor_state, Mapping) or set(tensor_state) != {
            "format",
            "model_state_dict",
            "optimizer_state_dict",
        }:
            raise CheckpointContractError(
                "FSDP tensor shard payload fields are invalid"
            )
        if tensor_state["format"] != "fsdp-orig-local-v1":
            raise CheckpointContractError("unsupported FSDP local tensor format")
        model_state = tensor_state["model_state_dict"]
        optimizer_state = tensor_state["optimizer_state_dict"]
        if not isinstance(model_state, Mapping) or not isinstance(
            optimizer_state, Mapping
        ):
            raise CheckpointContractError("FSDP model/optimizer shard must be mappings")
        model_before = _fsdp_local_tensors(model)
        optimizer_before = deepcopy(optimizer.state_dict())
        try:
            _apply_fsdp_local_tensors(model, model_state)
            optimizer.load_state_dict(cast(dict[str, Any], dict(optimizer_state)))
            if deadline is not None:
                deadline.check("FSDP checkpoint state application")
        except DeadlineExceeded:
            _apply_fsdp_local_tensors(model, model_before)
            optimizer.load_state_dict(optimizer_before)
            raise
        except (RuntimeError, ValueError, KeyError, TypeError, IndexError) as error:
            _apply_fsdp_local_tensors(model, model_before)
            optimizer.load_state_dict(optimizer_before)
            raise CheckpointContractError(
                "FSDP shard is incompatible with model/optimizer"
            ) from error
        return state
