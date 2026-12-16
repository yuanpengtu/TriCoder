"""Hash-pinned, audited map-style training data and deterministic token mixing."""

from __future__ import annotations

import hashlib
import json
import os
import random
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from tricoder.data.schema import NormalizedExample, Split, Task, TokenCounts
from tricoder.training.feedback.sft import (
    PREPROCESSING_VERSION as FEEDBACK_SFT_VERSION,
    validate_feedback_sft_record,
)
from tricoder.training.sft.batches import ProcessedExample, TrainingBatch
from tricoder.training.sft.collator import collate_processed_examples
from tricoder.training.sft.manifest import (
    ApprovedIsolationProfile,
    iter_training_manifest,
    load_processor_inventory,
    manifest_file_sha256,
    ProcessorTokenInventoryEntry,
    TrainingManifestEntry,
    validate_processor_inventory,
)
from tricoder.training.sft.processor import QwenVLProcessorAdapter
from tricoder.training.sft.runtime_config import RuntimeRunConfig
from torch.utils.data import Dataset


_TASK_GROUP = {
    Task.TEXT_TO_3D: "3d",
    Task.IMAGE_TO_3D: "3d",
    Task.TWO_D_DIRECT: "vinci_2d",
    Task.TWO_D_REFINEMENT: "vinci_2d",
    Task.TWO_D_MULTI_TURN: "vinci_2d",
}


class TrainingDatasetError(ValueError):
    """A pinned manifest or processor output violates the training contract."""


@dataclass(frozen=True)
class IndexedTrainingRow:
    offset: int
    length: int
    line_sha256: str
    sample_id: str
    task: Task
    token_counts: TokenCounts


def _json_without_duplicate_keys(line: str, line_number: int) -> object:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise TrainingDatasetError(
                    f"duplicate JSON field {key!r} at manifest line {line_number}"
                )
            result[key] = value
        return result

    try:
        return json.loads(line, object_pairs_hook=unique_pairs)
    except json.JSONDecodeError as error:
        raise TrainingDatasetError(
            f"invalid JSON at manifest line {line_number}"
        ) from error


def _manifest_entries(
    train_path: Path,
    validation_path: Path,
    *,
    approved_profile: ApprovedIsolationProfile,
    profile_sha256: str,
    dataset_root: Path | None = None,
) -> Iterable[TrainingManifestEntry]:
    for path, split in ((train_path, Split.TRAIN), (validation_path, Split.VALIDATION)):
        for entry in iter_training_manifest(
            path,
            expected_split=split,
            approved_profile=approved_profile,
            expected_profile_sha256=profile_sha256,
        ):
            _feedback_preflight(entry.record, dataset_root)
            yield entry


def _feedback_preflight(record: NormalizedExample, dataset_root: Path | None) -> None:
    if (
        record.task is Task.TWO_D_MULTI_TURN
        and record.preprocessing_version != FEEDBACK_SFT_VERSION
    ):
        raise TrainingDatasetError(
            "multi-turn 2D examples require a pinned feedback-SFT opt-in"
        )
    if record.preprocessing_version == FEEDBACK_SFT_VERSION:
        if dataset_root is None:
            raise TrainingDatasetError(
                "feedback-SFT preflight requires its exact data root"
            )
        try:
            validate_feedback_sft_record(record, dataset_root)
        except ValueError as error:
            raise TrainingDatasetError(
                "feedback-SFT provenance preflight failed"
            ) from error


def validate_runtime_data(
    *,
    train_path: Path,
    train_sha256: str,
    validation_path: Path,
    validation_sha256: str,
    inventory_path: Path,
    inventory_sha256: str,
    processor_revision: str,
    preprocessing_fingerprint: str,
    approved_profile: ApprovedIsolationProfile,
    profile_sha256: str,
    dataset_root: Path | None = None,
) -> int:
    """Verify pinned files and exact processor-inventory coverage before training."""
    for path, expected, name in (
        (train_path, train_sha256, "train manifest"),
        (validation_path, validation_sha256, "validation manifest"),
        (inventory_path, inventory_sha256, "processor inventory"),
    ):
        if manifest_file_sha256(path) != expected:
            raise TrainingDatasetError(f"{name} digest differs from resolved config")
    entries = _manifest_entries(
        train_path,
        validation_path,
        approved_profile=approved_profile,
        profile_sha256=profile_sha256,
        dataset_root=dataset_root,
    )
    inventory = load_processor_inventory(inventory_path)
    return validate_processor_inventory(
        entries,
        inventory,
        processor_revision=processor_revision,
        preprocessing_fingerprint=preprocessing_fingerprint,
    )


class ManifestTrainingDataset(Dataset[NormalizedExample]):
    """Random-access JSONL training manifest with a verified per-line index."""

    def __init__(
        self,
        manifest_path: Path,
        *,
        expected_manifest_sha256: str,
        inventory_path: Path,
        processor_revision: str,
        preprocessing_fingerprint: str,
        dataset_root: Path,
        approved_profile: ApprovedIsolationProfile,
        profile_sha256: str,
        context_length: int,
        max_image_count: int,
        max_image_tokens: int,
        expected_split: Split = Split.TRAIN,
    ) -> None:
        if expected_split not in (Split.TRAIN, Split.VALIDATION):
            raise TrainingDatasetError(
                "training dataset reader supports train or validation only"
            )
        if manifest_path.is_symlink() or inventory_path.is_symlink():
            raise TrainingDatasetError(
                "manifest and inventory paths cannot be symlinks"
            )
        if dataset_root.is_symlink() or not dataset_root.is_dir():
            raise TrainingDatasetError("dataset root must be a non-symlink directory")
        manifest_stat = manifest_path.stat(follow_symlinks=False)
        if not stat.S_ISREG(manifest_stat.st_mode):
            raise TrainingDatasetError("training manifest must be a regular file")
        manifest_identity = (manifest_stat.st_dev, manifest_stat.st_ino)
        if manifest_file_sha256(manifest_path) != expected_manifest_sha256:
            raise TrainingDatasetError(
                "train manifest digest differs from resolved config"
            )
        inventory_by_id: dict[str, ProcessorTokenInventoryEntry] = {}
        for inventory_entry in load_processor_inventory(inventory_path):
            if inventory_entry.split is expected_split:
                if inventory_entry.sample_id in inventory_by_id:
                    raise TrainingDatasetError(
                        f"processor inventory has duplicate {expected_split.value} IDs"
                    )
                if inventory_entry.processor_revision != processor_revision:
                    raise TrainingDatasetError(
                        "processor inventory revision differs from resolved config"
                    )
                if (
                    inventory_entry.preprocessing_fingerprint
                    != preprocessing_fingerprint
                ):
                    raise TrainingDatasetError(
                        "processor inventory preprocessing fingerprint differs from resolved config"
                    )
                if (
                    inventory_entry.token_counts.total <= 0
                    or inventory_entry.token_counts.supervised_output <= 0
                ):
                    raise TrainingDatasetError(
                        "processor inventory contains empty supervised tokens"
                    )
                inventory_by_id[inventory_entry.sample_id] = inventory_entry

        entry_iter = iter_training_manifest(
            manifest_path,
            expected_split=expected_split,
            approved_profile=approved_profile,
            expected_profile_sha256=profile_sha256,
        )
        rows: list[IndexedTrainingRow] = []
        sample_ids: set[str] = set()
        offset = 0
        with manifest_path.open("rb") as stream:
            indexed_stat = os.fstat(stream.fileno())
            if (indexed_stat.st_dev, indexed_stat.st_ino) != manifest_identity:
                raise TrainingDatasetError("manifest changed while indexing")
            line_number = 0
            while True:
                raw_line = stream.readline()
                if not raw_line:
                    break
                line_number += 1
                start = offset
                offset += len(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    entry = next(entry_iter)
                except StopIteration as error:
                    raise TrainingDatasetError(
                        "manifest iterator ended before file"
                    ) from error
                raw_text = raw_line.decode("utf-8")
                indexed_entry = TrainingManifestEntry.from_dict(
                    _json_without_duplicate_keys(raw_text, line_number)
                )
                if indexed_entry.record.sample_id != entry.record.sample_id:
                    raise TrainingDatasetError("manifest changed while indexing")
                record = entry.record
                if record.sample_id in sample_ids:
                    raise TrainingDatasetError(
                        "training manifest has duplicate sample IDs"
                    )
                sample_ids.add(record.sample_id)
                inventory_entry = inventory_by_id.get(record.sample_id)
                if inventory_entry is None:
                    raise TrainingDatasetError(
                        f"processor inventory is missing training row {record.sample_id}"
                    )
                if inventory_entry.task is not record.task:
                    raise TrainingDatasetError(
                        "processor inventory task differs from manifest"
                    )
                counts = inventory_entry.token_counts
                if counts.total > context_length:
                    raise TrainingDatasetError(
                        f"{record.sample_id} exceeds the frozen context length"
                    )
                if len(record.image_paths) > max_image_count:
                    raise TrainingDatasetError(
                        f"{record.sample_id} exceeds the frozen image-count limit"
                    )
                if counts.visual > max_image_tokens:
                    raise TrainingDatasetError(
                        f"{record.sample_id} exceeds the frozen image-token limit"
                    )
                _feedback_preflight(record, dataset_root)
                if record.task not in _TASK_GROUP:
                    raise TrainingDatasetError(f"unsupported task {record.task.value}")
                rows.append(
                    IndexedTrainingRow(
                        offset=start,
                        length=len(raw_line),
                        line_sha256=hashlib.sha256(raw_line).hexdigest(),
                        sample_id=record.sample_id,
                        task=record.task,
                        token_counts=counts,
                    )
                )
        try:
            next(entry_iter)
        except StopIteration:
            pass
        else:
            raise TrainingDatasetError(
                "manifest iterator contains rows absent from file"
            )
        if manifest_file_sha256(manifest_path) != expected_manifest_sha256:
            raise TrainingDatasetError("train manifest changed while indexing")
        if not rows:
            raise TrainingDatasetError("training manifest contains no train rows")
        if {row.sample_id for row in rows} != set(inventory_by_id):
            raise TrainingDatasetError(
                "train processor inventory has extra/missing rows"
            )
        self.path = manifest_path.resolve(strict=True)
        self.dataset_root = dataset_root.resolve(strict=True)
        self.expected_split = expected_split
        self.processor_revision = processor_revision
        self.preprocessing_fingerprint = preprocessing_fingerprint
        self.expected_manifest_sha256 = expected_manifest_sha256
        self.rows = tuple(rows)
        self._manifest_identity = manifest_identity
        self._fd: int | None = None
        self._open_manifest()

    def _open_manifest(self) -> int:
        if self._fd is not None:
            return self._fd
        try:
            fd = os.open(
                self.path,
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0),
            )
        except OSError as error:
            raise TrainingDatasetError(
                "training manifest cannot be reopened after preflight"
            ) from error
        try:
            opened_stat = os.fstat(fd)
            if (
                not stat.S_ISREG(opened_stat.st_mode)
                or (opened_stat.st_dev, opened_stat.st_ino) != self._manifest_identity
            ):
                raise TrainingDatasetError(
                    "training manifest file identity changed after preflight"
                )
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return fd

    def __getstate__(self) -> dict[str, object]:
        # Spawned workers must open their own verified descriptor. Serializing
        # must not close the descriptor still owned by the parent dataset.
        state = self.__dict__.copy()
        state["_fd"] = None
        return state

    def close(self) -> None:
        """Release this reader's descriptor; subsequent access verifies a reopen."""
        fd = getattr(self, "_fd", None)
        self._fd = None
        if fd is not None:
            os.close(fd)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> NormalizedExample:
        row = self.rows[index]
        raw = os.pread(self._open_manifest(), row.length, row.offset)
        if len(raw) != row.length or hashlib.sha256(raw).hexdigest() != row.line_sha256:
            raise TrainingDatasetError("training manifest row changed after preflight")
        entry = TrainingManifestEntry.from_dict(
            _json_without_duplicate_keys(raw.decode("utf-8"), index + 1)
        )
        if (
            entry.record.sample_id != row.sample_id
            or entry.record.split is not self.expected_split
        ):
            raise TrainingDatasetError("indexed row identity/split changed")
        return entry.record

    def __del__(self) -> None:
        try:
            self.close()
        except OSError:
            pass

    def processed_example(
        self,
        index: int,
        *,
        processor: QwenVLProcessorAdapter,
    ) -> ProcessedExample:
        record = self[index]
        processed = processor.process(record)
        expected = self.rows[index].token_counts
        if processed.token_counts != expected:
            raise TrainingDatasetError(
                f"processor output differs from pinned inventory for {record.sample_id}"
            )
        if processed.processor_revision != self.processor_revision:
            raise TrainingDatasetError(
                "runtime processor revision differs from inventory"
            )
        return processed


class TokenMixtureBatchStream:
    """Deterministic token-weighted global sampling with rank-strided batches."""

    def __init__(
        self,
        dataset: ManifestTrainingDataset,
        *,
        run: RuntimeRunConfig,
        seed: int,
        world_size: int,
        rank: int,
        microbatch_size: int,
        gradient_accumulation_steps: int,
        context_length: int,
        pad_token_id: int,
        processor: QwenVLProcessorAdapter,
    ) -> None:
        if world_size <= 0 or rank < 0 or rank >= world_size:
            raise ValueError("invalid distributed sampler rank/world_size")
        if dataset.expected_split is not Split.TRAIN:
            raise TrainingDatasetError("optimizer sampling requires the train split")
        if microbatch_size <= 0 or gradient_accumulation_steps <= 0:
            raise ValueError("batch and accumulation sizes must be positive")
        self.dataset = dataset
        self.run = run
        self.seed = seed
        self.world_size = world_size
        self.rank = rank
        self.microbatch_size = microbatch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.context_length = context_length
        self.pad_token_id = pad_token_id
        self.processor = processor
        self.indices_by_task: dict[Task, list[int]] = {}
        self.mean_supervised_tokens: dict[Task, float] = {}
        for index, row in enumerate(dataset.rows):
            if run.mixture[_TASK_GROUP[row.task]] > 0:
                self.indices_by_task.setdefault(row.task, []).append(index)
        if not self.indices_by_task:
            raise TrainingDatasetError("selected mixture has no active train rows")
        if set(run.task_weights) != set(self.indices_by_task):
            missing = sorted(
                task.value for task in set(self.indices_by_task) - set(run.task_weights)
            )
            extra = sorted(
                task.value for task in set(run.task_weights) - set(self.indices_by_task)
            )
            raise TrainingDatasetError(
                f"task weights must exactly cover active train tasks: missing={missing}, extra={extra}"
            )
        for task, indices in self.indices_by_task.items():
            self.mean_supervised_tokens[task] = sum(
                dataset.rows[index].token_counts.supervised_output for index in indices
            ) / len(indices)
        self.epochs = {task: 0 for task in self.indices_by_task}
        self.cursors = {task: 0 for task in self.indices_by_task}
        self.orders = {task: self._make_order(task, 0) for task in self.indices_by_task}
        self.next_update = 0
        self.task_draw_weights = self._compute_task_draw_weights()

    def _compute_task_draw_weights(self) -> dict[Task, float]:
        by_group: dict[str, list[Task]] = {"3d": [], "vinci_2d": []}
        for task in self.indices_by_task:
            by_group[_TASK_GROUP[task]].append(task)
        result: dict[Task, float] = {}
        for group, tasks in by_group.items():
            if not tasks:
                if self.run.mixture[group] > 0:
                    raise TrainingDatasetError(
                        f"positive mixture group {group} has no train rows"
                    )
                continue
            if self.run.mixture[group] == 0:
                raise TrainingDatasetError(
                    f"zero-weight mixture group {group} has active rows"
                )
            total_task_weight = sum(self.run.task_weights[task] for task in tasks)
            for task in tasks:
                target_token_share = (
                    self.run.mixture[group]
                    * self.run.task_weights[task]
                    / total_task_weight
                )
                result[task] = target_token_share / self.mean_supervised_tokens[task]
        total = sum(result.values())
        return {task: value / total for task, value in result.items()}

    def _make_order(self, task: Task, epoch: int) -> list[int]:
        order = list(self.indices_by_task[task])
        digest = hashlib.sha256(f"{self.seed}:{task.value}:{epoch}".encode()).digest()
        random.Random(int.from_bytes(digest[:8], "big")).shuffle(order)
        return order

    def _draw(self, task: Task, selected: set[int]) -> int:
        while True:
            if len(selected.intersection(self.indices_by_task[task])) == len(
                self.indices_by_task[task]
            ):
                raise TrainingDatasetError(
                    f"task {task.value} has no unique sample left in this optimizer update"
                )
            cursor = self.cursors[task]
            order = self.orders[task]
            if cursor >= len(order):
                epoch = self.epochs[task] + 1
                self.epochs[task] = epoch
                self.cursors[task] = 0
                self.orders[task] = self._make_order(task, epoch)
                continue
            self.cursors[task] = cursor + 1
            index = order[cursor]
            if index not in selected:
                return index

    def next_microbatches(self) -> tuple[TrainingBatch, ...]:
        global_examples = (
            self.microbatch_size * self.gradient_accumulation_steps * self.world_size
        )
        if global_examples > sum(
            len(indices) for indices in self.indices_by_task.values()
        ):
            raise TrainingDatasetError(
                "one optimizer update requires more unique examples than active train rows"
            )
        rng = random.Random(self.seed + self.next_update * 1_000_003)
        selected: set[int] = set()
        global_indices: list[int] = []
        for _ in range(global_examples):
            available = [
                task
                for task, rows in self.indices_by_task.items()
                if len(selected.intersection(rows)) < len(rows)
            ]
            weights = [self.task_draw_weights[task] for task in available]
            task = rng.choices(available, weights=weights, k=1)[0]
            index = self._draw(task, selected)
            selected.add(index)
            global_indices.append(index)
        rank_indices = global_indices[self.rank :: self.world_size]
        microbatches: list[TrainingBatch] = []
        for start in range(0, len(rank_indices), self.microbatch_size):
            processed = [
                self.dataset.processed_example(index, processor=self.processor)
                for index in rank_indices[start : start + self.microbatch_size]
            ]
            microbatches.append(
                collate_processed_examples(
                    processed,
                    expected_processor_revision=self.processor_revision,
                    context_length=self.context_length,
                    pad_token_id=self.pad_token_id,
                )
            )
        self.next_update += 1
        return tuple(microbatches)

    @property
    def processor_revision(self) -> str:
        return self.processor.processor_revision

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "seed": self.seed,
            "next_update": self.next_update,
            "epochs": {task.value: epoch for task, epoch in self.epochs.items()},
            "cursors": {task.value: cursor for task, cursor in self.cursors.items()},
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = {"schema_version", "seed", "next_update", "epochs", "cursors"}
        if set(state) != expected or state.get("schema_version") != 1:
            raise TrainingDatasetError("sampler checkpoint schema differs")
        if state.get("seed") != self.seed:
            raise TrainingDatasetError("sampler checkpoint seed differs")
        next_update = state.get("next_update")
        if (
            isinstance(next_update, bool)
            or not isinstance(next_update, int)
            or next_update < 0
        ):
            raise TrainingDatasetError("sampler next_update must be non-negative")
        epoch_values = state.get("epochs")
        cursor_values = state.get("cursors")
        if not isinstance(epoch_values, Mapping) or not isinstance(
            cursor_values, Mapping
        ):
            raise TrainingDatasetError("sampler epochs/cursors must be objects")
        expected_names = {task.value for task in self.indices_by_task}
        if set(epoch_values) != expected_names or set(cursor_values) != expected_names:
            raise TrainingDatasetError(
                "sampler task set differs from the active manifest"
            )
        for task in self.indices_by_task:
            epoch = epoch_values[task.value]
            cursor = cursor_values[task.value]
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in (epoch, cursor)
            ):
                raise TrainingDatasetError("sampler cursor values must be non-negative")
            if cursor > len(self.indices_by_task[task]):
                raise TrainingDatasetError(
                    "sampler cursor exceeds its deterministic epoch order"
                )
            self.epochs[task] = epoch
            self.cursors[task] = cursor
            self.orders[task] = self._make_order(task, epoch)
        self.next_update = next_update
