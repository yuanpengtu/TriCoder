"""Processor outputs and padded model-ready batch contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Mapping

from tricoder.data.schema import NormalizedExample, Split, Task, TokenCounts
from torch import Tensor


IGNORE_INDEX = -100


@dataclass(frozen=True)
class ProcessedExample:
    example: NormalizedExample
    processor_revision: str
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    labels: tuple[int, ...]
    image_payloads: tuple[object, ...]
    image_paths: tuple[str, ...]
    image_message_indices: tuple[int, ...]
    token_counts: TokenCounts
    model_inputs: Mapping[str, object] = field(
        default_factory=lambda: MappingProxyType({})
    )
    feedback_sft_contract_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.processor_revision or not self.processor_revision.strip():
            raise ValueError("processed example requires a pinned processor revision")
        if not self.input_ids or len(self.input_ids) != len(self.attention_mask):
            raise ValueError(
                "processor output requires equally sized non-empty IDs/mask"
            )
        if len(self.input_ids) != len(self.labels):
            raise ValueError("processor output IDs and labels must have equal lengths")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in self.input_ids
        ):
            raise ValueError("input_ids must contain non-negative integers")
        if any(
            isinstance(mask, bool) or not isinstance(mask, int) or mask not in (0, 1)
            for mask in self.attention_mask
        ):
            raise ValueError("attention_mask values must be zero or one")
        if any(mask != 1 for mask in self.attention_mask):
            raise ValueError("processor output must not be pre-padded")
        if any(
            isinstance(label, bool)
            or not isinstance(label, int)
            or (label != IGNORE_INDEX and label < 0)
            for label in self.labels
        ):
            raise ValueError("labels must be token IDs or the ignore index")
        if any(
            label != IGNORE_INDEX and label != input_id
            for label, input_id in zip(self.labels, self.input_ids)
        ):
            raise ValueError(
                "supervised labels must equal their corresponding input IDs"
            )
        if len(self.image_payloads) != len(self.image_paths) or len(
            self.image_paths
        ) != len(self.image_message_indices):
            raise ValueError("image payloads, paths, and message indices must align")
        if not isinstance(self.model_inputs, Mapping) or any(
            not isinstance(key, str) for key in self.model_inputs
        ):
            raise TypeError("model_inputs must be a string-keyed mapping")
        model_inputs = dict(self.model_inputs)
        allowed_model_inputs = {
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
        }
        if set(model_inputs) - allowed_model_inputs:
            raise ValueError("processor returned unsupported model_inputs")
        visual_keys = {"pixel_values", "image_grid_thw"}
        if self.image_paths and not visual_keys.issubset(model_inputs):
            raise ValueError(
                "image examples must preserve processor pixel_values and image_grid_thw"
            )
        if bool(visual_keys & set(model_inputs)) != bool(self.image_paths):
            raise ValueError(
                "visual model_inputs and image paths must be present together"
            )
        mm_token_type_ids = model_inputs.get("mm_token_type_ids")
        if mm_token_type_ids is not None and (
            not isinstance(mm_token_type_ids, Tensor)
            or mm_token_type_ids.ndim != 1
            or mm_token_type_ids.shape[0] != len(self.input_ids)
        ):
            raise ValueError("mm_token_type_ids must align with the input sequence")
        object.__setattr__(self, "model_inputs", MappingProxyType(model_inputs))
        if self.feedback_sft_contract_sha256 is not None and (
            not isinstance(self.feedback_sft_contract_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.feedback_sft_contract_sha256)
        ):
            raise ValueError("processed feedback-SFT proof must be an explicit SHA-256")

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        # Mapping proxies enforce immutability but are not pickleable themselves.
        # Keep tensors intact for Torch worker IPC and rebuild the checked record.
        return (
            ProcessedExample,
            tuple(
                dict(self.model_inputs)
                if item.name == "model_inputs"
                else getattr(self, item.name)
                for item in fields(self)
            ),
        )


@dataclass(frozen=True)
class ImageBatchReference:
    sample_index: int
    sample_id: str
    message_index: int
    image_path: str
    payload_index: int


@dataclass(frozen=True)
class TrainingBatch:
    split: Split
    processor_revision: str
    sample_ids: tuple[str, ...]
    tasks: tuple[Task, ...]
    input_ids: tuple[tuple[int, ...], ...]
    attention_mask: tuple[tuple[int, ...], ...]
    labels: tuple[tuple[int, ...], ...]
    image_payloads: tuple[object, ...]
    image_references: tuple[ImageBatchReference, ...]
    token_counts: TokenCounts
    token_counts_by_task: Mapping[Task, TokenCounts]
    model_inputs: Mapping[str, object] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        batch_size = len(self.sample_ids)
        if batch_size == 0 or len(self.tasks) != batch_size:
            raise ValueError(
                "training batch requires aligned non-empty sample/task lists"
            )
        if not (
            len(self.input_ids)
            == len(self.attention_mask)
            == len(self.labels)
            == batch_size
        ):
            raise ValueError("batch model inputs must have equal batch dimensions")
        widths = {len(row) for row in self.input_ids}
        if len(widths) != 1:
            raise ValueError("batch input rows must be padded to one common width")
        if any(
            len(ids) != len(mask) or len(ids) != len(labels)
            for ids, mask, labels in zip(
                self.input_ids, self.attention_mask, self.labels
            )
        ):
            raise ValueError("input IDs, attention masks, and labels must align")
        if not isinstance(self.token_counts_by_task, Mapping):
            raise TypeError("token_counts_by_task must be a mapping")
        if not isinstance(self.model_inputs, Mapping) or any(
            not isinstance(key, str) for key in self.model_inputs
        ):
            raise TypeError("batch model_inputs must be a string-keyed mapping")
        model_inputs = dict(self.model_inputs)
        allowed_model_inputs = {
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
        }
        if set(model_inputs) - allowed_model_inputs:
            raise ValueError("batch contains unsupported processor model_inputs")
        visual_keys = {"pixel_values", "image_grid_thw"}
        if bool(visual_keys & set(model_inputs)) != bool(self.image_payloads):
            raise ValueError("batch visual tensors require aligned image references")
        object.__setattr__(self, "model_inputs", MappingProxyType(model_inputs))
        totals = {
            name: sum(
                getattr(counts, name) for counts in self.token_counts_by_task.values()
            )
            for name in ("input_text", "visual", "output_text", "supervised_output")
        }
        if any(totals[name] != getattr(self.token_counts, name) for name in totals):
            raise ValueError("per-task token counts do not sum to batch token counts")
        object.__setattr__(
            self,
            "token_counts_by_task",
            MappingProxyType(dict(self.token_counts_by_task)),
        )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (
            TrainingBatch,
            tuple(
                dict(getattr(self, item.name))
                if item.name in {"model_inputs", "token_counts_by_task"}
                else getattr(self, item.name)
                for item in fields(self)
            ),
        )
