"""Lossless text/image collation with assistant-only labels and no truncation."""

from __future__ import annotations

from typing import Sequence

import torch
from tricoder.data.schema import MessageRole, Split, Task, TokenCounts
from tricoder.training.feedback.sft import (
    PREPROCESSING_VERSION as FEEDBACK_SFT_VERSION,
)
from tricoder.training.sft.batches import (
    IGNORE_INDEX,
    ImageBatchReference,
    ProcessedExample,
    TrainingBatch,
)
from torch import Tensor


_SUPPORTED_TASKS = {
    Task.TEXT_TO_3D,
    Task.IMAGE_TO_3D,
    Task.TWO_D_DIRECT,
    Task.TWO_D_REFINEMENT,
}


def _validate_single_turn(sample: ProcessedExample) -> None:
    example = sample.example
    feedback = example.preprocessing_version == FEEDBACK_SFT_VERSION
    if example.task not in _SUPPORTED_TASKS and not (
        feedback and example.task is Task.TWO_D_MULTI_TURN
    ):
        raise ValueError(f"unsupported training task format: {example.task.value}")
    messages = example.messages
    if feedback:
        if (
            not sample.feedback_sft_contract_sha256
            or sample.feedback_sft_contract_sha256
            != example.content_hashes.get("feedback_contract_sha256")
        ):
            raise ValueError("feedback SFT requires the processor's exact replay proof")
        prefix_count = 2 if messages[0].role is MessageRole.SYSTEM else 1
        prefix_roles = [message.role for message in messages[:prefix_count]]
        if prefix_roles != (
            [MessageRole.SYSTEM, MessageRole.USER]
            if prefix_count == 2
            else [MessageRole.USER]
        ):
            raise ValueError("feedback SFT original prompt order changed")
        history_roles = [message.role for message in messages[prefix_count:]]
        rounds = (len(history_roles) - 1) // 2
        if not 1 <= rounds <= 7 or history_roles != [
            MessageRole.ASSISTANT,
            MessageRole.USER,
        ] * rounds + [MessageRole.ASSISTANT]:
            raise ValueError(
                "feedback SFT needs complete draft/observation/final-target history"
            )
        if any(
            message.image_paths
            for message in messages
            if message.role is MessageRole.ASSISTANT
        ):
            raise ValueError("feedback SFT assistant messages cannot contain images")
    elif len(messages) not in (2, 3):
        raise ValueError(
            "only one system/user prompt and one assistant target are supported"
        )
    if messages[-1].role is not MessageRole.ASSISTANT:
        raise ValueError("training conversation must end with an assistant target")
    if messages[-1].text != example.target_code:
        raise ValueError(
            "final assistant message must equal the complete target program"
        )
    prompt = messages[:-1]
    if (
        not feedback
        and sum(message.role is MessageRole.USER for message in prompt) != 1
    ):
        raise ValueError("single-turn training requires exactly one user message")
    if not feedback and any(
        message.role is MessageRole.ASSISTANT for message in prompt
    ):
        raise ValueError("assistant history/multi-turn training is not supported")
    if not feedback and any(
        message.role not in (MessageRole.SYSTEM, MessageRole.USER) for message in prompt
    ):
        raise ValueError("prompt contains an unsupported message role")
    if (
        not feedback
        and len(prompt) == 2
        and (
            prompt[0].role is not MessageRole.SYSTEM
            or prompt[1].role is not MessageRole.USER
        )
    ):
        raise ValueError(
            "supported prompt order is optional system followed by one user"
        )
    expected_paths: list[str] = []
    expected_message_indices: list[int] = []
    for message_index, message in enumerate(messages):
        for image_path in message.image_paths:
            expected_paths.append(image_path)
            expected_message_indices.append(message_index)
    if tuple(expected_paths) != sample.image_paths:
        raise ValueError(
            "processor image paths do not preserve message/image alignment"
        )
    if tuple(expected_message_indices) != sample.image_message_indices:
        raise ValueError(
            "processor image message indices do not preserve image alignment"
        )
    if len(sample.image_payloads) != len(expected_paths):
        raise ValueError("processor did not produce one visual payload per input image")
    if example.task is Task.IMAGE_TO_3D and not expected_paths:
        raise ValueError(
            "image-to-3D training requires at least one aligned input image"
        )


def collate_processed_examples(
    samples: Sequence[ProcessedExample],
    *,
    expected_processor_revision: str,
    context_length: int,
    pad_token_id: int,
) -> TrainingBatch:
    """Right-pad already processed examples; reject targets instead of truncating."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    if not expected_processor_revision.strip():
        raise ValueError("expected processor revision must be pinned")
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if (
        isinstance(pad_token_id, bool)
        or not isinstance(pad_token_id, int)
        or pad_token_id < 0
    ):
        raise ValueError("pad_token_id must be a non-negative integer")

    split = samples[0].example.split
    input_ids: list[tuple[int, ...]] = []
    attention_masks: list[tuple[int, ...]] = []
    labels: list[tuple[int, ...]] = []
    sample_ids: list[str] = []
    tasks: list[Task] = []
    image_payloads: list[object] = []
    image_references: list[ImageBatchReference] = []
    visual_pixels: list[Tensor] = []
    visual_grids: list[Tensor] = []
    visual_token_type_rows: list[tuple[int, ...] | None] = []
    total_input_text = 0
    total_visual = 0
    total_output_text = 0
    total_supervised = 0
    counts_by_task: dict[Task, list[int]] = {}
    batch_width = max(len(sample.input_ids) for sample in samples)

    for sample_index, sample in enumerate(samples):
        if sample.example.split is not split:
            raise ValueError("one batch cannot mix data splits")
        if sample.example.split in (Split.TEST, Split.EXCLUDED):
            raise ValueError("training collator cannot consume test/excluded examples")
        if sample.processor_revision != expected_processor_revision:
            raise ValueError(
                "processed example uses a different pinned processor revision"
            )
        _validate_single_turn(sample)
        if len(sample.input_ids) > context_length:
            raise ValueError(
                f"sample {sample.example.sample_id} exceeds context length; target truncation is forbidden"
            )
        counts = sample.token_counts
        if counts.total != len(sample.input_ids):
            raise ValueError(
                "processor token inventory does not match non-padding sequence length"
            )
        supervised_positions = [
            index for index, label in enumerate(sample.labels) if label != IGNORE_INDEX
        ]
        if (
            len(supervised_positions) != counts.supervised_output
            or not supervised_positions
        ):
            raise ValueError(
                "assistant label mask does not match processor supervised-token inventory"
            )
        first_target = supervised_positions[0]
        if supervised_positions != list(range(first_target, len(sample.labels))):
            raise ValueError(
                "assistant-only supervision must be one complete target suffix"
            )
        if sample.example.preprocessing_version == FEEDBACK_SFT_VERSION and (
            counts.output_text != counts.supervised_output
            or first_target != counts.input_text + counts.visual
        ):
            raise ValueError(
                "feedback history must be masked prompt, never teacher output exposure"
            )
        if sample.image_paths:
            pixels = sample.model_inputs.get("pixel_values")
            grid = sample.model_inputs.get("image_grid_thw")
            if not isinstance(pixels, Tensor) or not isinstance(grid, Tensor):
                raise ValueError(
                    "image examples require processor pixel_values and image_grid_thw tensors"
                )
            if pixels.ndim < 2 or pixels.shape[0] <= 0:
                raise ValueError(
                    "processor pixel_values must have a non-empty patch axis"
                )
            if grid.ndim != 2 or tuple(grid.shape) != (len(sample.image_paths), 3):
                raise ValueError(
                    "image_grid_thw must contain one (time,height,width) row per image"
                )
            if not bool(torch.isfinite(pixels).all()) or not bool(
                torch.isfinite(grid).all()
            ):
                raise ValueError("processor visual tensors must be finite")
            visual_pixels.append(pixels)
            visual_grids.append(grid)
        elif (
            "pixel_values" in sample.model_inputs
            or "image_grid_thw" in sample.model_inputs
        ):
            raise ValueError("text-only sample unexpectedly contains visual tensors")
        token_types = sample.model_inputs.get("mm_token_type_ids")
        if token_types is not None:
            if not isinstance(token_types, Tensor) or token_types.ndim != 1:
                raise ValueError("mm_token_type_ids must be a one-dimensional tensor")
            if token_types.shape[0] != len(sample.input_ids):
                raise ValueError("mm_token_type_ids do not align with input_ids")
            visual_token_type_rows.append(
                tuple(int(value) for value in token_types.tolist())
                + (0,) * (batch_width - len(sample.input_ids))
            )
        else:
            visual_token_type_rows.append(None)

        padded_ids = (
            *sample.input_ids,
            *((pad_token_id,) * (batch_width - len(sample.input_ids))),
        )
        padded_mask = (
            *sample.attention_mask,
            *((0,) * (batch_width - len(sample.attention_mask))),
        )
        padded_labels = (
            *sample.labels,
            *((IGNORE_INDEX,) * (batch_width - len(sample.labels))),
        )
        input_ids.append(tuple(padded_ids))
        attention_masks.append(tuple(padded_mask))
        labels.append(tuple(padded_labels))
        sample_ids.append(sample.example.sample_id)
        tasks.append(sample.example.task)

        for image_path, message_index, payload in zip(
            sample.image_paths, sample.image_message_indices, sample.image_payloads
        ):
            payload_index = len(image_payloads)
            image_payloads.append(payload)
            image_references.append(
                ImageBatchReference(
                    sample_index=sample_index,
                    sample_id=sample.example.sample_id,
                    message_index=message_index,
                    image_path=image_path,
                    payload_index=payload_index,
                )
            )

        total_input_text += counts.input_text
        total_visual += counts.visual
        total_output_text += counts.output_text
        total_supervised += counts.supervised_output
        task_counts = counts_by_task.setdefault(sample.example.task, [0, 0, 0, 0])
        task_counts[0] += counts.input_text
        task_counts[1] += counts.visual
        task_counts[2] += counts.output_text
        task_counts[3] += counts.supervised_output

    token_type_presence = [row is not None for row in visual_token_type_rows]
    if any(token_type_presence) and not all(token_type_presence):
        raise ValueError(
            "mm_token_type_ids must be present for every sample in a batch"
        )

    return TrainingBatch(
        split=split,
        processor_revision=expected_processor_revision,
        sample_ids=tuple(sample_ids),
        tasks=tuple(tasks),
        input_ids=tuple(input_ids),
        attention_mask=tuple(attention_masks),
        labels=tuple(labels),
        image_payloads=tuple(image_payloads),
        image_references=tuple(image_references),
        token_counts=TokenCounts(
            input_text=total_input_text,
            visual=total_visual,
            output_text=total_output_text,
            supervised_output=total_supervised,
        ),
        token_counts_by_task={
            task: TokenCounts(values[0], values[1], values[2], values[3])
            for task, values in counts_by_task.items()
        },
        model_inputs={
            **(
                {
                    "pixel_values": torch.cat(visual_pixels, dim=0),
                    "image_grid_thw": torch.cat(visual_grids, dim=0),
                }
                if visual_pixels
                else {}
            ),
            **(
                {
                    "mm_token_type_ids": torch.tensor(
                        [row for row in visual_token_type_rows if row is not None]
                    )
                }
                if any(row is not None for row in visual_token_type_rows)
                else {}
            ),
        },
    )
