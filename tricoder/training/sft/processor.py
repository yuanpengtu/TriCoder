"""Pinned Qwen-VL chat encoding with assistant-only labels and visual tensors."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, cast, Mapping, Sequence

import torch
from tricoder.data.schema import NormalizedExample, Split, TokenCounts
from tricoder.training.feedback.sft import (
    PREPROCESSING_VERSION as FEEDBACK_SFT_VERSION,
    validate_feedback_sft_record,
)
from tricoder.training.sft.batches import IGNORE_INDEX, ProcessedExample
from torch import Tensor


_MODEL_INPUT_KEYS = {
    "pixel_values",
    "image_grid_thw",
    "mm_token_type_ids",
}


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"processor {name} must be a string-keyed mapping")
    return value


def _single_sequence(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, Tensor) or value.ndim != 2 or value.shape[0] != 1:
        raise ValueError(f"processor {name} must have shape [1, sequence]")
    result = tuple(int(item) for item in value[0].tolist())
    if not result:
        raise ValueError(f"processor {name} cannot be empty")
    return result


def _resolved_tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise ValueError(f"processor output {name} must be a tensor")
    return value.detach().cpu().contiguous()


@dataclass(frozen=True)
class QwenVLProcessorAdapter:
    """Encode ordinary records, or explicitly pinned/replayed feedback-SFT records."""

    processor: object
    processor_revision: str
    data_root: Path
    image_loader: Callable[[Path], object] | None = None

    def __post_init__(self) -> None:
        if not self.processor_revision or not self.processor_revision.strip():
            raise ValueError("Qwen processor revision must be pinned")
        if not self.data_root.is_dir() or self.data_root.is_symlink():
            raise ValueError("dataset root must be an existing non-symlink directory")

    def process(self, example: NormalizedExample) -> ProcessedExample:
        if example.split in (Split.TEST, Split.EXCLUDED):
            raise ValueError("training processor cannot read test/excluded records")
        feedback_contract_sha256 = None
        if example.preprocessing_version == FEEDBACK_SFT_VERSION:
            proof = validate_feedback_sft_record(example, self.data_root)
            feedback_contract_sha256 = str(proof["contract_sha256"])
        elif len(example.messages) not in (2, 3):
            raise ValueError(
                "Qwen training supports one user turn and optional system turn"
            )
        if any(
            message.image_paths
            for message in example.messages
            if message.role.value == "assistant"
        ):
            raise ValueError("assistant target messages cannot contain images")

        image_objects: list[object] = []
        image_paths: list[str] = []
        image_message_indices: list[int] = []
        conversation: list[dict[str, object]] = []
        for message_index, message in enumerate(example.messages):
            content: list[dict[str, object]] = []
            if message.text:
                content.append({"type": "text", "text": message.text})
            for relative_path in message.image_paths:
                image_path = self._safe_image_path(relative_path)
                image = (
                    self.image_loader(image_path)
                    if self.image_loader is not None
                    else self._load_rgb_image(image_path)
                )
                content.append({"type": "image", "image": image})
                image_objects.append(image)
                image_paths.append(relative_path)
                image_message_indices.append(message_index)
            conversation.append(
                {
                    "role": message.role.value,
                    "content": content if content else message.text,
                }
            )

        prompt_messages = conversation[:-1]
        prompt_text = self._apply_chat_template(
            prompt_messages, add_generation_prompt=True
        )
        complete_text = self._apply_chat_template(
            conversation, add_generation_prompt=False
        )
        prompt_outputs = self._encode(prompt_text, image_objects)
        full_outputs = self._encode(complete_text, image_objects)
        prompt_ids = _single_sequence(
            prompt_outputs.get("input_ids"), "prompt input_ids"
        )
        input_ids = _single_sequence(full_outputs.get("input_ids"), "input_ids")
        attention_mask = _single_sequence(
            full_outputs.get("attention_mask"), "attention_mask"
        )
        if len(attention_mask) != len(input_ids) or any(
            mask != 1 for mask in attention_mask
        ):
            raise ValueError("processor must return an unpadded, all-attended sequence")
        if (
            len(prompt_ids) >= len(input_ids)
            or input_ids[: len(prompt_ids)] != prompt_ids
        ):
            raise ValueError(
                "assistant generation prompt must be an exact prefix of the encoded target"
            )

        visual_tokens = self._visual_token_count(
            input_ids, expected_images=bool(image_paths)
        )
        prompt_length = len(prompt_ids)
        output_tokens = len(input_ids) - prompt_length
        input_tokens = prompt_length - visual_tokens
        if input_tokens < 0 or output_tokens <= 0:
            raise ValueError("processor token accounting is inconsistent")
        labels = (*((IGNORE_INDEX,) * prompt_length), *input_ids[prompt_length:])

        model_inputs: dict[str, object] = {}
        if image_paths:
            pixels = _resolved_tensor(full_outputs.get("pixel_values"), "pixel_values")
            grid = _resolved_tensor(
                full_outputs.get("image_grid_thw"), "image_grid_thw"
            )
            if grid.ndim != 2 or tuple(grid.shape) != (len(image_paths), 3):
                raise ValueError(
                    "image_grid_thw must contain one (time,height,width) row per image"
                )
            expected_visual_tokens = self._grid_visual_token_count(grid)
            if expected_visual_tokens != visual_tokens:
                raise ValueError(
                    "processor image-token IDs disagree with image_grid_thw: "
                    f"{visual_tokens} != {expected_visual_tokens}"
                )
            if pixels.ndim < 2 or pixels.shape[0] <= 0:
                raise ValueError("pixel_values must contain a non-empty patch axis")
            model_inputs["pixel_values"] = pixels
            model_inputs["image_grid_thw"] = grid
        elif visual_tokens:
            raise ValueError("text-only example unexpectedly contains visual tokens")

        if "mm_token_type_ids" in full_outputs:
            model_inputs["mm_token_type_ids"] = torch.tensor(
                _single_sequence(
                    full_outputs["mm_token_type_ids"], "mm_token_type_ids"
                ),
                dtype=torch.long,
            )
        unexpected = set(full_outputs) - {
            "input_ids",
            "attention_mask",
            *_MODEL_INPUT_KEYS,
            "token_type_ids",
        }
        if unexpected:
            raise ValueError(
                "unsupported Qwen processor output fields would be dropped: "
                + ", ".join(sorted(unexpected))
            )
        if "token_type_ids" in full_outputs:
            raise ValueError(
                "Qwen processor returned unsupported token_type_ids; refusing to drop them"
            )

        return ProcessedExample(
            example=example,
            processor_revision=self.processor_revision,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            image_payloads=tuple(image_objects),
            image_paths=tuple(image_paths),
            image_message_indices=tuple(image_message_indices),
            token_counts=TokenCounts(
                input_tokens, visual_tokens, output_tokens, output_tokens
            ),
            model_inputs=model_inputs,
            feedback_sft_contract_sha256=feedback_contract_sha256,
        )

    def _safe_image_path(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(
                "manifest image paths must be relative to the dataset root"
            )
        root = self.data_root.resolve(strict=True)
        resolved = (root / candidate).resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise ValueError("manifest image path escapes the dataset root") from error
        if not resolved.is_file() or resolved.is_symlink():
            raise ValueError("manifest image path must resolve to a regular file")
        return resolved

    @staticmethod
    def _load_rgb_image(path: Path) -> object:
        image_module = importlib.import_module("PIL.Image")
        open_image = cast(Callable[[Path], object], image_module.open)
        image = open_image(path)
        convert = getattr(image, "convert", None)
        close = getattr(image, "close", None)
        if not callable(convert) or not callable(close):
            raise ValueError("Pillow could not decode a manifest image")
        try:
            converted = convert("RGB")
            copy_image = getattr(converted, "copy", None)
            if not callable(copy_image):
                raise ValueError("Pillow returned an invalid RGB image")
            return copy_image()
        finally:
            close()

    def _apply_chat_template(
        self, messages: Sequence[Mapping[str, object]], *, add_generation_prompt: bool
    ) -> str:
        apply = getattr(self.processor, "apply_chat_template", None)
        if not callable(apply):
            raise TypeError("pinned processor must expose apply_chat_template")
        result = apply(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        if not isinstance(result, str) or not result:
            raise ValueError("processor chat template returned empty/non-text output")
        return result

    def _encode(self, text: str, images: Sequence[object]) -> Mapping[str, object]:
        if not callable(self.processor):
            raise TypeError("pinned processor must be callable")
        processor = cast(Callable[..., object], self.processor)
        kwargs: dict[str, object] = {
            "text": [text],
            "padding": False,
            "return_tensors": "pt",
        }
        if images:
            kwargs["images"] = list(images)
        return _mapping(processor(**kwargs), "encoded output")

    def _visual_token_count(
        self, input_ids: tuple[int, ...], *, expected_images: bool
    ) -> int:
        token_id: object | None = getattr(self.processor, "image_token_id", None)
        tokenizer = getattr(self.processor, "tokenizer", None)
        if token_id is None and tokenizer is not None:
            token_id = getattr(tokenizer, "image_token_id", None)
        if token_id is None and tokenizer is not None:
            convert = getattr(tokenizer, "convert_tokens_to_ids", None)
            if callable(convert):
                token_id = convert("<|image_pad|>")
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            if expected_images:
                raise ValueError("cannot resolve the pinned processor's image token ID")
            return 0
        return sum(value == token_id for value in input_ids)

    def _grid_visual_token_count(self, grid: Tensor) -> int:
        image_processor = getattr(self.processor, "image_processor", None)
        merge_size = getattr(image_processor, "merge_size", None)
        if (
            isinstance(merge_size, bool)
            or not isinstance(merge_size, int)
            or merge_size <= 0
        ):
            raise ValueError("pinned image processor must define a positive merge_size")
        divisor = merge_size * merge_size
        total = 0
        for row in grid.tolist():
            if len(row) != 3 or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or int(value) != value
                or value <= 0
                for value in row
            ):
                raise ValueError("image_grid_thw values must be positive integers")
            patches = int(row[0]) * int(row[1]) * int(row[2])
            if patches % divisor:
                raise ValueError(
                    "image grid cannot be divided by the processor merge size"
                )
            total += patches // divisor
        return total
