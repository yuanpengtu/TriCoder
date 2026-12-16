"""Versioned, processor-independent records for the six-run experiment."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Mapping


SCHEMA_VERSION = 2
PREPROCESSING_VERSION = "1"


class Task(str, Enum):
    TEXT_TO_3D = "text_to_3d"
    IMAGE_TO_3D = "image_to_3d"
    TWO_D_DIRECT = "two_d_direct"
    TWO_D_REFINEMENT = "two_d_refinement"
    TWO_D_MULTI_TURN = "two_d_multi_turn"


class Split(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    EXCLUDED = "excluded"


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


def sample_identifier(
    source: str,
    source_revision: str,
    source_record_id: str,
    task: Task | str,
    target_variant: str = "default",
) -> str:
    """Return a stable ID that preserves task and target variants of a source row."""
    task_value = task.value if isinstance(task, Task) else task
    identity_parts = [source, source_revision, source_record_id, task_value]
    if target_variant != "default":
        identity_parts.append(target_variant)
    identity = "\0".join(identity_parts)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _require_string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    return value


def _optional_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_string(value, field_name)


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} must be a list of strings")
    return tuple(_require_string(item, field_name) for item in value)


def _string_mapping(value: object, field_name: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping of strings to strings")
    result: dict[str, str] = {}
    for key, item in value.items():
        result[_require_string(key, field_name)] = _require_string(item, field_name)
    return result


@dataclass(frozen=True)
class Message:
    """One conversation turn; image paths stay attached to their turn."""

    role: MessageRole
    text: str
    image_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.image_paths, (list, tuple)):
            raise TypeError("message.image_paths must be a list of strings")
        object.__setattr__(
            self,
            "image_paths",
            tuple(
                _require_string(path, "message.image_paths")
                for path in self.image_paths
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "role": self.role.value,
            "text": self.text,
            "image_paths": list(self.image_paths),
        }

    @classmethod
    def from_dict(cls, value: object) -> Message:
        if not isinstance(value, Mapping):
            raise TypeError("message must be an object")
        return cls(
            role=MessageRole(_require_string(value.get("role"), "message.role")),
            text=_require_string(value.get("text"), "message.text"),
            image_paths=_string_tuple(
                value.get("image_paths", []), "message.image_paths"
            ),
        )


@dataclass(frozen=True)
class TokenCounts:
    """Non-padding token exposure from one pinned processor revision."""

    input_text: int
    visual: int
    output_text: int
    supervised_output: int

    def __post_init__(self) -> None:
        values = (
            self.input_text,
            self.visual,
            self.output_text,
            self.supervised_output,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) for value in values
        ):
            raise TypeError("token counts must be integers")
        if any(value < 0 for value in values):
            raise ValueError("token counts cannot be negative")
        if self.supervised_output > self.output_text:
            raise ValueError("supervised_output cannot exceed output_text")

    @property
    def total(self) -> int:
        return self.input_text + self.visual + self.output_text

    def to_dict(self) -> dict[str, int]:
        return {
            "input_text": self.input_text,
            "visual": self.visual,
            "output_text": self.output_text,
            "supervised_output": self.supervised_output,
        }

    @classmethod
    def from_dict(cls, value: object) -> TokenCounts:
        if not isinstance(value, Mapping):
            raise TypeError("token_counts must be an object")
        fields = ("input_text", "visual", "output_text", "supervised_output")
        counts: dict[str, int] = {}
        for name in fields:
            count = value.get(name)
            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError(f"token_counts.{name} must be an integer")
            counts[name] = count
        return cls(
            input_text=counts["input_text"],
            visual=counts["visual"],
            output_text=counts["output_text"],
            supervised_output=counts["supervised_output"],
        )


@dataclass(frozen=True)
class NormalizedExample:
    """Source-independent example with lineage, split, and content provenance."""

    sample_id: str
    source: str
    source_revision: str
    source_record_id: str
    task: Task
    split: Split
    messages: tuple[Message, ...]
    target_code: str
    target_language: str
    group_id: str | None
    preprocessing_version: str = PREPROCESSING_VERSION
    factory_id: str | None = None
    seed: str | int | None = None
    processor_revision: str | None = None
    token_counts: TokenCounts | None = None
    content_hashes: Mapping[str, str] = field(default_factory=dict)
    official_test: bool = False
    exclusion_reason: str | None = None
    target_variant: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.messages, (list, tuple)):
            raise TypeError("messages must be a list of Message values")
        if any(not isinstance(message, Message) for message in self.messages):
            raise TypeError("messages must contain Message values")
        object.__setattr__(self, "messages", tuple(self.messages))
        if not isinstance(self.target_variant, str):
            raise TypeError("target_variant must be a string")
        if not self.target_variant.strip():
            raise ValueError("target_variant must not be empty")
        if not isinstance(self.target_code, str):
            raise TypeError("target_code must be a string")
        hashes = dict(self.content_hashes)
        expected_target_hash = hashlib.sha256(
            self.target_code.encode("utf-8")
        ).hexdigest()
        recorded_target_hash = hashes.get("target_sha256")
        if (
            recorded_target_hash is not None
            and recorded_target_hash != expected_target_hash
        ):
            raise ValueError("content_hashes.target_sha256 does not match target_code")
        hashes["target_sha256"] = expected_target_hash
        object.__setattr__(
            self, "content_hashes", MappingProxyType(dict(sorted(hashes.items())))
        )

    @property
    def image_paths(self) -> tuple[str, ...]:
        return tuple(path for message in self.messages for path in message.image_paths)

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        # Reconstruct through validation so immutable hashes survive worker IPC.
        return (NormalizedExample.from_dict, (self.to_dict(),))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "sample_id": self.sample_id,
            "source": self.source,
            "source_revision": self.source_revision,
            "source_record_id": self.source_record_id,
            "task": self.task.value,
            "split": self.split.value,
            "messages": [message.to_dict() for message in self.messages],
            "image_paths": list(self.image_paths),
            "target_code": self.target_code,
            "target_language": self.target_language,
            "target_variant": self.target_variant,
            "group_id": self.group_id,
            "factory_id": self.factory_id,
            "seed": self.seed,
            "preprocessing_version": self.preprocessing_version,
            "processor_revision": self.processor_revision,
            "token_counts": (
                self.token_counts.to_dict() if self.token_counts is not None else None
            ),
            "content_hashes": dict(self.content_hashes),
            "official_test": self.official_test,
            "exclusion_reason": self.exclusion_reason,
        }

    @classmethod
    def from_dict(cls, value: object) -> NormalizedExample:
        if not isinstance(value, Mapping):
            raise TypeError("normalized example must be an object")
        schema_version = value.get("schema_version", SCHEMA_VERSION)
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version not in (1, SCHEMA_VERSION)
        ):
            raise ValueError(f"unsupported schema_version: {schema_version!r}")
        raw_messages = value.get("messages")
        if not isinstance(raw_messages, (list, tuple)):
            raise TypeError("messages must be a list")
        messages = tuple(Message.from_dict(message) for message in raw_messages)
        token_counts_value = value.get("token_counts")
        token_counts = (
            None
            if token_counts_value is None
            else TokenCounts.from_dict(token_counts_value)
        )
        seed = value.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, (str, int, type(None))):
            raise TypeError("seed must be a string, integer, or null")
        official_test = value.get("official_test", False)
        if not isinstance(official_test, bool):
            raise TypeError("official_test must be a boolean")
        example = cls(
            sample_id=_require_string(value.get("sample_id"), "sample_id"),
            source=_require_string(value.get("source"), "source"),
            source_revision=_require_string(
                value.get("source_revision"), "source_revision"
            ),
            source_record_id=_require_string(
                value.get("source_record_id"), "source_record_id"
            ),
            task=Task(_require_string(value.get("task"), "task")),
            split=Split(_require_string(value.get("split"), "split")),
            messages=messages,
            target_code=_require_string(value.get("target_code"), "target_code"),
            target_language=_require_string(
                value.get("target_language"), "target_language"
            ),
            target_variant=_require_string(
                value.get("target_variant", "default"), "target_variant"
            ),
            group_id=_optional_string(value.get("group_id"), "group_id"),
            preprocessing_version=_require_string(
                value.get("preprocessing_version", PREPROCESSING_VERSION),
                "preprocessing_version",
            ),
            factory_id=_optional_string(value.get("factory_id"), "factory_id"),
            seed=seed,
            processor_revision=_optional_string(
                value.get("processor_revision"), "processor_revision"
            ),
            token_counts=token_counts,
            content_hashes=_string_mapping(
                value.get("content_hashes", {}), "content_hashes"
            ),
            official_test=official_test,
            exclusion_reason=_optional_string(
                value.get("exclusion_reason"), "exclusion_reason"
            ),
        )
        serialized_image_paths = value.get("image_paths")
        if (
            serialized_image_paths is not None
            and _string_tuple(serialized_image_paths, "image_paths")
            != example.image_paths
        ):
            raise ValueError("image_paths must match the paths attached to messages")
        return example
