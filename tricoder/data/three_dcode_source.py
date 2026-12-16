"""Lossless source-row normalization for the pinned 3DCodeData release.

These records preserve source facts without assigning a task, model prompt, or
train/validation/test split. The preview is retained as a source asset reference;
its role as model input versus rendered output must be decided by a protocol.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, Mapping


THREEDCODE_REPOSITORY = "YipengGao/3DCode"
THREEDCODE_SOURCE_COLUMNS = (
    "factory",
    "preview",
    "caption_object",
    "caption_create_3D_object",
    "code",
    "code_geo",
)
TARGET_VARIANTS = ("code", "code_geo")
_FACTORY_INSTANCE_PATTERN = re.compile(r"^(?P<family>.+)_(?P<index>\d{3})$")
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_.-]+")
_REVISION = re.compile(r"[0-9a-f]{40}")


def normalize_3dcode_family(factory_id: str) -> str:
    """Map a source factory or indexed instance to its shared family label."""
    if factory_id.endswith("Factory"):
        return factory_id[: -len("Factory")]
    match = _FACTORY_INSTANCE_PATTERN.fullmatch(factory_id)
    return match.group("family") if match else factory_id


def _safe_relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value.strip()
        or "\x00" in value
        or "\\" in value
        or path.is_absolute()
        or not path.parts
        or ".." in path.parts
    ):
        raise ValueError("3DCode asset paths must be safe and root-relative")
    return path


def _asset_file(asset_root: Path, relative_path: str) -> Path:
    path = _safe_relative_path(relative_path)
    resolved_root = asset_root.resolve(strict=True)
    resolved_path = (resolved_root / Path(*path.parts)).resolve(strict=True)
    if not resolved_path.is_relative_to(resolved_root) or not resolved_path.is_file():
        raise ValueError(
            f"3DCode asset is missing or escapes its root: {relative_path}"
        )
    return resolved_path


@dataclass(frozen=True)
class ThreeDCodeTargetVariant:
    """One untouched Parquet target paired with its corresponding source file."""

    variant: Literal["code", "code_geo"]
    target_code: str
    target_sha256: str
    source_script_path: str
    source_script_sha256: str
    source_target_exact_match: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "variant": self.variant,
            "target_code": self.target_code,
            "target_sha256": self.target_sha256,
            "source_script_path": self.source_script_path,
            "source_script_sha256": self.source_script_sha256,
            "source_target_exact_match": self.source_target_exact_match,
        }


@dataclass(frozen=True)
class ThreeDCodeSourceRecord:
    """A source-faithful row; deliberately not yet a trainable example."""

    source_repository: str
    source_revision: str
    source_record_id: str
    factory_id: str
    family_id: str
    preview_path: str
    caption_object: str
    caption_create_3d_object: str
    targets: tuple[ThreeDCodeTargetVariant, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "source_repository": self.source_repository,
            "source_revision": self.source_revision,
            "source_record_id": self.source_record_id,
            "factory_id": self.factory_id,
            "family_id": self.family_id,
            "preview_path": self.preview_path,
            "caption_object": self.caption_object,
            "caption_create_3D_object": self.caption_create_3d_object,
            "targets": [target.to_dict() for target in self.targets],
        }

    @classmethod
    def from_parquet_row(
        cls,
        row: Mapping[str, object],
        asset_root: Path,
        source_revision: str,
    ) -> ThreeDCodeSourceRecord:
        """Normalize one raw row without interpreting prompt/split semantics."""
        if not _REVISION.fullmatch(source_revision):
            raise ValueError(
                "source_revision must be a lowercase 40-character commit SHA"
            )
        missing = set(THREEDCODE_SOURCE_COLUMNS) - set(row)
        if missing:
            raise ValueError(f"3DCode row is missing source columns: {sorted(missing)}")

        raw_values = {name: row[name] for name in THREEDCODE_SOURCE_COLUMNS}
        if any(
            not isinstance(value, str) or not value.strip()
            for value in raw_values.values()
        ):
            raise ValueError("3DCode source columns must be non-empty strings")

        factory_id = raw_values["factory"]
        preview_path = raw_values["preview"]
        caption_object = raw_values["caption_object"]
        caption_create = raw_values["caption_create_3D_object"]
        if not isinstance(factory_id, str):
            raise AssertionError("validated factory field must be a string")
        if not _SAFE_COMPONENT.fullmatch(factory_id) or factory_id in {".", ".."}:
            raise ValueError("3DCode factory ID must be a safe path component")
        if not isinstance(preview_path, str):
            raise AssertionError("validated preview field must be a string")
        if not isinstance(caption_object, str) or not isinstance(caption_create, str):
            raise AssertionError("validated caption fields must be strings")

        _asset_file(asset_root, preview_path)
        target_variants: list[ThreeDCodeTargetVariant] = []
        target_specs: tuple[tuple[Literal["code", "code_geo"], str], ...] = (
            ("code", ".py"),
            ("code_geo", "_geo.py"),
        )
        for variant, suffix in target_specs:
            target_code = raw_values[variant]
            if not isinstance(target_code, str):
                raise AssertionError("validated target field must be a string")
            source_script_path = f"{factory_id}/{factory_id}{suffix}"
            source_script = _asset_file(asset_root, source_script_path)
            source_bytes = source_script.read_bytes()
            target_bytes = target_code.encode("utf-8")
            target_variants.append(
                ThreeDCodeTargetVariant(
                    variant=variant,
                    target_code=target_code,
                    target_sha256=hashlib.sha256(target_bytes).hexdigest(),
                    source_script_path=source_script_path,
                    source_script_sha256=hashlib.sha256(source_bytes).hexdigest(),
                    source_target_exact_match=source_bytes == target_bytes,
                )
            )

        return cls(
            source_repository=THREEDCODE_REPOSITORY,
            source_revision=source_revision,
            source_record_id=factory_id,
            factory_id=factory_id,
            family_id=normalize_3dcode_family(factory_id),
            preview_path=preview_path,
            caption_object=caption_object,
            caption_create_3d_object=caption_create,
            targets=tuple(target_variants),
        )
