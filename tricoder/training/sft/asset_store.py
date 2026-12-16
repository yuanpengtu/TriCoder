"""Hash-verified staging from the object store and immutable artifact publication.

All `store://` I/O goes through `tricoder.io.storage` (a local-filesystem store
rooted at $TRICODER_STORE_ROOT)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


_SHA256 = re.compile(r"[0-9a-f]{64}")
_SAFE_RUN_ID = re.compile(r"[A-Za-z0-9_-]+")


class AssetStoreError(ValueError):
    """A storage URI, staging action, or artifact publication is invalid."""


@dataclass(frozen=True)
class StoreInputAsset:
    source_uri: str
    target_path: Path
    kind: str
    sha256: str


@dataclass(frozen=True)
class TrainingStorageConfig:
    inputs: tuple[StoreInputAsset, ...]
    output_uri: str
    resume_checkpoint_uri: str | None


def normalize_store_uri(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise AssetStoreError(f"{name} must be a non-empty Store URI")
    if not value.startswith("store://"):
        raise AssetStoreError(f"{name} must use the store:// scheme")
    uri = value.removeprefix("store://")
    if any(character in uri for character in ("\\", "\x00", "?", "#")) or any(
        character.isspace() for character in uri
    ):
        raise AssetStoreError(f"{name} contains an unsupported URI character")
    parts = uri.rstrip("/").split("/")
    if len(parts) < 2 or any(part in {"", ".", ".."} for part in parts):
        raise AssetStoreError(f"{name} must include a bucket and safe object path")
    return "store://" + "/".join(parts)


def _object(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise AssetStoreError(f"{name} must be a string-keyed object")
    return value


def _path_has_symlink(path: Path) -> bool:
    return any(candidate.is_symlink() for candidate in (path, *path.parents))


def _contained_by(path: Path, root: Path) -> bool:
    normalized_path = Path(os.path.abspath(path))
    normalized_root = Path(os.path.abspath(root))
    return normalized_path == normalized_root or normalized_path.is_relative_to(
        normalized_root
    )


def _required_runtime_paths(document: object) -> tuple[tuple[str, Path], ...]:
    top = _object(document, "runtime config")
    data = _object(top.get("data"), "data")
    result: list[tuple[str, Path]] = [("data.root", Path(str(data.get("root", ""))))]
    for name in ("train_manifest", "validation_manifest"):
        manifest = _object(data.get(name), f"data.{name}")
        result.append((f"data.{name}.path", Path(str(manifest.get("path", "")))))
    readiness = _object(top.get("readiness"), "readiness")
    for name, value in readiness.items():
        evidence = _object(value, f"readiness.{name}")
        result.append((f"readiness.{name}.path", Path(str(evidence.get("path", "")))))
    runs = top.get("runs")
    if not isinstance(runs, list) or not runs:
        raise AssetStoreError("runtime runs must be a non-empty list")
    for index, value in enumerate(runs):
        run = _object(value, f"runs[{index}]")
        result.extend(
            (
                (f"runs[{index}].model_path", Path(str(run.get("model_path", "")))),
                (
                    f"runs[{index}].processor_path",
                    Path(str(run.get("processor_path", ""))),
                ),
            )
        )
        inventory = _object(
            run.get("processor_inventory"), f"runs[{index}].processor_inventory"
        )
        result.append(
            (
                f"runs[{index}].processor_inventory.path",
                Path(str(inventory.get("path", ""))),
            )
        )
    if any(not path.is_absolute() for _, path in result):
        raise AssetStoreError("all runtime input paths must be absolute worker paths")
    return tuple(result)


def parse_storage_config(document: object) -> TrainingStorageConfig:
    top = _object(document, "runtime config")
    storage = _object(top.get("storage"), "storage")
    expected_fields = {"inputs", "output_uri", "resume_checkpoint_uri"}
    if set(storage) != expected_fields:
        raise AssetStoreError(
            "storage fields differ from the reviewed schema: "
            f"missing={sorted(expected_fields - set(storage))}, "
            f"extra={sorted(set(storage) - expected_fields)}"
        )
    raw_inputs = storage["inputs"]
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise AssetStoreError("storage.inputs must be a non-empty list")

    inputs: list[StoreInputAsset] = []
    targets: list[Path] = []
    sources: set[tuple[str, str, str]] = set()
    for index, raw_asset in enumerate(raw_inputs):
        item = _object(raw_asset, f"storage.inputs[{index}]")
        if set(item) != {"source_uri", "target_path", "kind", "sha256"}:
            raise AssetStoreError(f"storage.inputs[{index}] fields are invalid")
        source_uri = normalize_store_uri(
            item["source_uri"], f"storage.inputs[{index}].source_uri"
        )
        target_value = item["target_path"]
        if not isinstance(target_value, str) or not target_value.strip():
            raise AssetStoreError(f"storage.inputs[{index}].target_path is invalid")
        target = Path(target_value)
        if not target.is_absolute() or target == Path("/") or len(target.parts) < 4:
            raise AssetStoreError(
                f"storage.inputs[{index}].target_path is too broad or not absolute"
            )
        if _path_has_symlink(target):
            raise AssetStoreError(
                f"storage.inputs[{index}].target_path traverses a symlink"
            )
        kind = item["kind"]
        if not isinstance(kind, str) or kind not in {"file", "directory"}:
            raise AssetStoreError(
                f"storage.inputs[{index}].kind must be file/directory"
            )
        digest = item["sha256"]
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise AssetStoreError(
                f"storage.inputs[{index}].sha256 must be lowercase SHA-256"
            )
        source_key = (source_uri, str(target), str(kind))
        if source_key in sources:
            raise AssetStoreError("storage.inputs contains a duplicate asset mapping")
        sources.add(source_key)
        inputs.append(StoreInputAsset(source_uri, target, str(kind), digest))
        targets.append(target)

    for index, target in enumerate(targets):
        for other in targets[index + 1 :]:
            if _contained_by(target, other) or _contained_by(other, target):
                raise AssetStoreError("Store input target paths cannot overlap")

    output_uri = normalize_store_uri(storage["output_uri"], "storage.output_uri")
    input_uris = [asset.source_uri for asset in inputs]
    for source_uri in input_uris:
        if _uri_paths_overlap(output_uri, source_uri):
            raise AssetStoreError("training output URI cannot overlap a Store input")
    resume_value = storage["resume_checkpoint_uri"]
    resume_uri = (
        None
        if resume_value is None
        else normalize_store_uri(resume_value, "storage.resume_checkpoint_uri")
    )
    if resume_uri is not None and not _uri_is_descendant(resume_uri, output_uri):
        raise AssetStoreError("resume checkpoint URI must be below storage.output_uri")

    config = TrainingStorageConfig(tuple(inputs), output_uri, resume_uri)
    validate_runtime_asset_coverage(document, config)
    return config


def _uri_paths_overlap(left: str, right: str) -> bool:
    left_parts = left.removeprefix("store://").split("/")
    right_parts = right.removeprefix("store://").split("/")
    return (
        left_parts == right_parts[: len(left_parts)]
        or right_parts == left_parts[: len(right_parts)]
    )


def _uri_is_descendant(candidate: str, parent: str) -> bool:
    candidate_parts = candidate.removeprefix("store://").split("/")
    parent_parts = parent.removeprefix("store://").split("/")
    return (
        len(candidate_parts) > len(parent_parts)
        and candidate_parts[: len(parent_parts)] == parent_parts
    )


def validate_runtime_asset_coverage(
    document: object, storage: TrainingStorageConfig
) -> None:
    for field, path in _required_runtime_paths(document):
        candidates = [
            asset
            for asset in storage.inputs
            if (asset.kind == "directory" and _contained_by(path, asset.target_path))
            or (asset.kind == "file" and path == asset.target_path)
        ]
        if len(candidates) != 1:
            raise AssetStoreError(
                f"runtime input {field} must be covered by exactly one staged asset"
            )
        if field == "data.root" and candidates[0].kind != "directory":
            raise AssetStoreError("data.root must come from a staged directory asset")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_tree_sha256(root: Path) -> str:
    if root.is_symlink() or not root.is_dir():
        raise AssetStoreError("staged directory must be a real directory")
    entries: list[dict[str, object]] = []
    for directory, subdirectories, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        if any((current / name).is_symlink() for name in subdirectories):
            raise AssetStoreError("staged tree contains a symlink directory")
        subdirectories.sort()
        for filename in sorted(filenames):
            path = current / filename
            if path.is_symlink() or not path.is_file():
                raise AssetStoreError("staged tree contains a non-regular file")
            entries.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
    if not entries:
        raise AssetStoreError("staged directory contains no regular files")
    entries.sort(key=lambda item: str(item["path"]))
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _run_store(arguments: Sequence[str]) -> str:
    from tricoder.io.storage import run_storage, StorageError

    try:
        return run_storage(arguments)
    except (StorageError, OSError) as error:
        raise AssetStoreError(f"Store {arguments[0]} failed: {error}") from error


def _verify_asset(path: Path, asset: StoreInputAsset) -> None:
    actual = (
        _sha256_file(path)
        if asset.kind == "file" and path.is_file() and not path.is_symlink()
        else directory_tree_sha256(path)
        if asset.kind == "directory"
        else None
    )
    if actual != asset.sha256:
        raise AssetStoreError(
            f"staged Store asset digest differs for {asset.target_path}"
        )


def _validate_publish_tree(root: Path) -> None:
    if root.is_symlink() or not root.is_dir():
        raise AssetStoreError("published artifact must be a real directory")
    regular_files = 0
    for directory, subdirectories, filenames in os.walk(root, followlinks=False):
        current = Path(directory)
        if any((current / name).is_symlink() for name in subdirectories):
            raise AssetStoreError("published artifact contains symlink directories")
        subdirectories.sort()
        for filename in filenames:
            path = current / filename
            if path.is_symlink() or not path.is_file():
                raise AssetStoreError("published artifact contains non-regular files")
            regular_files += 1
    if regular_files == 0:
        raise AssetStoreError("published artifact contains no regular files")


def _atomic_stage(asset: StoreInputAsset) -> None:
    target = asset.target_path
    if _path_has_symlink(target):
        raise AssetStoreError("staging target traverses a symlink")
    if target.exists():
        _verify_asset(target, asset)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if _path_has_symlink(target.parent):
        raise AssetStoreError("staging parent traverses a symlink")
    temporary_root = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.stage-", dir=target.parent)
    )
    staged = temporary_root if asset.kind == "directory" else temporary_root / "asset"
    try:
        if asset.kind == "directory":
            _run_store(
                [
                    "getr",
                    asset.source_uri.removeprefix("store://"),
                    str(staged),
                    "--skip_root_dir",
                ]
            )
        else:
            _run_store(
                [
                    "get",
                    asset.source_uri.removeprefix("store://"),
                    str(staged),
                ]
            )
        _verify_asset(staged, asset)
        os.replace(staged, target)
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)


def materialize_training_assets(document: object, *, run_id: str) -> Path | None:
    """Stage pinned inputs and an optional checkpoint before CUDA/NCCL init."""
    if not _SAFE_RUN_ID.fullmatch(run_id):
        raise AssetStoreError("run ID is not a safe artifact identifier")
    top = _object(document, "runtime config")
    storage = parse_storage_config(document)
    checkpoint_name: str | None = None
    if storage.resume_checkpoint_uri is not None:
        checkpoint_prefix = f"{storage.output_uri}/{run_id}/checkpoints/"
        if not storage.resume_checkpoint_uri.startswith(checkpoint_prefix):
            raise AssetStoreError(
                "resume checkpoint URI must belong to the selected run's checkpoint directory"
            )
        checkpoint_name = storage.resume_checkpoint_uri.removeprefix(checkpoint_prefix)
        if not _SAFE_RUN_ID.fullmatch(checkpoint_name):
            raise AssetStoreError(
                "resume checkpoint URI must name one safe checkpoint directory"
            )
    for asset in storage.inputs:
        _atomic_stage(asset)

    if storage.resume_checkpoint_uri is None:
        return None
    uri_path = storage.resume_checkpoint_uri.removeprefix("store://")
    assert checkpoint_name is not None
    output_dir = Path(str(top.get("output_dir", "")))
    if not output_dir.is_absolute():
        raise AssetStoreError("runtime output_dir must be absolute")
    checkpoint_root = output_dir / run_id / "checkpoints"
    if _path_has_symlink(checkpoint_root):
        raise AssetStoreError("resume checkpoint target traverses a symlink")
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    target = checkpoint_root / checkpoint_name
    if target.exists():
        raise AssetStoreError("resume checkpoint target already exists")
    temp_root = Path(
        tempfile.mkdtemp(prefix=f".{checkpoint_name}.resume-", dir=checkpoint_root)
    )
    try:
        _run_store(["getr", uri_path, str(temp_root), "--skip_root_dir"])
        if not (temp_root / "COMPLETE.json").is_file():
            raise AssetStoreError("downloaded resume checkpoint is incomplete")
        os.replace(temp_root, target)
    finally:
        if temp_root.exists():
            shutil.rmtree(temp_root)
    return target


def materialize_readiness_assets(document: object) -> None:
    """Stage only approval/readiness reports before model and dataset assets."""
    top = _object(document, "runtime config")
    storage = parse_storage_config(document)
    readiness = _object(top.get("readiness"), "readiness")
    selected: dict[tuple[str, str, str], StoreInputAsset] = {}
    for name, raw_evidence in readiness.items():
        evidence = _object(raw_evidence, f"readiness.{name}")
        raw_path = evidence.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise AssetStoreError(f"readiness.{name}.path is invalid")
        path = Path(raw_path)
        matches = [
            asset
            for asset in storage.inputs
            if (asset.kind == "directory" and _contained_by(path, asset.target_path))
            or (asset.kind == "file" and path == asset.target_path)
        ]
        if len(matches) != 1:
            raise AssetStoreError(
                f"readiness.{name} must be covered by exactly one staged asset"
            )
        asset = matches[0]
        selected[(asset.source_uri, str(asset.target_path), asset.kind)] = asset
    required_paths = _required_runtime_paths(document)
    non_readiness_paths = [
        path for field, path in required_paths if not field.startswith("readiness.")
    ]
    for asset in selected.values():
        if asset.kind == "directory" and any(
            _contained_by(path, asset.target_path) for path in non_readiness_paths
        ):
            raise AssetStoreError(
                "readiness assets must be isolated from model and training-data paths"
            )
        if any(
            other not in selected.values()
            and _uri_paths_overlap(asset.source_uri, other.source_uri)
            for other in storage.inputs
        ):
            raise AssetStoreError(
                "readiness Store sources must be isolated from model and training-data sources"
            )
    for asset in selected.values():
        _atomic_stage(asset)


class StoreArtifactStore:
    """Append-only artifact writer rooted at one explicit Store URI."""

    def __init__(self, output_uri: str) -> None:
        self.output_uri = normalize_store_uri(output_uri, "storage.output_uri")

    def _child_uri(self, *parts: str) -> str:
        if any(
            not part
            or part in {".", ".."}
            or "/" in part
            or "\\" in part
            or "\x00" in part
            for part in parts
        ):
            raise AssetStoreError("artifact path contains an unsafe component")
        return self.output_uri.rstrip("/") + "/" + "/".join(parts)

    def artifact_uri(self, *parts: str) -> str:
        return self._child_uri(*parts)

    def _upload(self, verb: str, local_path: Path, uri: str) -> None:
        # Store creates only the last path component; a fresh job prefix
        # (e.g. <output>/A-full/checkpoints) must exist first.
        path = uri.removeprefix("store://")
        _run_store(["mkdir", "-p", path.rsplit("/", 1)[0]])
        _run_store([verb, str(local_path), path])

    def publish_directory(self, local_path: Path, *remote_parts: str) -> str:
        _validate_publish_tree(local_path)
        uri = self._child_uri(*remote_parts)
        self._upload("putr", local_path, uri)
        return uri

    def publish_file(self, local_path: Path, *remote_parts: str) -> str:
        if local_path.is_symlink() or not local_path.is_file():
            raise AssetStoreError("published artifact must be a regular file")
        uri = self._child_uri(*remote_parts)
        self._upload("put", local_path, uri)
        return uri
