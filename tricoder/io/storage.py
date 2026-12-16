"""Local-filesystem object store.

The training, evaluation and data code addresses durable artifacts (runtime
archives, checkpoints, datasets, published reports) by `store://<path>` URIs.
This module maps every such URI onto a directory tree under
`$TRICODER_STORE_ROOT`, so the whole pipeline runs on one machine or on a
shared filesystem without any remote blob-store client.

`run_storage(arguments)` accepts the small command vocabulary the code base
uses (get, getr [--skip_root_dir], put/putr [--ignoreExisting], mkdir [-p],
mkdirs, ls, rmdir, exists, rm) with scheme-less paths, and returns the
command's text output.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path, PurePosixPath
from typing import Sequence

STORE_SCHEME = "store://"
VALUE_FLAGS = {"--jobs", "--threads"}
ROOT_VARIABLE = "TRICODER_STORE_ROOT"


class StorageError(RuntimeError):
    """A storage command failed (missing object, bad path, bad verb)."""


def store_root() -> Path:
    raw = os.environ.get(ROOT_VARIABLE)
    if not raw:
        raise StorageError(
            f"set {ROOT_VARIABLE} to the local directory that backs store:// URIs"
        )
    root = Path(raw).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _relative(path: str) -> PurePosixPath:
    text = str(path).removeprefix(STORE_SCHEME).lstrip("/")
    relative = PurePosixPath(text)
    if not text or ".." in relative.parts:
        raise StorageError(f"invalid store path: {path!r}")
    return relative


def resolve(uri: str) -> Path:
    """Local path of a `store://` URI (or of a scheme-less store path)."""
    return store_root().joinpath(*_relative(uri).parts)


def is_store_uri(value: object) -> bool:
    return isinstance(value, str) and value.startswith(STORE_SCHEME)


def _copy_file(source: Path, target: Path) -> None:
    if not source.is_file():
        raise StorageError(f"no such object: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".partial")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def _copy_tree(source: Path, target: Path) -> None:
    if not source.is_dir():
        raise StorageError(f"no such directory: {source}")
    shutil.copytree(source, target, dirs_exist_ok=True)


def run_storage(arguments: Sequence[str]) -> str:
    """Execute one storage command; see the module docstring."""
    if not arguments:
        raise StorageError("empty storage command")
    verb, *rest = list(arguments)
    flags, operands, skip = set(), [], False
    for index, item in enumerate(rest):
        if skip:
            skip = False
        elif item in VALUE_FLAGS:
            skip = True  # e.g. --jobs N: parallelism is irrelevant locally
        elif item.startswith("-"):
            flags.add(item.split("=", 1)[0])
        else:
            operands.append(item)
    keep = "--ignoreExisting" in flags
    if verb == "get" and len(operands) == 2:
        _copy_file(resolve(operands[0]), Path(operands[1]))
        return ""
    if verb == "getr" and len(operands) == 2:
        source, target = resolve(operands[0]), Path(operands[1])
        if "--skip_root_dir" not in flags:
            target = target / source.name
        _copy_tree(source, target)
        return ""
    if verb == "put" and len(operands) == 2:
        target = resolve(operands[1])
        if not (keep and target.exists()):
            _copy_file(Path(operands[0]), target)
        return ""
    if verb == "putr" and len(operands) == 2:
        source, target = Path(operands[0]), resolve(operands[1])
        if keep:
            for path in sorted(source.rglob("*")):
                destination = target / path.relative_to(source)
                if path.is_file() and not destination.exists():
                    _copy_file(path, destination)
        else:
            _copy_tree(source, target)
        return ""
    if verb in ("mkdir", "mkdirs") and len(operands) == 1:
        resolve(operands[0]).mkdir(parents=True, exist_ok=True)
        return ""
    if verb == "ls" and len(operands) == 1:
        target = resolve(operands[0])
        if target.is_file():
            return target.name + "\n"
        if not target.is_dir():
            raise StorageError(f"no such path: {operands[0]}")
        return "".join(
            entry.name + ("/" if entry.is_dir() else "") + "\n"
            for entry in sorted(target.iterdir())
        )
    if verb == "exists" and len(operands) == 1:
        return "true\n" if resolve(operands[0]).exists() else "false\n"
    if verb == "rmdir" and len(operands) == 1:
        target = resolve(operands[0])
        if "--recursive" in flags or "-r" in flags:
            shutil.rmtree(target)
        else:
            target.rmdir()
        return ""
    if verb == "rm" and len(operands) == 1:
        resolve(operands[0]).unlink()
        return ""
    raise StorageError(f"unsupported storage command: {list(arguments)!r}")


def read_bytes(uri: str) -> bytes:
    return resolve(uri).read_bytes()


def write_bytes(uri: str, payload: bytes) -> None:
    target = resolve(uri)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".partial")
    temporary.write_bytes(payload)
    os.replace(temporary, target)
