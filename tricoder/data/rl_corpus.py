"""Full source/image/heldout RL acceptance; never executes reference programs."""

from __future__ import annotations

import hashlib
import io
import json
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tricoder.data.audit_overlap import code_sha256
from PIL import Image
from tricoder.data.rl_image_repairs import extract_program, program_family
from tricoder.data.vinci_data import image_bytes, RL_REVISION

HASH_FIELDS: tuple[str, ...] = ("image_sha", "pixel_sha", "target_sha", "code_sha")
ROW_FIELDS: frozenset[str] = frozenset(
    (
        "problem",
        "answer",
        "images",
        "source_row_id",
        "source_shard",
        "source_row_index",
        "source_parquet_sha256",
        "image_sha256",
        "image_status",
        "conversion_error",
    )
)
IMAGE_FIELDS: frozenset[str] = frozenset(
    (
        "images",
        "image_sha256",
        "image_status",
        "conversion_error",
    )
)
MAX_IMAGE_BYTES: int = 32 * 1024**2
MAX_PIXELS: int = 83_000_000
MAX_JSON_BYTES: int = 16 * 1024**2


def pin(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("explicit lowercase SHA256 required")
    return value


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha(path: Path) -> str:
    before = path.stat()
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for payload in iter(lambda: stream.read(8 * 1024**2), b""):
            checksum.update(payload)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("file changed while hashing")
    return checksum.hexdigest()


def decode(payload: bytes) -> dict[str, Any]:
    if len(payload) > MAX_JSON_BYTES:
        raise ValueError("bounded JSON budget exceeded")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    def nonfinite(value: str) -> None:
        raise ValueError("nonfinite JSON number: " + value)

    result = json.loads(payload, object_pairs_hook=unique, parse_constant=nonfinite)
    if not isinstance(result, dict):
        raise ValueError("JSON object required")
    return result


def load(path: Path) -> dict[str, Any]:
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("bounded JSON budget exceeded")
    return decode(path.read_bytes())


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def owned_file(root: Path, relative: str) -> Path:
    path = Path(relative)
    if (
        not relative
        or path.is_absolute()
        or path.as_posix() != relative
        or "\\" in relative
        or any(p in {".", ".."} for p in path.parts)
        or any(ord(c) < 32 for c in relative)
    ):
        raise ValueError("canonical owned relative file required")
    candidate = root / path
    if any(p.is_symlink() for p in (candidate, *candidate.parents)):
        raise ValueError("file or ancestor symlink forbidden")
    candidate = candidate.resolve(strict=True)
    if not candidate.is_relative_to(root.resolve(strict=True)) or not stat.S_ISREG(
        candidate.stat().st_mode
    ):
        raise ValueError("owned regular file required")
    return candidate


def image_proof(path: Path, expected_sha256: str) -> tuple[bytes, dict[str, Any]]:
    before = path.stat()
    if not 0 < before.st_size <= MAX_IMAGE_BYTES:
        raise ValueError("image byte budget exceeded")
    with path.open("rb") as stream:
        payload = stream.read(MAX_IMAGE_BYTES + 1)
    after = path.stat()
    if (
        (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        != (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        or len(payload) != before.st_size
        or digest(payload) != pin(expected_sha256)
    ):
        raise ValueError("image SHA/size changed")
    with Image.open(io.BytesIO(payload)) as image:
        if not 0 < image.width * image.height <= MAX_PIXELS:
            raise ValueError("image pixel budget exceeded")
        image.load()
        with image.convert("RGB") as rgb:
            pixel_sha = digest(
                f"{image.width}:{image.height}:RGB:".encode() + rgb.tobytes()
            )
        proof = {
            "bytes": len(payload),
            "sha256": expected_sha256,
            "pixel_sha256": pixel_sha,
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "format": image.format,
        }
    return payload, proof


def index_attempts(
    attempts: Sequence[Mapping[str, Any]], null_indices: set[int]
) -> dict[int, Mapping[str, Any]]:
    if any(type(index) is not int or index < 0 for index in null_indices):
        raise ValueError("exact integer null identities required")
    indexed: dict[int, Mapping[str, Any]] = {}
    for attempt in attempts:
        index = attempt.get("source_row_index")
        if type(index) is not int or index not in null_indices or index in indexed:
            raise ValueError("missing/repeated/unknown null repair identity")
        if (
            attempt.get("source_shard") != "chemdraw.parquet"
            or attempt.get("source_row_id") != f"{RL_REVISION}:chemdraw.parquet:{index}"
            or attempt.get("status") != "repaired"
            or attempt.get("source_image_was_null") is not True
            or attempt.get("original_image_recovered") is not False
            or attempt.get("repaired_research_variant") is not True
        ):
            raise ValueError("successful labelled null-image provenance required")
        indexed[index] = attempt
    if set(indexed) != null_indices:
        raise ValueError("complete exact null repair set required")
    return indexed


@dataclass(frozen=True)
class VerifiedRow:
    row: dict[str, Any]
    image_path: Path
    image: dict[str, Any]
    fingerprints: dict[str, Any]
    heldout_fields: tuple[str, ...]
    repaired: bool


def validate_row(
    raw: Mapping[str, Any],
    converted: Mapping[str, Any],
    *,
    shard: str,
    index: int,
    source_sha256: str,
    original_images: Path,
    repair_root: Path,
    overlay: Mapping[str, Any] | None,
    attempt: Mapping[str, Any] | None,
    benchmark_hashes: Mapping[str, set[str]],
) -> VerifiedRow:
    if type(index) is not int or index < 0 or set(converted) != ROW_FIELDS:
        raise ValueError("exact converted schema/integer source index required")
    if set(benchmark_hashes) != set(HASH_FIELDS):
        raise ValueError("all four heldout fingerprint sets required")
    expected = {
        "source_row_id": f"{RL_REVISION}:{shard}:{index}",
        "source_shard": shard,
        "source_row_index": index,
        "source_parquet_sha256": pin(source_sha256),
        "problem": raw.get("problem"),
        "answer": raw.get("answer"),
    }
    if (
        type(converted.get("source_row_index")) is not int
        or any(converted.get(key) != value for key, value in expected.items())
        or "images" not in raw
        or not isinstance(raw.get("problem"), str)
        or not raw["problem"].strip()
        or raw["problem"].count("<image>") != 1
        or not isinstance(raw.get("answer"), str)
        or not raw["answer"].strip()
    ):
        raise ValueError("raw source identity/text/schema differs")
    repaired = raw["images"] is None
    if repaired:
        if (
            shard != "chemdraw.parquet"
            or overlay is None
            or attempt is None
            or converted["images"] != []
            or converted["image_sha256"] is not None
            or converted["image_status"] != "missing"
            or not isinstance(converted["conversion_error"], str)
            or set(overlay) != ROW_FIELDS
            or any(overlay[key] != converted[key] for key in ROW_FIELDS - IMAGE_FIELDS)
            or type(overlay["source_row_index"]) is not int
            or overlay["image_status"] != "research_rerendered"
            or overlay["conversion_error"] is not None
        ):
            raise ValueError(
                "source-null requires separately labelled unchanged-program overlay"
            )
        program = extract_program(raw["answer"])
        provenance = {
            **{
                key: expected[key]
                for key in (
                    "source_row_id",
                    "source_shard",
                    "source_row_index",
                    "source_parquet_sha256",
                )
            },
            "problem_sha256": digest(raw["problem"].encode()),
            "answer_sha256": digest(raw["answer"].encode()),
            "program_sha256": digest(program.encode()),
            "program_family": program_family(program),
            "image_sha256": overlay["image_sha256"],
            "status": "repaired",
        }
        if (
            any(attempt.get(key) != value for key, value in provenance.items())
            or type(attempt.get("source_row_index")) is not int
            or attempt.get("source_image_was_null") is not True
            or attempt.get("original_image_recovered") is not False
            or attempt.get("repaired_research_variant") is not True
        ):
            raise ValueError("repair source/program/image provenance differs")
        accepted = overlay
        name = "repairs/" + pin(accepted["image_sha256"]) + ".png"
        if accepted["images"] != [name] or attempt.get("image") != name:
            raise ValueError("repair content-addressed image binding differs")
        path = owned_file(repair_root, name)
        payload, proof = image_proof(path, accepted["image_sha256"])
        if (
            proof["format"] != "PNG"
            or proof["mode"] != "RGB"
            or attempt.get("mode") != "RGB"
            or any(
                type(attempt.get(key)) is not int or attempt[key] != proof[field]
                for key, field in (
                    ("width", "width"),
                    ("height", "height"),
                    ("image_bytes", "bytes"),
                )
            )
        ):
            raise ValueError("repair RGB dimensions/byte count differs")
        relative = "repair/" + path.name
    else:
        if (
            attempt is not None
            or (overlay is not None and dict(overlay) != dict(converted))
            or converted["image_status"] != "readable"
            or converted["conversion_error"] is not None
        ):
            raise ValueError("nonnull original row must not be modified or rerendered")
        accepted = converted
        name = pin(accepted["image_sha256"]) + ".image"
        if accepted["images"] != [name]:
            raise ValueError("original content-addressed image binding differs")
        path = owned_file(original_images, name)
        payload, proof = image_proof(path, accepted["image_sha256"])
        if payload != image_bytes(raw["images"]):
            raise ValueError("original decoded source image differs")
        relative = "original/" + path.name
    hashes = {
        "image_sha": proof["sha256"],
        "pixel_sha": proof["pixel_sha256"],
        "target_sha": digest(raw["answer"].encode()),
        "code_sha": code_sha256(raw["answer"]),
        "error": None,
    }
    heldout = tuple(
        field for field in HASH_FIELDS if hashes[field] in benchmark_hashes[field]
    )
    result = dict(
        accepted,
        images=[relative],
        source_image_was_null=repaired,
        original_image_recovered=False,
        repaired_research_variant=repaired,
    )
    return VerifiedRow(
        result, path, dict(proof, path=relative), hashes, heldout, repaired
    )
