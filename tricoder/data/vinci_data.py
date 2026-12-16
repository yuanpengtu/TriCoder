"""Lossless adapters for the pinned public VinciCoder Parquet schemas."""

from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from typing import Mapping

SFT_REVISION = "974a038fb6f695e7a935112d4df430926fc468b3"
RL_REVISION = "ec765248607068f213e29c6f81a640c278ae7dd7"
SFT_ROWS = 1_507_981
RL_ROWS = 42_835


def image_bytes(value: object) -> bytes:
    """Accept binary SFT or strictly decoded RL base64; never treat URLs as paths."""
    if isinstance(value, bytes):
        result = value
    elif isinstance(value, str):
        encoded = value
        if encoded.startswith("data:"):
            header, separator, encoded = encoded.partition(",")
            if (
                not separator
                or not header.startswith("data:image/")
                or not header.endswith(";base64")
            ):
                raise ValueError("invalid image data URI")
        try:
            result = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise ValueError("image must be valid base64, not a path/URL") from error
    elif isinstance(value, Mapping) and isinstance(value.get("bytes"), bytes):
        result = value["bytes"]
    else:
        raise ValueError("unsupported image payload")
    if not result:
        raise ValueError("empty image payload")
    return result


def decode_image(value: object):
    """Decode all pixels; preserve original mode for training and RGB for audits."""
    from PIL import Image

    result = Image.open(io.BytesIO(image_bytes(value)))
    result.load()
    if result.width <= 0 or result.height <= 0:
        raise ValueError("empty image dimensions")
    return result


def _text(row: Mapping[str, object], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be nonempty text")
    return value


def sft_record(row: Mapping[str, object]) -> dict:
    """Preserve the released prompt/answer including embedded refinement code."""
    user = _text(row, "user_content")
    assistant = _text(row, "assistant_content")
    payload = image_bytes(row.get("image"))
    if user.count("<image>") != 1 or "<image>" in assistant:
        raise ValueError("released SFT schema requires exactly one user image")
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "images": [{"bytes": payload, "path": None}],
    }


def materialize_rl_image(value: object, root: Path) -> tuple[str, str]:
    """Content-addressed image file: original bytes, verified before publication."""
    payload = image_bytes(value)
    image = decode_image(payload)
    image.close()
    digest = hashlib.sha256(payload).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("RL image root must not be a symlink")
    path = root / f"{digest}.image"
    if path.is_symlink():
        raise ValueError("RL image destination must not be a symlink")
    try:
        with path.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError("existing content-addressed image differs")
    return str(path.resolve()), digest


def rl_record(row: Mapping[str, object], image_root: Path, row_id: str) -> dict:
    problem, answer = _text(row, "problem"), _text(row, "answer")
    if problem.count("<image>") != 1:
        raise ValueError("released RL schema requires exactly one image")
    path, digest = materialize_rl_image(row.get("images"), image_root)
    return {
        "problem": problem,
        "answer": answer,
        "images": [path],
        "source_row_id": row_id,
        "image_sha256": digest,
    }
