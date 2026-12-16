"""Sparse sandbox rerender overlay for source-null ChemDraw images.

These are labelled research derivatives, NOT recovered original images. Source
programs are never executed locally. The unchanged original image catalog must
be staged separately; this overlay alone is deliberately not training-ready.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import json
import os
import re
from _thread import LockType
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, cast

from tricoder.sandbox.errors import RenderInfrastructureError

RL_REVISION: str = "ec765248607068f213e29c6f81a640c278ae7dd7"
CHEMDRAW_SHA256: str = (
    "c8fe927cd21f624f98078c534d5c2eb249c30792d90c45d6bbc7c43cdd99bf1e"
)
EXPECTED_ROWS: int = 2000
EXPECTED_NULLS: int = 312
MAX_PIXELS: int = 83_000_000
MAX_PNG_BYTES: int = 32 * 1024**2
IMAGE_PUBLICATION_LOCK: LockType = Lock()


def sha_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha(text: object) -> str:
    if not isinstance(text, str):
        raise ValueError("source text must remain a string")
    return hashlib.sha256(text.encode()).hexdigest()


def extract_program(answer: object) -> str:
    """Return exact fenced bytes; never guess at multiple or unlabelled blocks."""
    if not isinstance(answer, str) or answer.count("```") != 2:
        raise ValueError("one unambiguous Python fence is required")
    match = re.fullmatch(r"\s*```python\r?\n(.*?)```\s*", answer, re.DOTALL)
    if match is None or not match.group(1).strip():
        raise ValueError("one nonempty Python fence is required")
    return match.group(1)


def program_family(code: str) -> str:
    """Inspect imports without executing any reference code locally."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise ValueError("reference program has invalid Python syntax") from error
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    families = imports & {"rdkit", "indigo"}
    if len(families) > 1:
        raise ValueError("mixed chemical runtime families require separate review")
    return next(iter(families), "python")


def validate_sources(
    raw_rows: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    raw_sha: str,
    *,
    expected_rows: int = EXPECTED_ROWS,
    expected_nulls: int = EXPECTED_NULLS,
) -> set[int]:
    """Bind converted identities and text to every unchanged released raw row."""
    if (
        len(raw_rows) != expected_rows
        or len(rows) != expected_rows
        or raw_sha != CHEMDRAW_SHA256
    ):
        raise ValueError("released ChemDraw source/count differs")
    missing = set()
    for index, (raw, converted) in enumerate(zip(raw_rows, rows, strict=True)):
        expected_id = f"{RL_REVISION}:chemdraw.parquet:{index}"
        if (
            converted.get("source_row_id") != expected_id
            or type(converted.get("source_row_index")) is not int
            or converted["source_row_index"] != index
            or converted.get("source_shard") != "chemdraw.parquet"
            or converted.get("source_parquet_sha256") != raw_sha
            or raw.get("problem") != converted.get("problem")
            or raw.get("answer") != converted.get("answer")
        ):
            raise ValueError(f"source row identity/text differs: {index}")
        text_sha(raw["problem"])
        text_sha(raw["answer"])
        if "images" not in raw:
            raise ValueError("released raw image column is required")
        if raw["images"] is None:
            if (
                converted.get("images") != []
                or converted.get("image_status") != "missing"
                or converted.get("image_sha256") is not None
            ):
                raise ValueError(f"source-null conversion differs: {index}")
            missing.add(index)
        elif not converted.get("images") or converted.get("image_status") != "readable":
            raise ValueError(f"nonnull original conversion is not ready: {index}")
    if len(missing) != expected_nulls:
        raise ValueError("source-null denominator differs")
    return missing


def _store_image(image: object, output: Path) -> dict[str, Any]:
    from PIL import Image

    if (
        not isinstance(image, Image.Image)
        or not 0 < image.width * image.height <= MAX_PIXELS
    ):
        raise RenderInfrastructureError("renderer returned an invalid image")
    image.load()
    image = image.convert("RGB")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    payload = stream.getvalue()
    if len(payload) > MAX_PNG_BYTES:
        raise RenderInfrastructureError("rendered PNG exceeds bound")
    digest = hashlib.sha256(payload).hexdigest()
    relative = f"repairs/{digest}.png"
    target = output / relative
    target.parent.mkdir(exist_ok=True)
    if target.parent.is_symlink() or target.is_symlink():
        raise ValueError("repair output must not traverse symlinks")
    # The CLI creates a new invocation-owned root and uses one thread pool,
    # never multiple writing processes. Serialize publication and existing-byte
    # checks so readers cannot observe a half-written PNG. Exclusive creation
    # works on virtual filesystems; hardlinks are deliberately not attempted or retried.
    with IMAGE_PUBLICATION_LOCK:
        if target.exists():
            if (
                target.is_symlink()
                or not target.is_file()
                or sha_file(target) != digest
            ):
                raise ValueError("content-addressed output collision")
        else:
            with target.open("xb") as destination:
                destination.write(payload)
                destination.flush()
                os.fsync(destination.fileno())
    with Image.open(target) as decoded:
        decoded.load()
        if (
            decoded.format != "PNG"
            or decoded.size != image.size
            or decoded.mode != "RGB"
        ):
            raise RenderInfrastructureError("PNG readback differs")
    if sha_file(target) != digest:
        raise RenderInfrastructureError("PNG full-byte readback differs")
    return {
        "image": relative,
        "image_sha256": digest,
        "image_bytes": len(payload),
        "width": image.width,
        "height": image.height,
        "mode": "RGB",
    }


def repair_rows(
    rows: list[dict[str, Any]],
    null_indices: set[int],
    output_dir: Path | str,
    renderer: Callable[[str, str], object],
    *,
    concurrency: int = 1,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attempt every null row; keep failures and all original text in order."""
    if type(concurrency) is not int or not 1 <= concurrency <= 4:
        raise ValueError("repair concurrency must be an integer in 1..4")
    if not isinstance(null_indices, set) or not null_indices:
        raise ValueError("explicit nonempty source-null identities required")
    actual_missing = {
        i
        for i, row in enumerate(rows)
        if row.get("images") == []
        and row.get("image_status") == "missing"
        and row.get("image_sha256") is None
    }
    if any(type(i) is not int for i in null_indices) or null_indices != actual_missing:
        raise ValueError("source-null identities do not exactly match converted rows")
    output = Path(output_dir)
    if not output.is_dir() or output.is_symlink():
        raise ValueError("existing owned output directory required")
    repaired = copy.deepcopy(rows)

    def attempt(index: int) -> tuple[int, dict[str, Any]]:
        row = rows[index]
        record = {
            "source_row_id": row["source_row_id"],
            "source_row_index": index,
            "source_shard": row["source_shard"],
            "source_parquet_sha256": row["source_parquet_sha256"],
            "problem_sha256": text_sha(row["problem"]),
            "answer_sha256": text_sha(row["answer"]),
            "source_image_was_null": True,
            "original_image_recovered": False,
            "repaired_research_variant": False,
        }
        try:
            code = extract_program(row["answer"])
            record["program_family"] = program_family(code)
        except ValueError as error:
            record.update(status="source_program_invalid", reason=str(error))
            return index, record
        record["program_sha256"] = text_sha(code)
        try:
            image = renderer("python", code)
            if image is None:
                record["status"] = "program_failed"
            else:
                record.update(_store_image(image, output))
                record.update(status="repaired", repaired_research_variant=True)
        except RenderInfrastructureError as error:
            record.update(status="infrastructure_failed", reason=str(error)[:1000])
        return index, record

    records = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        for index, record in executor.map(attempt, sorted(null_indices)):
            if record["status"] == "repaired":
                repaired[index].update(
                    images=[record["image"]],
                    image_sha256=record["image_sha256"],
                    image_status="research_rerendered",
                    conversion_error=None,
                )
            records.append(record)
            if on_result is not None:
                on_result(record)
    # Deliberately compare every non-null row and full text, not just counts.
    for index, (original, derivative) in enumerate(zip(rows, repaired, strict=True)):
        if (
            original["answer"] != derivative["answer"]
            or original["problem"] != derivative["problem"]
            or index not in null_indices
            and original != derivative
        ):
            raise ValueError("original row/text changed during repair")
    return repaired, records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--raw-source", type=Path, required=True)
    parser.add_argument("--converted-source", type=Path, required=True)
    parser.add_argument("--converted-sha256", required=True)
    parser.add_argument("--original-image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sandbox-cli", type=Path, required=True)
    parser.add_argument("--sandbox-cli-sha256", required=True)
    parser.add_argument("--sandbox-worker", type=Path, required=True)
    parser.add_argument("--sandbox-worker-sha256", required=True)
    parser.add_argument("--sandbox-runtime-uri", required=True)
    parser.add_argument("--sandbox-runtime-sha256", required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args(argv)
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tricoder.sandbox.service import ServiceRenderer

    for path, expected in (
        (args.raw_source, CHEMDRAW_SHA256),
        (args.converted_source, args.converted_sha256),
        (args.sandbox_cli, args.sandbox_cli_sha256),
        (args.sandbox_worker, args.sandbox_worker_sha256),
    ):
        if (
            re.fullmatch(r"[0-9a-f]{64}", expected) is None
            or path.is_symlink()
            or not path.is_file()
            or sha_file(path) != expected
        ):
            parser.error(f"immutable input hash differs: {path}")
    output = args.output_dir
    if (
        not output.is_absolute()
        or output.exists()
        or any(parent.is_symlink() for parent in output.parents)
    ):
        parser.error("output must be a new absolute invocation-owned directory")
    if not args.original_image_dir.is_dir():
        parser.error("unchanged original image directory must exist")
    raw = pq.read_table(args.raw_source).to_pylist()
    table = pq.read_table(args.converted_source)
    rows = table.to_pylist()
    missing = validate_sources(raw, rows, CHEMDRAW_SHA256)
    output.mkdir(parents=True)
    diagnostic_dir = output / "sandbox_failures"
    diagnostic_dir.mkdir()
    renderer = ServiceRenderer(
        cli=args.sandbox_cli,
        worker=args.sandbox_worker,
        runtime_uri=args.sandbox_runtime_uri,
        runtime_sha256=args.sandbox_runtime_sha256,
        diagnostic_dir=diagnostic_dir,
    )
    provenance = {
        "sandbox_cli_sha256": args.sandbox_cli_sha256,
        "sandbox_worker_sha256": args.sandbox_worker_sha256,
        "sandbox_runtime_uri": args.sandbox_runtime_uri,
        "sandbox_runtime_sha256": args.sandbox_runtime_sha256,
        "generated_code_executed_locally": False,
        "renderer": "sandbox VM unprivileged network-private bounded unit",
        "output_path_transform": "pinned worker RDKit WriteDrawingText / Indigo renderToFile -> render.png",
        "source_program_bytes_modified_in_derivative": False,
    }
    families = {
        index: program_family(extract_program(rows[index]["answer"]))
        for index in sorted(missing)
    }
    if set(families.values()) != {"rdkit", "indigo"}:
        raise ValueError("released source-null chemical family inventory differs")
    family_counts = {
        family: sum(value == family for value in families.values())
        for family in ("rdkit", "indigo")
    }
    probes = []
    for family in ("rdkit", "indigo"):
        probe_index = next(
            index for index, value in families.items() if value == family
        )
        code = extract_program(rows[probe_index]["answer"])
        probe = renderer("python", code)
        if probe is None:
            raise RenderInfrastructureError(
                f"first real {family} source program did not render"
            )
        probes.append(
            {
                "family": family,
                "source_row_id": rows[probe_index]["source_row_id"],
                "program_sha256": text_sha(code),
                **_store_image(probe, output),
            }
        )
    probe_receipt = {
        **provenance,
        "status": "passed",
        "probe_only": True,
        "source_null_program_family_counts": family_counts,
        "probes": probes,
        "full_overlay_complete": False,
        "training_ready": False,
    }
    (output / "preflight.json").write_text(json.dumps(probe_receipt, indent=2) + "\n")
    print(json.dumps(probe_receipt), flush=True)
    if args.probe_only:
        return 0
    with (output / "attempts.jsonl").open("x") as attempts:

        def report(record: dict[str, Any]) -> None:
            attempts.write(json.dumps(record, sort_keys=True) + "\n")
            attempts.flush()
            print(
                json.dumps(
                    {"row": record["source_row_index"], "status": record["status"]}
                ),
                flush=True,
            )

        repaired, records = repair_rows(
            rows,
            missing,
            output,
            renderer,
            concurrency=args.concurrency,
            on_result=report,
        )
    derivative = pa.Table.from_pylist(
        [cast(Mapping[str, Any], row) for row in repaired], schema=table.schema
    )
    target = output / "chemdraw.parquet"
    pq.write_table(derivative, target, compression="zstd")
    if pq.read_table(target).to_pylist() != repaired:
        raise ValueError("full derivative Parquet readback differs")
    counts = {
        status: sum(record["status"] == status for record in records)
        for status in (
            "repaired",
            "program_failed",
            "infrastructure_failed",
            "source_program_invalid",
        )
    }
    files = [
        {
            "path": name,
            "bytes": (output / name).stat().st_size,
            "sha256": sha_file(output / name),
        }
        for name in ["chemdraw.parquet", "attempts.jsonl", "preflight.json"]
        + sorted(
            {record["image"] for record in records if record["status"] == "repaired"}
            | {probe["image"] for probe in probes}
        )
    ]
    receipt = {
        "schema_version": 1,
        "kind": "source_null_rl_research_overlay",
        "source_revision": RL_REVISION,
        "source_parquet_sha256": CHEMDRAW_SHA256,
        "converted_source_sha256": args.converted_sha256,
        "source_rows": EXPECTED_ROWS,
        "source_null_rows": EXPECTED_NULLS,
        "attempted_rows": len(records),
        "rows_dropped": 0,
        "source_text_and_nonnull_rows_unchanged": True,
        "original_images_recovered": 0,
        "counts": counts,
        "source_null_program_family_counts": family_counts,
        "all_source_null_rows_repaired": counts["repaired"] == EXPECTED_NULLS,
        "training_ready": False,
        "full_reproduction_verified": False,
        "requires_original_image_catalog_staging_and_overlap_audit": True,
        "original_image_dir": str(args.original_image_dir),
        "repair_image_dir": str(output),
        "provenance": provenance,
        "files": files,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    return 0 if counts["repaired"] == EXPECTED_NULLS else 2


if __name__ == "__main__":
    raise SystemExit(main())
