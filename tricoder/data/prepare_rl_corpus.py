"""Prepare all released RL rows + labelled repairs with exact heldout exclusions.

Standalone immutable data preparation. Source code is not executed; no model,
optimizer, GPU, root/shared filesystem or official scorer is invoked.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import stat
from collections import Counter
from collections.abc import Mapping
from itertools import zip_longest
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tricoder.data.prepare_rl import iter_rows, SCHEMA, SHARD_ROWS
from tricoder.data.source_policy import load_pinned_source_policy_registry, SourceUse
from tricoder.data.vinci_data import RL_REVISION
from tricoder.data.rl_corpus import (
    canonical,
    decode,
    file_sha,
    HASH_FIELDS,
    image_proof,
    index_attempts,
    load,
    owned_file,
    pin,
    validate_row,
    VerifiedRow,
)

BENCHMARK_SHA: str = "45d1b8cc74f5220bc398dd52c83daf791e9aeca689835409cdfcfdc601ad413f"
RAW_SHAS: dict[str, str] = {
    "chart2code.parquet": "204def1a61806e2d9b975a600b1f96f03bf4b8d66a7f5b5bc393e9790b6e98e9",
    "chemdraw.parquet": "c8fe927cd21f624f98078c534d5c2eb249c30792d90c45d6bbc7c43cdd99bf1e",
    "icon2svg.parquet": "d86383950c769fe82e528ba5c248e46cb001adb7d6d94c68618d07f920237d76",
    "img2tex.parquet": "642fb68a3b2da42936b6e3cb2070475505e491dab04a588dd9f9234c5d2dad3c",
    "web2html.parquet": "e68da279295de135a216d3377e0d4c6db8ed8750bf52ef8cf3a4d9a3f630bf85",
}
OUTPUT_SCHEMA = pa.schema(
    [
        *SCHEMA,
        pa.field("source_image_was_null", pa.bool_()),
        pa.field("original_image_recovered", pa.bool_()),
        pa.field("repaired_research_variant", pa.bool_()),
    ]
)


def regular(path: Path, *, directory: bool = False) -> Path:
    path = path.absolute()
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink or ancestor traversal forbidden")
    mode = path.stat().st_mode
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise ValueError("regular file/directory required")
    return path.resolve(strict=True)


def benchmark_hashes(database: Path, digest: str) -> dict[str, set[str]]:
    database = regular(database)
    if pin(digest) != BENCHMARK_SHA or file_sha(database) != digest:
        raise ValueError("complete frozen heldout database SHA differs")
    if any(
        Path(str(database) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")
    ):
        raise ValueError("live SQLite journal forbidden")
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        connection.execute("PRAGMA cache_size=-8192")
        if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("heldout database integrity failed")
        if (
            connection.execute("SELECT COUNT(*) FROM benchmark_rows").fetchone()[0]
            != 8432
            or connection.execute("SELECT COUNT(*) FROM variants").fetchone()[0] != 8916
            or connection.execute(
                "SELECT COUNT(*) FROM benchmark_rows WHERE split NOT IN ('test','validation') OR error IS NOT NULL OR image_sha IS NULL OR pixel_sha IS NULL"
            ).fetchone()[0]
            or connection.execute(
                "SELECT COUNT(*) FROM benchmark_rows WHERE target_sha IS NULL"
            ).fetchone()[0]
            != 52
            or connection.execute(
                "SELECT COUNT(*) FROM variants WHERE error IS NOT NULL OR image_sha IS NULL OR pixel_sha IS NULL"
            ).fetchone()[0]
        ):
            raise ValueError("complete heldout fingerprint coverage differs")
        hashes = {field: set() for field in HASH_FIELDS}
        for table in ("benchmark_rows", "variants"):
            for values in connection.execute(
                f"SELECT image_sha,pixel_sha,target_sha,code_sha FROM {table}"
            ):
                for field, value in zip(HASH_FIELDS, values, strict=True):
                    if value is not None:
                        hashes[field].add(pin(value))
    if file_sha(database) != digest:
        raise ValueError("heldout database changed")
    return hashes


def verified_inputs(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
    project = regular(args.project_root, directory=True)
    conversion = regular(args.conversion_root, directory=True)
    repair = regular(args.repair_root, directory=True)
    conversion_path = owned_file(conversion, "receipt.json")
    repair_path = owned_file(repair, "receipt.json")
    if file_sha(conversion_path) != pin(args.conversion_receipt_sha256) or file_sha(
        repair_path
    ) != pin(args.repair_receipt_sha256):
        raise ValueError("externally pinned conversion/repair receipts differ")
    converted, repaired = load(conversion_path), load(repair_path)
    if (
        converted.get("source_revision") != RL_REVISION
        or converted.get("conversion_complete") is not True
        or converted.get("rows") != 42835
        or converted.get("rows_dropped") != 0
        or converted.get("missing_images") != 312
        or converted.get("readable_images") != 42523
        or repaired.get("source_revision") != RL_REVISION
        or repaired.get("source_rows") != 2000
        or repaired.get("source_null_rows") != 312
        or repaired.get("attempted_rows") != 312
        or repaired.get("rows_dropped") != 0
        or repaired.get("counts")
        != {
            "repaired": 312,
            "program_failed": 0,
            "infrastructure_failed": 0,
            "source_program_invalid": 0,
        }
        or repaired.get("all_source_null_rows_repaired") is not True
        or repaired.get("source_text_and_nonnull_rows_unchanged") is not True
        or repaired.get("original_images_recovered") != 0
        or repaired.get("source_parquet_sha256") != RAW_SHAS["chemdraw.parquet"]
        or repaired.get("provenance", {}).get("generated_code_executed_locally")
        is not False
        or repaired.get("provenance", {}).get(
            "source_program_bytes_modified_in_derivative"
        )
        is not False
    ):
        raise ValueError(
            "full original conversion and labelled 312-repair proofs required"
        )
    entries = converted.get("shards", [])
    if len(entries) != 5 or {item["output"] for item in entries} != set(SHARD_ROWS):
        raise ValueError("all five distinct original conversion shards required")
    files: dict[str, Path] = {}
    for item in entries:
        name = item["output"]
        raw = owned_file(project, "datasets/VinciCoder-42k-RL/" + name)
        output = owned_file(conversion, name)
        if (
            item.get("source_parquet_sha256") != RAW_SHAS[name]
            or item.get("expected_rows") != SHARD_ROWS[name]
            or item.get("verified_rows") != SHARD_ROWS[name]
            or item.get("output_rows") != SHARD_ROWS[name]
            or item.get("source_text_and_row_ids_verified") is not True
            or item.get("base64_binary_roundtrip_verified") is not True
            or file_sha(raw) != RAW_SHAS[name]
            or file_sha(output) != pin(item["output_sha256"])
            or pq.ParquetFile(raw).metadata.num_rows != SHARD_ROWS[name]
            or pq.ParquetFile(output).metadata.num_rows != SHARD_ROWS[name]
            or not pq.ParquetFile(output).schema_arrow.equals(SCHEMA)
        ):
            raise ValueError(
                "original source/conversion SHA/schema/count differs: " + name
            )
        files["raw/" + name], files["converted/" + name] = raw, output
    if repaired.get("converted_source_sha256") != file_sha(
        files["converted/chemdraw.parquet"]
    ):
        raise ValueError("repair does not bind unchanged original chemical conversion")
    names = set()
    for item in repaired["files"]:
        name = item["path"]
        if name in names or (
            name not in {"chemdraw.parquet", "attempts.jsonl", "preflight.json"}
            and not name.startswith("repairs/")
        ):
            raise ValueError("repair inventory duplicate/unexpected file")
        names.add(name)
        path = owned_file(repair, name)
        if (
            type(item["bytes"]) is not int
            or path.stat().st_size != item["bytes"]
            or file_sha(path) != pin(item["sha256"])
        ):
            raise ValueError("repair full file SHA/size differs")
        files["repair/" + name] = path
    if (
        len(names) != 315
        or not {"chemdraw.parquet", "attempts.jsonl", "preflight.json"} <= names
    ):
        raise ValueError("full 312-image repair inventory required")
    if not pq.ParquetFile(files["repair/chemdraw.parquet"]).schema_arrow.equals(SCHEMA):
        raise ValueError("repair schema differs")
    policy = load_pinned_source_policy_registry(project / "configs/experiments.json")
    policy.require_authorized(
        "hf://datasets/DocTron-Hub/VinciCoder-42k-RL", RL_REVISION, SourceUse.TRAINING
    )
    return converted, repaired, files


def verify_materialized(
    root: Path, planned: dict[str, list[VerifiedRow]], images: dict[str, VerifiedRow]
) -> dict[str, int]:
    source_rows = training_rows = heldout_rows = repairs = 0
    for relative, result in images.items():
        _, actual = image_proof(
            owned_file(root / "images", relative), result.image["sha256"]
        )
        if actual != {
            key: value for key, value in result.image.items() if key != "path"
        }:
            raise ValueError("materialized image full proof differs")
    for name, rows in planned.items():
        source = owned_file(root, "source/" + name)
        training = owned_file(root, "train/" + name)
        expected_train = [result.row for result in rows if not result.heldout_fields]
        for path, expected in (
            (source, [result.row for result in rows]),
            (training, expected_train),
        ):
            parquet = pq.ParquetFile(path)
            if not parquet.schema_arrow.equals(
                OUTPUT_SCHEMA
            ) or parquet.metadata.num_rows != len(expected):
                raise ValueError("persisted source/train schema/count differs")
            marker = object()
            for actual, original in zip_longest(
                iter_rows(path), expected, fillvalue=marker
            ):
                if actual is marker or original is marker or actual != original:
                    raise ValueError("persisted full source/train row differs")
        source_rows += len(rows)
        training_rows += len(expected_train)
        heldout_rows += len(rows) - len(expected_train)
        repairs += sum(result.repaired for result in rows)
    if source_rows != training_rows + heldout_rows:
        raise ValueError("source/train/heldout partition differs")
    expected_exclusions = (
        {
            "source_row_id": result.row["source_row_id"],
            "fields": list(result.heldout_fields),
            "fingerprints": result.fingerprints,
            "repaired_research_variant": result.repaired,
        }
        for rows in planned.values()
        for result in rows
        if result.heldout_fields
    )
    expected_images = (
        dict(images[relative].image, path="images/" + relative)
        for relative in sorted(images)
    )
    for relative, expected in (
        ("heldout.jsonl", expected_exclusions),
        ("image_inventory.jsonl", expected_images),
    ):
        with owned_file(root, relative).open("rb") as stream:
            marker = object()
            for actual, original in zip_longest(
                (decode(line) for line in stream), expected, fillvalue=marker
            ):
                if actual is marker or original is marker or actual != original:
                    raise ValueError("persisted full exclusion/image inventory differs")
    return {
        "source_rows": source_rows,
        "training_rows": training_rows,
        "heldout_exclusions": heldout_rows,
        "labelled_repair_rows": repairs,
        "unique_images": len(images),
    }


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output.absolute()
    project = regular(args.project_root, directory=True)
    if (
        ".." in output.parts
        or output.exists()
        or output.is_symlink()
        or not output.is_relative_to(project / "outputs")
        or any(p.is_symlink() for p in output.parents)
    ):
        raise ValueError("fresh invocation-owned project output required")
    regular(output.parent, directory=True)
    converted, repaired, inputs = verified_inputs(args)
    # Freeze reviewed pins BEFORE reading rows. Rehashing after processing and
    # using that new hash as the expected value would accept concurrent changes.
    input_pins = {
        str(inputs["raw/" + name]): expected for name, expected in RAW_SHAS.items()
    }
    input_pins.update(
        {
            str(inputs["converted/" + item["output"]]): item["output_sha256"]
            for item in converted["shards"]
        }
    )
    input_pins.update(
        {
            str(inputs["repair/" + item["path"]]): item["sha256"]
            for item in repaired["files"]
        }
    )
    input_pins[str(args.conversion_root / "receipt.json")] = (
        args.conversion_receipt_sha256
    )
    input_pins[str(args.repair_root / "receipt.json")] = args.repair_receipt_sha256
    input_pins[str(args.benchmark_database)] = args.benchmark_database_sha256
    hashes = benchmark_hashes(args.benchmark_database, args.benchmark_database_sha256)
    original_images = regular(args.conversion_root / "images", directory=True)
    repair_root = regular(args.repair_root, directory=True)
    nulls = {
        index
        for index, raw in enumerate(iter_rows(inputs["raw/chemdraw.parquet"]))
        if raw["images"] is None
    }
    with inputs["repair/attempts.jsonl"].open("rb") as stream:
        attempts = index_attempts([decode(line) for line in stream], nulls)
    if len(nulls) != 312:
        raise ValueError("complete original-null312 set differs")
    overlay = pq.read_table(inputs["repair/chemdraw.parquet"]).to_pylist()
    if len(overlay) != 2000:
        raise ValueError("complete chemical overlay rows required")
    planned: dict[str, list[VerifiedRow]] = {}
    images: dict[str, VerifiedRow] = {}
    sentinel = object()
    for name in sorted(SHARD_ROWS):
        rows: list[VerifiedRow] = []
        for index, (raw, row) in enumerate(
            zip_longest(
                iter_rows(inputs["raw/" + name]),
                iter_rows(inputs["converted/" + name]),
                fillvalue=sentinel,
            )
        ):
            if not isinstance(raw, dict) or not isinstance(row, dict):
                raise ValueError("raw/converted row coverage differs")
            result = validate_row(
                raw,
                row,
                shard=name,
                index=index,
                source_sha256=RAW_SHAS[name],
                original_images=original_images,
                repair_root=repair_root,
                overlay=overlay[index] if name == "chemdraw.parquet" else None,
                attempt=attempts.get(index) if name == "chemdraw.parquet" else None,
                benchmark_hashes=hashes,
            )
            relative = result.image["path"]
            if relative in images and images[relative].image != result.image:
                raise ValueError("content-addressed catalog proof collision")
            images[relative] = result
            rows.append(result)
            if (index + 1) % 2000 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "full_source_image_heldout_preflight",
                            "shard": name,
                            "rows": index + 1,
                        }
                    ),
                    flush=True,
                )
        if len(rows) != SHARD_ROWS[name]:
            raise ValueError("full shard row count differs")
        planned[name] = rows
        print(
            json.dumps(
                {
                    "stage": "shard_preflight_complete",
                    "shard": name,
                    "rows": len(rows),
                    "heldout_exclusions": sum(bool(r.heldout_fields) for r in rows),
                    "repairs": sum(r.repaired for r in rows),
                }
            ),
            flush=True,
        )
    if (
        sum(len(rows) for rows in planned.values()) != 42835
        or sum(result.repaired for rows in planned.values() for result in rows) != 312
    ):
        raise ValueError("full source/repair denominator differs")
    catalog_bytes = sum(result.image["bytes"] for result in images.values())
    required = 2 * catalog_bytes + 20 * 1024**3
    if shutil.disk_usage(output.parent).free < required:
        raise ValueError(
            "private output + duplicate publication archive disk budget insufficient"
        )
    for name, expected_sha in input_pins.items():
        if file_sha(regular(Path(name))) != expected_sha:
            raise ValueError("source/receipt/database changed during preflight")
    output.mkdir(exist_ok=False)
    try:
        for name in ("images/original", "images/repair", "source", "train"):
            (output / name).mkdir(parents=True, exist_ok=True)
        for relative, result in images.items():
            destination = output / "images" / relative
            with (
                result.image_path.open("rb") as source,
                destination.open("xb") as target,
            ):
                shutil.copyfileobj(source, target, 8 * 1024**2)
            if (
                destination.stat().st_size != result.image["bytes"]
                or file_sha(destination) != result.image["sha256"]
            ):
                raise ValueError("materialized image full bytes differ")
        for name, rows in planned.items():
            for role in ("source", "train"):
                with pq.ParquetWriter(output / role / name, OUTPUT_SCHEMA) as writer:
                    for offset in range(0, len(rows), 128):
                        batch: list[Mapping[str, Any]] = [
                            r.row
                            for r in rows[offset : offset + 128]
                            if role == "source" or not r.heldout_fields
                        ]
                        if batch:
                            writer.write_table(
                                pa.Table.from_pylist(batch, schema=OUTPUT_SCHEMA)
                            )
        with (output / "heldout.jsonl").open("xb") as stream:
            for rows in planned.values():
                for result in rows:
                    if result.heldout_fields:
                        stream.write(
                            canonical(
                                {
                                    "source_row_id": result.row["source_row_id"],
                                    "fields": result.heldout_fields,
                                    "fingerprints": result.fingerprints,
                                    "repaired_research_variant": result.repaired,
                                }
                            )
                        )
        with (output / "image_inventory.jsonl").open("xb") as stream:
            for relative in sorted(images):
                stream.write(
                    canonical(dict(images[relative].image, path="images/" + relative))
                )
        counts = verify_materialized(output, planned, images)
        for name, expected_sha in input_pins.items():
            if file_sha(regular(Path(name))) != expected_sha:
                raise ValueError("source/receipt/database changed during preparation")
        files = []
        for relative in (
            *[
                role + "/" + name
                for role in ("source", "train")
                for name in sorted(SHARD_ROWS)
            ],
            "heldout.jsonl",
            "image_inventory.jsonl",
        ):
            path = owned_file(output, relative)
            files.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": file_sha(path),
                }
            )
        receipt = {
            "schema_version": 1,
            "kind": "complete_rl_labelled_rerender_with_heldout_exclusions",
            "complete": True,
            "materialization_verified": True,
            "training_ready": False,
            "training_started": False,
            "source_revision": RL_REVISION,
            "conversion_receipt_sha256": args.conversion_receipt_sha256,
            "repair_receipt_sha256": args.repair_receipt_sha256,
            "benchmark_database_sha256": args.benchmark_database_sha256,
            "preparation_source_sha256": file_sha(Path(__file__)),
            "row_contract_source_sha256": file_sha(
                project / "tricoder/data/rl_corpus.py"
            ),
            "counts": counts,
            "unique_image_bytes": catalog_bytes,
            "all_original_nonnull_media_byte_identical": True,
            "all_source_identity_prompt_answer_bytes_preserved": True,
            "original_data_modified": False,
            "original_images_recovered": 0,
            "original_full_corpus_reproduction": False,
            "all_four_heldout_fingerprints_recomputed": True,
            "unreleased_paper_heldout_identity_verified": False,
            "unseen_template_claim": False,
            "generated_code_executed_locally": False,
            "optimizer_inputs": ["train/" + name for name in sorted(SHARD_ROWS)],
            "source_views_are_not_optimizer_inputs": True,
            "image_dir": "images",
            "repair_program_family_counts": dict(
                Counter(a["program_family"] for a in attempts.values())
            ),
            "files": files,
            "input_pins": input_pins,
            "remaining_model_gates": [
                "original8B_native_processor_all_domains_and_repairs",
                "full_SFT_checkpoint",
                "GPU4_full_ViRL_runtime_and_schedule",
            ],
        }
        with (output / "receipt.json").open("xb") as stream:
            stream.write(canonical(receipt))
        print(
            json.dumps(
                {
                    "stage": "complete_materialization",
                    "output": str(output),
                    "receipt_sha256": file_sha(output / "receipt.json"),
                    "counts": counts,
                }
            ),
            flush=True,
        )
        return receipt
    except BaseException as error:
        with (output / "failure.json").open("xb") as stream:
            stream.write(
                canonical(
                    {
                        "complete": False,
                        "training_ready": False,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
            )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "project-root",
        "conversion-root",
        "repair-root",
        "benchmark-database",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in (
        "conversion-receipt-sha256",
        "repair-receipt-sha256",
        "benchmark-database-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    prepare(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
