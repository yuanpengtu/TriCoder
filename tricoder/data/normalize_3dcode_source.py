#!/usr/bin/env python3

"""Stream all 3DCodeData rows without choosing task or split semantics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import cast, Iterator, TextIO

import pyarrow.parquet as parquet
from tricoder.data.three_dcode_source import (
    THREEDCODE_SOURCE_COLUMNS,
    ThreeDCodeSourceRecord,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARQUET = PROJECT_ROOT / "datasets/3DCode/3DCodeData/data/train.parquet"
DEFAULT_ASSET_ROOT = PROJECT_ROOT / "datasets/3DCode/3DCodeData"
DEFAULT_SOURCE_REVISION = "0db485b63a2991231f0fad6c6e0dc01bcbbced1e"
DEFAULT_EXPECTED_ROW_COUNT = 12_963
DEFAULT_PARQUET_SHA256 = (
    "f5655cebf10ca5646dd2a24ef12fb9200eaa64ccdd88d6ce9626d3c773a3df28"
)
PARQUET_BATCH_SIZE = 64


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        while True:
            chunk = source_file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def iter_source_records(
    parquet_path: Path,
    asset_root: Path,
    source_revision: str = DEFAULT_SOURCE_REVISION,
    expected_row_count: int = DEFAULT_EXPECTED_ROW_COUNT,
    expected_parquet_sha256: str = DEFAULT_PARQUET_SHA256,
) -> Iterator[ThreeDCodeSourceRecord]:
    """Yield every pinned Parquet row and fail on missing/duplicate source IDs."""
    if expected_row_count <= 0:
        raise ValueError("expected_row_count must be positive")
    if (
        not isinstance(expected_parquet_sha256, str)
        or len(expected_parquet_sha256) != 64
        or any(char not in "0123456789abcdef" for char in expected_parquet_sha256)
    ):
        raise ValueError("expected_parquet_sha256 must be lowercase SHA-256")
    actual_parquet_sha256 = _sha256_file(parquet_path)
    if actual_parquet_sha256 != expected_parquet_sha256:
        raise ValueError(
            "3DCode Parquet SHA-256 differs from the pinned source artifact: "
            f"expected {expected_parquet_sha256}, found {actual_parquet_sha256}"
        )
    resolved_asset_root = asset_root.resolve(strict=True)
    source_file = parquet.ParquetFile(parquet_path)
    missing_columns = set(THREEDCODE_SOURCE_COLUMNS) - set(source_file.schema.names)
    if missing_columns:
        raise ValueError(
            f"3DCode Parquet is missing columns: {sorted(missing_columns)}"
        )

    source_record_ids: set[str] = set()
    row_count = 0
    for batch in source_file.iter_batches(
        batch_size=PARQUET_BATCH_SIZE,
        columns=list(THREEDCODE_SOURCE_COLUMNS),
    ):
        for row in batch.to_pylist():
            record = ThreeDCodeSourceRecord.from_parquet_row(
                row,
                asset_root=resolved_asset_root,
                source_revision=source_revision,
            )
            if record.source_record_id in source_record_ids:
                raise ValueError(
                    f"duplicate 3DCode source record ID: {record.source_record_id}"
                )
            source_record_ids.add(record.source_record_id)
            row_count += 1
            yield record

    if row_count != expected_row_count:
        raise ValueError(
            f"expected {expected_row_count} source rows; normalized {row_count}"
        )


def normalize_source_dataset(
    parquet_path: Path,
    asset_root: Path,
    source_revision: str = DEFAULT_SOURCE_REVISION,
    expected_row_count: int = DEFAULT_EXPECTED_ROW_COUNT,
    output_path: Path | None = None,
    overwrite: bool = False,
    expected_parquet_sha256: str = DEFAULT_PARQUET_SHA256,
) -> dict[str, object]:
    """Validate/stream source rows; optionally atomically write normalized JSONL."""
    if output_path is not None:
        resolved_asset_root = asset_root.resolve(strict=True)
        resolved_parquet_path = parquet_path.resolve(strict=True)
        resolved_output_path = output_path.resolve()
        if (
            resolved_output_path.is_relative_to(resolved_asset_root)
            or resolved_output_path == resolved_parquet_path
        ):
            raise ValueError(
                "normalized output must be outside the immutable source assets and Parquet input"
            )
    if output_path is not None and output_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}")

    rows_by_family: Counter[str] = Counter()
    exact_matches_by_variant: Counter[str] = Counter()
    source_rows = 0
    factory_root_rows = 0
    temporary_path: Path | None = None

    def consume_records(output_handle: TextIO | None) -> None:
        nonlocal source_rows, factory_root_rows
        for record in iter_source_records(
            parquet_path,
            asset_root,
            source_revision=source_revision,
            expected_row_count=expected_row_count,
            expected_parquet_sha256=expected_parquet_sha256,
        ):
            source_rows += 1
            factory_root_rows += int(record.factory_id.endswith("Factory"))
            rows_by_family[record.family_id] += 1
            for target in record.targets:
                exact_matches_by_variant[target.variant] += int(
                    target.source_target_exact_match
                )
            if output_handle is not None:
                output_handle.write(
                    json.dumps(
                        record.to_dict(),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )

    try:
        if output_path is None:
            consume_records(None)
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                consume_records(cast(TextIO, temporary_file))
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

        if output_path is not None and temporary_path is not None:
            if overwrite:
                os.replace(temporary_path, output_path)
            else:
                os.link(temporary_path, output_path)
                temporary_path.unlink()
            temporary_path = None
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    return {
        "source_rows": source_rows,
        "target_variants": source_rows * 2,
        "family_count": len(rows_by_family),
        "factory_root_rows": factory_root_rows,
        "exact_source_matches_by_variant": dict(
            sorted(exact_matches_by_variant.items())
        ),
        "training_split_assigned": False,
        "output_path": str(output_path) if output_path is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--source-revision", default=DEFAULT_SOURCE_REVISION)
    parser.add_argument(
        "--expected-row-count", type=int, default=DEFAULT_EXPECTED_ROW_COUNT
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.validate_only and args.output is not None:
        parser.error("--validate-only cannot be combined with --output")
    if not args.validate_only and args.output is None:
        parser.error("choose --validate-only or provide --output")

    summary = normalize_source_dataset(
        parquet_path=cast(Path, args.parquet),
        asset_root=cast(Path, args.asset_root),
        source_revision=cast(str, args.source_revision),
        expected_row_count=cast(int, args.expected_row_count),
        output_path=cast(Path | None, args.output),
        overwrite=cast(bool, args.overwrite),
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
