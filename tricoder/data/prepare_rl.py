#!/usr/bin/env python3
"""Losslessly convert released RL shards to EasyR1 lists of relative image paths.

Missing/invalid images retain their source rows and produce a nonzero exit code.
No target programs are executed. Each invocation publishes a new run directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import uuid
from itertools import zip_longest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tricoder.data.vinci_data import (
    decode_image,
    image_bytes,
    rl_record,
    RL_REVISION,
    RL_ROWS,
)

SHARD_ROWS = {
    "chart2code.parquet": 11477,
    "chemdraw.parquet": 2000,
    "icon2svg.parquet": 10000,
    "img2tex.parquet": 10000,
    "web2html.parquet": 9358,
}
SCHEMA = pa.schema(
    [
        ("problem", pa.string()),
        ("answer", pa.string()),
        ("images", pa.list_(pa.string())),
        ("source_row_id", pa.string()),
        ("source_shard", pa.string()),
        ("source_row_index", pa.int64()),
        ("source_parquet_sha256", pa.string()),
        ("image_sha256", pa.string()),
        ("image_status", pa.string()),
        ("conversion_error", pa.string()),
    ]
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_rows(path: Path, batch_size: int = 16):
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_size, use_threads=False
    ):
        yield from batch.to_pylist()


def source_id(shard: str, index: int) -> str:
    return f"{RL_REVISION}:{shard}:{index}"


def exact_code(text: str) -> str:
    """Remove only a single complete outer Markdown fence; keep code bytes exact."""
    match = re.fullmatch(r"```[^\n`]*\r?\n([\s\S]*?)\r?\n```", text)
    return match.group(1) if match else text


def investigate_repairs(
    source_dir: Path, candidates: list[tuple[Path, str]], output: Path
) -> dict:
    """Look up missing images by exact code, recording every match and ambiguity."""
    missing = {}
    for path in sorted(source_dir.iterdir()):
        if path.suffix != ".parquet":
            continue
        for index, row in enumerate(iter_rows(path)):
            if row["images"] is None:
                missing.setdefault(exact_code(row["answer"]), []).append(
                    source_id(path.name, index)
                )
    matches = {code: [] for code in missing}
    pins = []
    for path, target_key in candidates:
        pin = file_sha256(path)
        rows = pq.ParquetFile(path).metadata.num_rows
        pins.append(
            {
                "path": str(path.resolve()),
                "sha256": pin,
                "rows": rows,
                "target_key": target_key,
            }
        )
        for index, row in enumerate(iter_rows(path)):
            target = row[target_key]
            if not isinstance(target, str) or exact_code(target) not in missing:
                continue
            code = exact_code(target)
            try:
                payload = image_bytes(row["image"])
                with decode_image(payload):
                    pass
            except Exception:
                continue
            matches[code].append(
                {
                    "source": str(path.resolve()),
                    "source_row_index": index,
                    "source_parquet_sha256": pin,
                    "image_sha256": hashlib.sha256(payload).hexdigest(),
                    "target_sha256": hashlib.sha256(target.encode()).hexdigest(),
                }
            )
        if file_sha256(path) != pin:
            raise ValueError("repair candidate changed during lookup")
    entries = []
    for code, row_ids in missing.items():
        hits = matches[code]
        unique = {hit["image_sha256"] for hit in hits}
        entries.append(
            {
                "source_row_ids": row_ids,
                "exact_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "matches": hits,
                "unambiguous_image": len(unique) == 1,
            }
        )
    report = {
        "match_semantics": "exact code bytes after removal of one complete outer fence; no whitespace/code rewriting",
        "candidates": pins,
        "missing_rows": sum(map(len, missing.values())),
        "repairable_rows": sum(
            len(e["source_row_ids"]) for e in entries if e["unambiguous_image"]
        ),
        "repaired_rows": 0,
        "entries": entries,
    }
    with output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    return report


def convert_row(row: dict, shard: str, index: int, pin: str, image_dir: Path) -> dict:
    result = {
        "problem": row["problem"],
        "answer": row["answer"],
        "images": [],
        "source_row_id": source_id(shard, index),
        "source_shard": shard,
        "source_row_index": index,
        "source_parquet_sha256": pin,
        "image_sha256": None,
        "image_status": "missing",
        "conversion_error": None,
    }
    if row["images"] is None:
        result["conversion_error"] = (
            "source images is null; no image can be recovered without changing the corpus"
        )
        return result
    # Adapter validates the released prompt/target and preserves original bytes.
    # Retain schema/corruption failures in quarantine; never fabricate media.
    try:
        adapted = rl_record(row, image_dir, result["source_row_id"])
    except Exception as error:
        result.update(
            image_status="invalid", conversion_error=f"{type(error).__name__}: {error}"
        )
        return result
    path = Path(adapted["images"][0])
    result.update(
        images=[path.relative_to(image_dir.resolve()).as_posix()],
        image_sha256=adapted["image_sha256"],
        image_status="readable",
    )
    return result


def verify_shard(source: Path, output: Path, image_dir: Path, pin: str) -> dict:
    """Read every output row and every referenced image; compare to decoded source."""
    rows = readable = missing = 0
    sentinel = object()
    for index, pair in enumerate(
        zip_longest(iter_rows(source), iter_rows(output), fillvalue=sentinel)
    ):
        raw, converted = pair
        if raw is sentinel or converted is sentinel:
            raise ValueError(f"row count differs: {source.name}")
        expected = {
            "source_row_id": source_id(source.name, index),
            "source_shard": source.name,
            "source_row_index": index,
            "source_parquet_sha256": pin,
            "problem": raw["problem"],
            "answer": raw["answer"],
        }
        if any(converted[key] != value for key, value in expected.items()):
            raise ValueError(f"source identity/text differs at {source.name}:{index}")
        if raw["images"] is None:
            if (
                converted["images"] != []
                or converted["image_sha256"] is not None
                or converted["image_status"] != "missing"
                or not converted["conversion_error"]
            ):
                raise ValueError(f"missing-image row changed at {source.name}:{index}")
            missing += 1
        elif converted["image_status"] == "invalid":
            if converted["images"] or not converted["conversion_error"]:
                raise ValueError("invalid image row lost quarantine metadata")
            # Recheck the original failure; a valid row must not be mislabeled.
            try:
                payload = image_bytes(raw["images"])
                with decode_image(payload):
                    pass
                if (
                    not isinstance(raw["problem"], str)
                    or not raw["problem"].strip()
                    or raw["problem"].count("<image>") != 1
                    or not isinstance(raw["answer"], str)
                    or not raw["answer"].strip()
                ):
                    raise ValueError("invalid RL prompt/target")
            except Exception:
                pass
            else:
                raise ValueError(
                    f"valid source row incorrectly quarantined: {source.name}:{index}"
                )
            missing += 1
        else:
            payload = image_bytes(raw["images"])
            digest = hashlib.sha256(payload).hexdigest()
            if (
                converted["images"] != [f"{digest}.image"]
                or converted["image_sha256"] != digest
                or converted["image_status"] != "readable"
                or converted["conversion_error"]
            ):
                raise ValueError(f"image metadata differs at {source.name}:{index}")
            path = image_dir / converted["images"][0]
            if path.read_bytes() != payload:
                raise ValueError(
                    f"base64-to-binary round trip differs at {source.name}:{index}"
                )
            with decode_image(path.read_bytes()):
                pass
            readable += 1
        rows += 1
    if file_sha256(source) != pin:
        raise ValueError(f"source changed during conversion: {source}")
    return {
        "verified_rows": rows,
        "readable_images": readable,
        "missing_images": missing,
        "source_text_and_row_ids_verified": True,
        "base64_binary_roundtrip_verified": True,
    }


def prepare(
    source_dir: Path,
    output_dir: Path,
    image_dir: Path | None = None,
    expected: dict[str, int] | None = None,
    batch_size: int = 16,
    repair_candidates: list[tuple[Path, str]] | None = None,
) -> dict:
    expected = SHARD_ROWS if expected is None else expected
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    paths = sorted(p for p in source_dir.iterdir() if p.suffix == ".parquet")
    if {p.name for p in paths} != set(expected):
        raise ValueError("source shard inventory differs")
    for path in paths:
        if pq.ParquetFile(path).metadata.num_rows != expected[path.name]:
            raise ValueError(f"source row count differs: {path.name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / (
        time.strftime("conversion_%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:12]
    )
    run_dir.mkdir()
    image_dir = image_dir if image_dir is not None else run_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    if image_dir.is_symlink():
        raise ValueError("image root must not be a symlink")
    image_dir = image_dir.resolve()
    report = {
        "schema_version": 1,
        "source_repository": "DocTron-Hub/VinciCoder-42k-RL",
        "source_revision": RL_REVISION,
        "output_dir": str(run_dir.resolve()),
        "image_dir": str(image_dir),
        "shards": [],
        "complete": False,
        "training_ready": False,
        "rows_dropped": 0,
        "row_id_semantics": "released_revision:parquet_filename:zero_based_row_index",
        "path_semantics": "images is list[string], relative to EasyR1 data.image_dir; pass the receipt image_dir as that root",
    }
    started = time.monotonic()
    if repair_candidates is not None:
        report["repair_investigation"] = investigate_repairs(
            source_dir, repair_candidates, run_dir / "repair_lookup.json"
        )
        if report["repair_investigation"]["repairable_rows"]:
            # Restoring requires a separate variant so the released source remains pinned.
            # Report candidates explicitly rather than silently mutating the source image.
            report["repair_candidates_available"] = True
    for path in paths:
        pin = file_sha256(path)
        output = run_dir / path.name
        index = 0
        with pq.ParquetWriter(output, SCHEMA, compression="zstd") as writer:
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=batch_size, use_threads=False
            ):
                records = []
                for row in batch.to_pylist():
                    records.append(convert_row(row, path.name, index, pin, image_dir))
                    index += 1
                writer.write_table(pa.Table.from_pylist(records, schema=SCHEMA))
        verified = verify_shard(path, output, image_dir, pin)
        shard = {
            "source": str(path.resolve()),
            "source_parquet_sha256": pin,
            "output": output.name,
            "output_sha256": file_sha256(output),
            "expected_rows": expected[path.name],
            "output_rows": index,
            **verified,
        }
        if index != expected[path.name] or verified["verified_rows"] != index:
            raise ValueError(f"conversion incomplete: {path.name}")
        report["shards"].append(shard)
        print(json.dumps(shard), flush=True)
    report.update(
        rows=sum(s["output_rows"] for s in report["shards"]),
        readable_images=sum(s["readable_images"] for s in report["shards"]),
        missing_images=sum(s["missing_images"] for s in report["shards"]),
        expected_rows=sum(expected.values()),
        elapsed_seconds=round(time.monotonic() - started, 3),
    )
    report["complete"] = report["rows"] == report["expected_rows"]
    report["all_images_readable"] = report["missing_images"] == 0
    report["training_ready"] = report["complete"] and report["all_images_readable"]
    # All missing row IDs are in the output, not a truncated sample.
    quarantine = run_dir / "quarantine.jsonl"
    report["missing_image_rows"] = []
    with quarantine.open("x") as stream:
        for p in paths:
            for r in iter_rows(run_dir / p.name):
                if r["image_status"] != "readable":
                    report["missing_image_rows"].append(r["source_row_id"])
                    stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    report["quarantine"] = quarantine.name
    report["quarantine_sha256"] = file_sha256(quarantine)
    report["conversion_complete"] = report["complete"]
    report["complete"] = report["training_ready"]
    receipt = run_dir / "receipt.json"
    with receipt.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in {"shards", "missing_image_rows", "repair_investigation"}
            }
        ),
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--image-dir",
        type=Path,
        help="EasyR1 data.image_dir root; default: unique run/images",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--investigate-repairs",
        action="store_true",
        help="Exact missing-image code lookup in local SFT molecules and CoSyn chemical",
    )
    parser.add_argument(
        "--resume-run",
        type=Path,
        help="Verify and finalize an interrupted invocation-owned conversion",
    )
    args = parser.parse_args()
    if args.resume_run:
        run = args.resume_run.resolve(strict=True)
        if (
            not run.is_relative_to(args.output_dir.resolve())
            or (run / "receipt.json").exists()
        ):
            raise ValueError(
                "resume requires an unfinished conversion in the requested output directory"
            )
        source = args.source_dir or args.project_root / "datasets/VinciCoder-42k-RL"
        shards = []
        for name, count in SHARD_ROWS.items():
            path = source / name
            converted = run / name
            try:
                complete = (
                    converted.is_file()
                    and pq.ParquetFile(converted).metadata.num_rows == count
                )
            except pa.ArrowInvalid:
                complete = False
            if not complete:
                if converted.exists():
                    converted.rename(
                        run / (name + ".interrupted-" + uuid.uuid4().hex[:8])
                    )
                pin = file_sha256(path)
                index = 0
                with pq.ParquetWriter(converted, SCHEMA, compression="zstd") as writer:
                    for batch in pq.ParquetFile(path).iter_batches(
                        batch_size=16, use_threads=False
                    ):
                        records = [
                            convert_row(row, name, index + offset, pin, run / "images")
                            for offset, row in enumerate(batch.to_pylist())
                        ]
                        writer.write_table(pa.Table.from_pylist(records, schema=SCHEMA))
                        index += len(records)
            pin = file_sha256(path)
            verified = verify_shard(path, converted, run / "images", pin)
            shard = {
                "source": str(path.resolve()),
                "source_parquet_sha256": pin,
                "output": name,
                "output_sha256": file_sha256(converted),
                "expected_rows": count,
                "output_rows": count,
                **verified,
            }
            shards.append(shard)
            print(json.dumps(shard), flush=True)
        missing = sum(s["missing_images"] for s in shards)
        report = {
            "schema_version": 1,
            "source_repository": "DocTron-Hub/VinciCoder-42k-RL",
            "source_revision": RL_REVISION,
            "output_dir": str(run),
            "image_dir": str(run / "images"),
            "shards": shards,
            "rows": RL_ROWS,
            "expected_rows": RL_ROWS,
            "readable_images": RL_ROWS - missing,
            "missing_images": missing,
            "conversion_complete": True,
            "all_images_readable": not missing,
            "complete": not missing,
            "training_ready": not missing,
            "rows_dropped": 0,
        }
        quarantine = run / "quarantine.jsonl"
        with quarantine.open("x") as stream:
            for name in SHARD_ROWS:
                for row in iter_rows(run / name):
                    if row["image_status"] != "readable":
                        stream.write(json.dumps(row) + "\n")
        report.update(
            quarantine=quarantine.name, quarantine_sha256=file_sha256(quarantine)
        )
        (run / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({k: v for k, v in report.items() if k != "shards"}), flush=True
        )
        return 0 if report["training_ready"] else 2
    candidates = None
    if args.investigate_repairs:
        root = args.project_root / "datasets"
        candidates = [
            (
                root / "VinciCoder-1.6M-SFT/plot2code_molecule.parquet",
                "assistant_content",
            ),
            (root / "CoSyn-400K/chemical/train-00000-of-00001.parquet", "code"),
            (root / "CoSyn-400K/chemical/validation-00000-of-00001.parquet", "code"),
        ]
    report = prepare(
        args.source_dir or args.project_root / "datasets/VinciCoder-42k-RL",
        args.output_dir,
        args.image_dir,
        batch_size=args.batch_size,
        repair_candidates=candidates,
    )
    if report["expected_rows"] != RL_ROWS:
        raise ValueError("released RL total differs")
    return 0 if report["training_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
