#!/usr/bin/env python3
"""Heldout benchmark fingerprints and receipt-gated SFT/RL SQLite overlap joins.

Serial, bounded-memory, local-only audit. Never executes code or filters training.
Exact target bytes and optional fence/line-ending normalization are distinct tests.
Zero matches cannot establish absence of template, semantic or rendering overlap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import tarfile
import time
import uuid
import zipfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tricoder.data.vinci_data import (
    decode_image,
    image_bytes,
    RL_REVISION,
    RL_ROWS,
    SFT_REVISION,
    SFT_ROWS,
)

HASH_COLUMNS = ("image_sha", "pixel_sha", "target_sha", "code_sha")
CANONICAL_SEMANTICS = "UTF-8 text; normalize CRLF/CR to LF, remove one complete outer Markdown fence, strip boundary whitespace; preserve internal code; not semantic equivalence"


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_sha256(target: bytes | str | None) -> str | None:
    if target is None:
        return None
    text = target.decode("utf-8") if isinstance(target, bytes) else target
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    match = re.fullmatch(r"```[^\n`]*\n([\s\S]*?)\n```", text)
    if match:
        text = match.group(1).strip()
    return sha256(text.encode())


def fingerprints(payload: bytes, target: bytes | str | None) -> dict:
    target_bytes = target.encode("utf-8") if isinstance(target, str) else target
    result = {
        "image_sha": sha256(payload),
        "pixel_sha": None,
        "target_sha": sha256(target_bytes) if target_bytes is not None else None,
        "code_sha": code_sha256(target),
        "error": None,
    }
    try:
        with decode_image(payload) as image:
            with image.convert("RGB") as rgb:
                result["pixel_sha"] = sha256(
                    f"{image.width}:{image.height}:RGB:".encode() + rgb.tobytes()
                )
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def connect(path: Path, readonly: bool = False) -> sqlite3.Connection:
    connection = sqlite3.connect(
        path.resolve().as_uri() + ("?mode=ro" if readonly else "?mode=rwc"), uri=True
    )
    connection.execute("PRAGMA cache_size=-8192")
    connection.execute("PRAGMA temp_store=FILE")
    return connection


def create_benchmark_schema(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        CREATE TABLE benchmark_rows (
            id INTEGER PRIMARY KEY, benchmark TEXT NOT NULL, split TEXT NOT NULL,
            sample_id TEXT NOT NULL, source TEXT NOT NULL,
            image_sha TEXT, pixel_sha TEXT, target_sha TEXT, code_sha TEXT, error TEXT,
            UNIQUE(benchmark, sample_id));
        CREATE TABLE variants (
            bench_id INTEGER NOT NULL REFERENCES benchmark_rows(id), source TEXT NOT NULL,
            image_sha TEXT, pixel_sha TEXT, target_sha TEXT, code_sha TEXT, error TEXT,
            UNIQUE(bench_id, source));
        CREATE TABLE pins (source TEXT PRIMARY KEY, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL);
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """)
    for column in HASH_COLUMNS:
        connection.execute(f"CREATE INDEX bench_{column} ON benchmark_rows({column})")
        connection.execute(
            f"CREATE INDEX variant_{column} ON variants({column},bench_id)"
        )
    connection.execute("CREATE INDEX bench_group ON benchmark_rows(benchmark)")


def add_benchmark(
    connection: sqlite3.Connection,
    benchmark: str,
    split: str,
    sample_id: str,
    source: str,
    payload: bytes,
    target: bytes | str | None,
) -> int:
    if split not in {"test", "validation"}:
        raise ValueError("only heldout test/validation identities are allowed")
    hashes = fingerprints(payload, target)
    values = [hashes[column] for column in (*HASH_COLUMNS, "error")]
    cursor = connection.execute(
        "INSERT INTO benchmark_rows(benchmark,split,sample_id,source,image_sha,pixel_sha,target_sha,code_sha,error) VALUES (?,?,?,?,?,?,?,?,?)",
        (benchmark, split, sample_id, source, *values),
    )
    bench_id = cursor.lastrowid
    connection.execute(
        "INSERT INTO variants VALUES (?,?,?,?,?,?,?)", (bench_id, source, *values)
    )
    return bench_id


def add_alias(
    connection: sqlite3.Connection, source: str, payload: bytes, target: str
) -> int:
    """D2C HF 'train' is a benchmark packaging alias; prove each identity by pixels+code."""
    hashes = fingerprints(payload, target)
    matches = connection.execute(
        "SELECT id FROM benchmark_rows WHERE benchmark='design2code' AND pixel_sha=? AND code_sha=?",
        (hashes["pixel_sha"], hashes["code_sha"]),
    ).fetchall()
    if len(matches) != 1 or hashes["error"]:
        raise ValueError(
            f"Design2Code alias must map to exactly one pixel+code identity: {source}"
        )
    bench_id = matches[0][0]
    connection.execute(
        "INSERT INTO variants VALUES (?,?,?,?,?,?,?)",
        (bench_id, source, *(hashes[c] for c in (*HASH_COLUMNS, "error"))),
    )
    return bench_id


def pin_file(connection: sqlite3.Connection, path: Path) -> str:
    digest = file_sha256(path)
    source = str(path.resolve())
    old = connection.execute(
        "SELECT sha256 FROM pins WHERE source=?", (source,)
    ).fetchone()
    if old is not None and old[0] != digest:
        raise ValueError(f"source changed since previous pin: {path}")
    connection.execute(
        "INSERT OR IGNORE INTO pins VALUES (?,?,?)",
        (source, digest, path.stat().st_size),
    )
    return digest


def assert_count(connection: sqlite3.Connection, benchmark: str, expected: int) -> None:
    actual = connection.execute(
        "SELECT COUNT(*) FROM benchmark_rows WHERE benchmark=?", (benchmark,)
    ).fetchone()[0]
    if actual != expected:
        raise ValueError(f"{benchmark}: expected {expected} heldout rows, got {actual}")


def add_parquet(
    connection: sqlite3.Connection,
    path: Path,
    benchmark: str,
    split: str,
    target_key: str | None,
    expected: int | None = None,
    filename_prefix: str | None = None,
) -> dict:
    prefix = filename_prefix or split + "-"
    if filename_prefix and (
        split != "test"
        or prefix
        not in {
            config + "-test-"
            for config in ("python_matplotlib", "python_plotly", "r_plotly")
        }
    ):
        raise ValueError(
            "only explicitly config-test named Plot2Code parquet prefixes are allowed"
        )
    if split not in {"test", "validation"} or not path.name.startswith(prefix):
        raise ValueError(f"not a heldout parquet split: {path}")
    parquet = pq.ParquetFile(path)
    if target_key is not None and target_key not in parquet.schema_arrow.names:
        raise ValueError(f"target schema missing {target_key}: {path}")
    pin_file(connection, path)
    index = 0
    columns = ["image"] + ([target_key] if target_key else [])
    for batch in parquet.iter_batches(
        batch_size=16, columns=columns, use_threads=False
    ):
        for row in batch.to_pylist():
            payload = image_bytes(row["image"])
            target = row[target_key] if target_key else None
            if target_key and (not isinstance(target, str) or not target):
                raise ValueError(f"invalid target: {path}:{index}")
            add_benchmark(
                connection,
                benchmark,
                split,
                f"{path.name}:{index}",
                f"{path.resolve()}:{index}",
                payload,
                target,
            )
            index += 1
        connection.commit()
    print(
        json.dumps({"benchmark": benchmark, "rows": index, "target_key": target_key}),
        flush=True,
    )
    if index != parquet.metadata.num_rows or (
        expected is not None and index != expected
    ):
        raise ValueError(f"heldout parquet count differs: {path}")
    return {
        "path": str(path.resolve()),
        "benchmark": benchmark,
        "split": split,
        "rows": index,
        "target_key": target_key,
        "schema": parquet.schema_arrow.names,
    }


def build_benchmarks(root: Path, database: Path) -> dict:
    """Use bounded known directory layouts and selected archive members, no extraction."""
    connection = connect(database)
    create_benchmark_schema(connection)
    schemas = []
    chart = root / "ChartMimic/dataset-iclr.tar.gz"
    pin_file(connection, chart)
    subsets = {
        "direct_600": 600,
        "direct_1800": 1800,
        "customized_600": 600,
        "customized_1800": 1800,
    }
    targets, image_names = {}, set()
    # Two linear gzip passes, retaining only small code strings. Random member
    # seeks would repeatedly decompress the archive and compete with the parent.
    with tarfile.open(chart, "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or name.split("/")[0] not in subsets:
                continue
            if name.endswith(".png"):
                if name[:-4] in image_names:
                    raise ValueError("duplicate ChartMimic PNG member")
                image_names.add(name[:-4])
            elif name.endswith(".py"):
                if name[:-3] in targets:
                    raise ValueError("duplicate ChartMimic code member")
                with archive.extractfile(member) as stream:
                    targets[name[:-3]] = stream.read()
    if image_names != set(targets):
        raise ValueError("ChartMimic PNG/code IDs differ")
    for subset, expected in subsets.items():
        if sum(name.startswith(subset + "/") for name in image_names) != expected:
            raise ValueError(f"ChartMimic PNG/code count differs: {subset}")
    with tarfile.open(chart, "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if (
                not member.isfile()
                or not name.endswith(".png")
                or name[:-4] not in image_names
            ):
                continue
            subset = name.split("/")[0]
            with archive.extractfile(member) as stream:
                add_benchmark(
                    connection,
                    "chartmimic/" + subset,
                    "test",
                    name[:-4],
                    f"{chart.resolve()}::{name}",
                    stream.read(),
                    targets[name[:-4]],
                )
    for subset, expected in subsets.items():
        assert_count(connection, "chartmimic/" + subset, expected)
        print(
            json.dumps({"benchmark": "chartmimic/" + subset, "rows": expected}),
            flush=True,
        )
    connection.commit()
    svg_json, svg_zip = root / "UniSVG/test.json", root / "UniSVG/png.zip"
    pin_file(connection, svg_json)
    pin_file(connection, svg_zip)
    with zipfile.ZipFile(svg_zip) as archive:
        for index, row in enumerate(json.loads(svg_json.read_bytes())):
            if row["type"] != "ISVGEN":
                continue
            name = "png/" + row["image_path"]
            add_benchmark(
                connection,
                "unisvg/ISVGEN",
                "test",
                str(index),
                f"{svg_json.resolve()}:{index}::{name}",
                archive.read(name),
                row["a_text"],
            )
    assert_count(connection, "unisvg/ISVGEN", 1000)
    print(json.dumps({"benchmark": "unisvg/ISVGEN", "rows": 1000}), flush=True)
    design = root / "Design2Code"
    files = list(design.iterdir())
    png, html = (
        {p.stem: p for p in files if p.suffix == extension}
        for extension in (".png", ".html")
    )
    if set(png) != set(html) or len(png) != 484:
        raise ValueError("Design2Code canonical PNG/HTML inventory differs")
    for sample in sorted(png):
        pin_file(connection, png[sample])
        pin_file(connection, html[sample])
        add_benchmark(
            connection,
            "design2code",
            "test",
            sample,
            str(png[sample].resolve()),
            png[sample].read_bytes(),
            html[sample].read_bytes(),
        )
    alias = root / "Design2Code-hf/data/train-00000-of-00001.parquet"
    pin_file(connection, alias)
    aliases = set()
    alias_count = 0
    for batch in pq.ParquetFile(alias).iter_batches(batch_size=8, use_threads=False):
        for row in batch.to_pylist():
            bench_id = add_alias(
                connection,
                f"{alias.resolve()}:{alias_count}",
                image_bytes(row["image"]),
                row["text"],
            )
            if bench_id in aliases:
                raise ValueError("Design2Code alias maps duplicate canonical identity")
            aliases.add(bench_id)
            alias_count += 1
    if alias_count != 484 or len(aliases) != 484:
        raise ValueError("Design2Code alias inventory differs")
    print(
        json.dumps(
            {
                "benchmark": "design2code",
                "canonical_rows": 484,
                "proven_alias_rows": alias_count,
            }
        ),
        flush=True,
    )
    connection.commit()
    for category in ("algorithm", "equation", "plot", "table", "wild", "wild_legacy"):
        directory = root / "Image2Struct-latex" / category
        paths = sorted(
            p
            for p in directory.iterdir()
            if p.suffix == ".parquet" and p.name.split("-")[0] in {"test", "validation"}
        )
        required = (
            {"validation"}
            if category in {"wild", "wild_legacy"}
            else {"test", "validation"}
        )
        if {p.name.split("-")[0] for p in paths} != required:
            raise ValueError(f"Image2Struct heldout split missing: {category}")
        for path in paths:
            split = path.name.split("-")[0]
            target = (
                "structure"
                if "structure" in pq.ParquetFile(path).schema_arrow.names
                else None
            )
            if target is None and category not in {"wild", "wild_legacy"}:
                raise ValueError(f"Image2Struct target missing: {category}")
            schemas.append(
                add_parquet(
                    connection, path, f"image2struct/{category}/{split}", split, target
                )
            )
    schemas.append(
        add_parquet(
            connection,
            root / "CoSyn-400K/chemical/validation-00000-of-00001.parquet",
            "cosyn/chemical/validation",
            "validation",
            "code",
            128,
        )
    )
    # HF mirrors can expose data/*.parquet or config/test/*.parquet. The local
    # released mirror instead has config/test/metadata.jsonl + file_name PNGs.
    plot = root / "TencentPlot2Code"
    if not plot.is_dir():
        plot = root / "Plot2Code"
    plot_rows = {}
    for config in ("python_matplotlib", "python_plotly", "r_plotly"):
        candidates = [plot / config, plot / "data" / config]
        directory = next((p for p in candidates if p.is_dir()), None)
        if directory is None:
            # Alternate HF layout: bounded data/*.parquet, explicitly config+
            # test named. Never infer that an arbitrary parquet is heldout.
            flat = plot / "data"
            paths = (
                sorted(
                    p
                    for p in flat.iterdir()
                    if p.is_file()
                    and p.suffix == ".parquet"
                    and p.name.startswith(config + "-test-")
                )
                if flat.is_dir()
                else []
            )
            if not paths:
                raise ValueError(
                    f"Tencent Plot2Code config/test inventory missing: {config}"
                )
            plot_rows[config] = 0
            for path in paths:
                schema = pq.ParquetFile(path).schema_arrow.names
                if "code" not in schema:
                    raise ValueError(
                        f"inspect Plot2Code target schema before using: {path}: {schema}"
                    )
                item = add_parquet(
                    connection,
                    path,
                    "plot2code/" + config,
                    "test",
                    "code",
                    filename_prefix=config + "-test-",
                )
                schemas.append(item)
                plot_rows[config] += item["rows"]
            connection.commit()
            continue
        heldout = directory / "test"
        metadata = heldout / "metadata.jsonl"
        if metadata.is_file():
            pin_file(connection, metadata)
            count = 0
            with metadata.open() as stream:
                for index, line in enumerate(stream):
                    row = json.loads(line)
                    path = heldout / row["file_name"]
                    if not path.resolve().is_relative_to(heldout.resolve()):
                        raise ValueError("Plot2Code file_name escapes test directory")
                    pin_file(connection, path)
                    add_benchmark(
                        connection,
                        "plot2code/" + config,
                        "test",
                        str(index),
                        f"{metadata.resolve()}:{index}",
                        path.read_bytes(),
                        row["code"],
                    )
                    count += 1
            plot_rows[config] = count
            schemas.append(
                {
                    "benchmark": "plot2code/" + config,
                    "split": "test",
                    "rows": count,
                    "format": "metadata.jsonl + PNG",
                    "target_key": "code",
                    "image_key": "file_name",
                }
            )
        else:
            paths = sorted(
                p
                for folder in [directory, heldout, directory / "data"]
                if folder.is_dir()
                for p in folder.iterdir()
                if p.suffix == ".parquet" and p.name.startswith("test-")
            )
            if not paths:
                raise ValueError(f"Tencent Plot2Code heldout files missing: {config}")
            plot_rows[config] = 0
            for path in paths:
                schema = pq.ParquetFile(path).schema_arrow.names
                if "code" not in schema:
                    raise ValueError(
                        f"inspect Plot2Code target schema before using: {path}: {schema}"
                    )
                item = add_parquet(
                    connection, path, "plot2code/" + config, "test", "code"
                )
                schemas.append(item)
                plot_rows[config] += item["rows"]
        connection.commit()
    if plot_rows["python_matplotlib"] != 132:
        raise ValueError("official Plot2Code matplotlib count differs from 132")
    # Catch post-read source changes; receipts pin exact local bytes, not inferred revisions.
    for source, digest in connection.execute("SELECT source,sha256 FROM pins"):
        if file_sha256(Path(source)) != digest:
            raise ValueError(f"benchmark source changed while fingerprinting: {source}")
    report = benchmark_summary(connection)
    report.update(
        schemas=schemas,
        design2code_alias_rows=alias_count,
        plot2code_counts=plot_rows,
        canonical_code_semantics=CANONICAL_SEMANTICS,
        scope="ChartMimic selected evaluation directories, UniSVG test ISVGEN, Design2Code 484 canonical + proven HF packaging aliases, every local Image2Struct category test/validation, CoSyn chemical validation128, Tencent Plot2Code test configs; no benchmark training labels",
        source_pins=[
            dict(source=s, sha256=h, bytes=n)
            for s, h, n in connection.execute("SELECT * FROM pins ORDER BY source")
        ],
    )
    connection.execute(
        "INSERT INTO metadata VALUES ('receipt',?)", (json.dumps(report),)
    )
    connection.commit()
    connection.close()
    report["database_sha256"] = file_sha256(database)
    return report


def benchmark_summary(connection: sqlite3.Connection) -> dict:
    groups = []
    for benchmark, split, count in connection.execute(
        "SELECT benchmark,split,COUNT(*) FROM benchmark_rows GROUP BY benchmark,split ORDER BY benchmark"
    ):
        coverage = {
            column: connection.execute(
                f"SELECT COUNT(*) FROM benchmark_rows WHERE benchmark=? AND {column} IS NOT NULL",
                (benchmark,),
            ).fetchone()[0]
            for column in HASH_COLUMNS
        }
        errors = connection.execute(
            "SELECT COUNT(*) FROM benchmark_rows WHERE benchmark=? AND error IS NOT NULL",
            (benchmark,),
        ).fetchone()[0]
        groups.append(
            {
                "benchmark": benchmark,
                "split": split,
                "rows": count,
                "fingerprint_coverage": coverage,
                "image_errors": errors,
            }
        )
    return {
        "schema_version": 1,
        "heldout_only": True,
        "canonical_rows": sum(g["rows"] for g in groups),
        "variant_rows": connection.execute("SELECT COUNT(*) FROM variants").fetchone()[
            0
        ],
        "groups": groups,
        "image_errors": sum(g["image_errors"] for g in groups),
        "target_unavailable_rows": sum(
            g["rows"] - g["fingerprint_coverage"]["target_sha"] for g in groups
        ),
        "pixel_semantics": "SHA256(f'{width}:{height}:RGB:'.encode() + image.convert('RGB').tobytes()) at original dimensions; no resize",
        "exact_semantics": "SHA256 original image bytes and original UTF-8 assistant/benchmark target bytes",
    }


def discover_training_receipts(
    project: Path, directory: Path
) -> tuple[list[dict], dict]:
    """One check of the twenty official shard receipts; never poll or wait for them."""
    receipts, pending = [], []
    counts = Counter()
    for kind, folder, shards in [
        ("sft", "VinciCoder-1.6M-SFT", 15),
        ("rl", "VinciCoder-42k-RL", 5),
    ]:
        paths = sorted(
            p
            for p in (project / "datasets" / folder).iterdir()
            if p.suffix == ".parquet"
        )
        if len(paths) != shards:
            raise ValueError(f"{kind}: source shard inventory incomplete")
        for path in paths:
            receipt_path = directory / f"{kind}-{path.stem}.json"
            database = directory / f"{kind}-{path.stem}.sqlite"
            if not receipt_path.is_file() or not database.is_file():
                pending.append(
                    {
                        "kind": kind,
                        "shard": path.name,
                        "reason": "receipt/database missing",
                    }
                )
                continue
            receipt = json.loads(receipt_path.read_text())
            expected = pq.ParquetFile(path).metadata.num_rows
            if (
                not receipt.get("complete")
                or receipt.get("rows") != expected
                or receipt.get("expected_rows") != expected
            ):
                pending.append(
                    {
                        "kind": kind,
                        "shard": path.name,
                        "reason": "receipt incomplete/count differs",
                    }
                )
                continue
            identity = receipt["identity"]
            if (
                identity["kind"] != kind
                or Path(receipt["shard"]).resolve() != path.resolve()
                or Path(receipt["row_database"]).resolve() != database.resolve()
            ):
                raise ValueError(f"receipt identity differs: {receipt_path}")
            receipts.append(
                {
                    "kind": kind,
                    "source": str(path.resolve()),
                    "database": str(database.resolve()),
                    "receipt": str(receipt_path.resolve()),
                    "receipt_sha256": file_sha256(receipt_path),
                    "rows": expected,
                    "failures": receipt["failures"],
                    "identity": identity,
                }
            )
            counts[kind] += expected
    ready = len(receipts) == 20 and dict(counts) == {"sft": SFT_ROWS, "rl": RL_ROWS}
    return receipts, {
        "ready": ready,
        "complete_receipts": len(receipts),
        "expected_receipts": 20,
        "complete_rows": dict(counts),
        "expected_rows": {"sft": SFT_ROWS, "rl": RL_ROWS},
        "pending": pending,
    }


def create_training_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        "CREATE TABLE training_rows(kind TEXT NOT NULL, shard TEXT NOT NULL, row_id INTEGER NOT NULL, image_sha TEXT, pixel_sha TEXT, target_sha TEXT, code_sha TEXT, error TEXT, PRIMARY KEY(kind,shard,row_id))"
    )


def ingest_training(
    connection: sqlite3.Connection, receipts: list[dict], canonical: bool
) -> list[dict]:
    pins = []
    create_training_schema(connection)
    for item in receipts:
        source, database = Path(item["source"]), Path(item["database"])
        if file_sha256(source) != item["identity"]["shard_sha256"]:
            raise ValueError(f"training source pin differs: {source}")
        pin = file_sha256(database)
        with connect(database, readonly=True) as shard:
            columns = {row[1] for row in shard.execute("PRAGMA table_info(rows)")}
            if not {"id", "image_sha", "pixel_sha", "target_sha", "error"} <= columns:
                raise ValueError(f"training fingerprint schema differs: {database}")
            count, low, high = shard.execute(
                "SELECT COUNT(*),MIN(id),MAX(id) FROM rows"
            ).fetchone()
            if count != item["rows"] or low != 0 or high != count - 1:
                raise ValueError(f"training row IDs/count differ: {database}")
            errors = shard.execute(
                "SELECT COUNT(*) FROM rows WHERE error IS NOT NULL"
            ).fetchone()[0]
            if errors != item["failures"]:
                raise ValueError(f"training error count differs: {database}")
            cursor = shard.execute(
                "SELECT id,image_sha,pixel_sha,target_sha,error FROM rows ORDER BY id"
            )
            while rows := cursor.fetchmany(2048):
                connection.executemany(
                    "INSERT INTO training_rows VALUES (?,?,?,?,?,?,?,?)",
                    [
                        (item["kind"], source.name, r[0], r[1], r[2], r[3], None, r[4])
                        for r in rows
                    ],
                )
            connection.commit()
        # The image/token auditor leaves all hashes NULL on a row failure.
        # Recover exact assistant text hashes from the original target column,
        # without fabricating an image hash or discarding that row.
        if canonical or errors:
            target_key = "assistant_content" if item["kind"] == "sft" else "answer"
            index = 0
            for batch in pq.ParquetFile(source).iter_batches(
                batch_size=128, columns=[target_key], use_threads=False
            ):
                updates = []
                for row in batch.to_pylist():
                    target = row[target_key]
                    if not isinstance(target, str):
                        raise ValueError(f"non-text canonical target: {source}:{index}")
                    old = connection.execute(
                        "SELECT target_sha FROM training_rows WHERE kind=? AND shard=? AND row_id=?",
                        (item["kind"], source.name, index),
                    ).fetchone()[0]
                    if old is not None and old != sha256(target.encode()):
                        raise ValueError(
                            f"raw target disagrees with shard fingerprint: {source}:{index}"
                        )
                    updates.append(
                        (
                            sha256(target.encode()),
                            code_sha256(target) if canonical else None,
                            item["kind"],
                            source.name,
                            index,
                        )
                    )
                    index += 1
                connection.executemany(
                    "UPDATE training_rows SET target_sha=?,code_sha=? WHERE kind=? AND shard=? AND row_id=?",
                    updates,
                )
                connection.commit()
            if (
                index != item["rows"]
                or file_sha256(source) != item["identity"]["shard_sha256"]
            ):
                raise ValueError(
                    f"canonical target source changed/count differs: {source}"
                )
        if file_sha256(database) != pin:
            raise ValueError(f"training database changed during ingestion: {database}")
        pins.append(
            {
                **item,
                "database_sha256": pin,
                "exact_target_hashes_recovered_from_raw_on_failure": bool(errors),
                "canonical_code_enabled": canonical,
            }
        )
        print(
            json.dumps(
                {
                    "ingested": source.name,
                    "kind": item["kind"],
                    "rows": count,
                    "failures": errors,
                }
            ),
            flush=True,
        )
    for column in HASH_COLUMNS:
        connection.execute(
            f"CREATE INDEX train_{column} ON training_rows(kind,{column})"
        )
    connection.commit()
    return pins


def hash_stats(connection: sqlite3.Connection, kind: str, column: str) -> dict:
    if column not in HASH_COLUMNS:
        raise ValueError("invalid fingerprint column")
    row = connection.execute(
        f"""SELECT COUNT(*),COALESCE(SUM(n),0),COALESCE(SUM(n-1),0),
        COALESCE(SUM(CASE WHEN n>1 THEN 1 ELSE 0 END),0),COALESCE(SUM(n*(n-1)/2),0)
        FROM (SELECT {column},COUNT(*) n FROM training_rows WHERE kind=? AND {column} IS NOT NULL GROUP BY {column})""",
        (kind,),
    ).fetchone()
    return dict(
        zip(
            (
                "distinct_hashes",
                "fingerprinted_rows",
                "duplicate_excess_rows",
                "duplicate_hash_groups",
                "duplicate_pairs",
            ),
            row,
        )
    )


def overlap_report(connection: sqlite3.Connection, canonical: bool = False) -> dict:
    """Count source rows and unique benchmark identities, never inflate via alias joins."""
    columns = HASH_COLUMNS if canonical else HASH_COLUMNS[:3]
    groups = [
        r[0]
        for r in connection.execute(
            "SELECT DISTINCT benchmark FROM benchmark_rows ORDER BY benchmark"
        )
    ]
    report = {
        "by_training_kind": {},
        "sft_rl_intersection": {},
        "canonical_code_enabled": canonical,
        "canonical_code_semantics": CANONICAL_SEMANTICS
        if canonical
        else "not computed for training; exact target zeros do not imply absence of code overlap",
        "limitations": "exact/pixel/normalized-text overlap only; missing fingerprints remain unknown; no code execution, semantic/template generalization assertion, training deletion or filtering",
    }
    for kind in ("sft", "rl"):
        count, failures = connection.execute(
            "SELECT COUNT(*),COALESCE(SUM(error IS NOT NULL),0) FROM training_rows WHERE kind=?",
            (kind,),
        ).fetchone()
        item = {
            "rows": count,
            "audit_error_rows": failures,
            "duplicates": {},
            "benchmarks": {},
        }
        for column in columns:
            item["duplicates"][column] = hash_stats(connection, kind, column)
            name = f"counts_{kind}_{column}"
            connection.execute(
                f"CREATE TEMP TABLE IF NOT EXISTS {name}(h TEXT PRIMARY KEY,n INTEGER NOT NULL)"
            )
            connection.execute(
                f"INSERT OR REPLACE INTO {name} SELECT {column},COUNT(*) FROM training_rows WHERE kind=? AND {column} IS NOT NULL GROUP BY {column}",
                (kind,),
            )
        for benchmark in groups:
            matches = {}
            for column in columns:
                # Distinct hashes retain multiplicities in training and collapse aliases
                # only for benchmark row counts; pair_matches counts train x canonical IDs.
                counts = connection.execute(
                    f"""WITH bh AS (
                    SELECT DISTINCT v.{column} h,b.id FROM variants v JOIN benchmark_rows b ON b.id=v.bench_id
                    WHERE b.benchmark=? AND v.{column} IS NOT NULL),
                    bm AS (SELECT h,COUNT(*) n FROM bh GROUP BY h)
                    SELECT COUNT(*),COALESCE(SUM(th.n),0),COALESCE(SUM(th.n*bm.n),0) FROM counts_{kind}_{column} th JOIN bm USING(h)""",
                    (benchmark,),
                ).fetchone()
                bench_rows = connection.execute(
                    f"""SELECT COUNT(DISTINCT b.id) FROM benchmark_rows b JOIN variants v ON v.bench_id=b.id
                    WHERE b.benchmark=? AND v.{column} IS NOT NULL AND EXISTS
                    (SELECT 1 FROM training_rows t WHERE t.kind=? AND t.{column}=v.{column})""",
                    (benchmark, kind),
                ).fetchone()[0]
                matches[column] = {
                    "shared_hashes": counts[0],
                    "training_rows": counts[1],
                    "benchmark_rows": bench_rows,
                    "row_pairs": counts[2],
                }
            item["benchmarks"][benchmark] = matches
        report["by_training_kind"][kind] = item
    for column in columns:
        counts = connection.execute(f"""SELECT COUNT(*),COALESCE(SUM(s.n),0),COALESCE(SUM(r.n),0),COALESCE(SUM(s.n*r.n),0)
            FROM counts_sft_{column} s JOIN counts_rl_{column} r USING(h)""").fetchone()
        report["sft_rl_intersection"][column] = dict(
            zip(("shared_hashes", "sft_rows", "rl_rows", "row_pairs"), counts)
        )
    return report


def write_json(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Build heldout inventory without checking training receipts",
    )
    parser.add_argument(
        "--benchmark-db", type=Path, help="Reuse a completed benchmark SQLite inventory"
    )
    parser.add_argument(
        "--code-canonical",
        action="store_true",
        help="Also stream raw training target columns and normalize fences/line endings; separate from exact hashes",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = args.output_dir / (
        time.strftime("overlap_%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:12]
    )
    run.mkdir()
    started = time.monotonic()
    benchmark_db = args.benchmark_db or run / "benchmarks.sqlite"
    if args.benchmark_db:
        with connect(benchmark_db, readonly=True) as connection:
            inventory = json.loads(
                connection.execute(
                    "SELECT value FROM metadata WHERE key='receipt'"
                ).fetchone()[0]
            )
            current = benchmark_summary(connection)
            if not inventory.get("heldout_only") or any(
                current[key] != inventory[key] for key in current
            ):
                raise ValueError("benchmark inventory receipt differs")
            for item in inventory["source_pins"]:
                if file_sha256(Path(item["source"])) != item["sha256"]:
                    raise ValueError(
                        f"reused benchmark source pin differs: {item['source']}"
                    )
        inventory["database_sha256"] = file_sha256(benchmark_db)
    else:
        inventory = build_benchmarks(args.project_root / "datasets", benchmark_db)
    write_json(run / "benchmark_receipt.json", inventory)
    report = {
        "schema_version": 1,
        "benchmark_database": str(benchmark_db.resolve()),
        "benchmark_database_sha256": file_sha256(benchmark_db),
        "benchmark_inventory_complete": inventory["image_errors"] == 0,
        "benchmark_target_unavailable_rows": inventory["target_unavailable_rows"],
        "benchmark_canonical_rows": inventory["canonical_rows"],
        "training_revisions": {"sft": SFT_REVISION, "rl": RL_REVISION},
        "training_overlap_complete": False,
        "training_rows_modified": 0,
        "status": "benchmark_inventory_only",
        "output_dir": str(run.resolve()),
    }
    if not args.benchmark_only:
        receipts, gate = discover_training_receipts(
            args.project_root,
            args.audit_dir
            or args.project_root / "outputs/vincicoder_reproduction_20261007/audit",
        )
        report["training_receipt_gate"] = gate
        if gate["ready"]:
            connection = connect(run / "overlap.sqlite")
            # Benchmark-only attachment is read-only; all training input DBs stay read-only.
            connection.execute(
                "ATTACH DATABASE ? AS benchmark",
                (benchmark_db.resolve().as_uri() + "?mode=ro",),
            )
            connection.execute(
                "CREATE TEMP VIEW benchmark_rows AS SELECT * FROM benchmark.benchmark_rows"
            )
            connection.execute(
                "CREATE TEMP VIEW variants AS SELECT * FROM benchmark.variants"
            )
            report["training_source_pins"] = ingest_training(
                connection, receipts, args.code_canonical
            )
            report["overlap"] = overlap_report(connection, args.code_canonical)
            connection.close()
            report["overlap_database_sha256"] = file_sha256(run / "overlap.sqlite")
            report["training_overlap_complete"] = True
            report["all_training_fingerprints_complete"] = all(
                item["failures"] == 0 for item in receipts
            )
            report["status"] = (
                "overlap_counts_complete"
                if report["all_training_fingerprints_complete"]
                else "overlap_counts_complete_with_unknown_failed_rows"
            )
        else:
            report["status"] = "pending_twenty_complete_training_receipts"
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    write_json(run / "overlap_report.json", report)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in {"overlap", "training_source_pins"}
            }
        ),
        flush=True,
    )
    if not report["benchmark_inventory_complete"]:
        return 2
    return 0 if args.benchmark_only or report["training_overlap_complete"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
