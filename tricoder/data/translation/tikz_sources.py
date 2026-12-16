"""Sources for the LaTeX figure-data pilot (tricoder/data/tikz_pilot.py).

Samples POOLS rows (seed 20261016) from VinciCoder-1.6M-SFT rows that the
published SFT selection retains (selection.tar.gz, which drops known benchmark
test items) and the mixed-SFT replay (replay.jsonl) does not use. A pool is one
shard and one source language. --per-pool N takes the first N rows of each
pool's sample (the smoke test).

The RL candidates use the same pools: --groups GROUP=ROWS samples only those
pools, --exclude skips rows of earlier sources (the pilot's), --seed changes
the sample.

Usage: python -m tricoder.data.translation.tikz_sources SELECTION_TAR REPLAY_JSONL SHARD_DIR OUTPUT_DIR
  [--per-pool N] [--groups GROUP=ROWS ...] [--exclude SOURCES_JSONL ...]
  [--seed SEED]
SHARD_DIR holds the shards' parquet files. Writes OUTPUT_DIR/sources.jsonl and
OUTPUT_DIR/images.tar.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import random
import re
import tarfile
from pathlib import Path

from tricoder.data.schema import sample_identifier, Task

SOURCE = "hf://datasets/DocTron-Hub/VinciCoder-1.6M-SFT"
SOURCE_REVISION = "974a038fb6f695e7a935112d4df430926fc468b3"
SELECTION_SHA256 = "1d4c533b0e9c6010bea27ce89567c9b5b32c7e05c179cd128035a735913c9847"
SEED = 20261016
# (shard, fence language): (group, language named in the prompt, rows).
POOLS = {
    ("plot2code_diagram", "python"): ("diagram_graphviz", "Python (graphviz)", 400),
    ("plot2code_diagram", "mermaid"): ("diagram_mermaid", "Mermaid", 400),
    ("plot2code_diagram", "latex"): ("diagram_tikz", "LaTeX", 300),
    ("plot2code_graphic", "asymptote"): ("graphic_asymptote", "Asymptote", 300),
    ("plot2code_circuit", "latex"): ("circuit_circuitikz", "LaTeX", 100),
    ("chart2code_2", "python"): ("chart_matplotlib", "Python (matplotlib)", 500),
}
FENCE = re.compile(r"```([^\n]*)\n(.*?)```", re.S)


def used_rows(replay: Path, exclude: list[Path]) -> dict[str, set[int]]:
    """Rows not to sample, by shard: the mixed-SFT replay's and --exclude's."""
    with replay.open() as stream:
        ids = [json.loads(line)["record"]["source_record_id"] for line in stream]
    for path in exclude:
        ids += [json.loads(line)["source_record_id"] for line in path.open()]
    used = collections.defaultdict(set)
    for record_id in ids:
        shard, index = record_id.split(".parquet:")
        used[shard].add(int(index))
    return used


def main() -> int:
    import pyarrow.parquet as parquet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-pool", type=int)
    parser.add_argument("--groups", nargs="+", metavar="GROUP=ROWS")
    parser.add_argument("--exclude", type=Path, nargs="+", default=[])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if hashlib.sha256(args.selection.read_bytes()).hexdigest() != SELECTION_SHA256:
        raise ValueError(f"{args.selection} differs from its pin")
    used = used_rows(args.replay, args.exclude)
    pools = POOLS
    if args.groups:
        rows_of = {g: int(n) for g, n in (item.split("=") for item in args.groups)}
        pools = {
            k: (g, name, rows_of[g])
            for k, (g, name, _) in POOLS.items()
            if g in rows_of
        }
        if len(pools) != len(rows_of):
            raise ValueError(f"unknown group in {args.groups}")
    args.output.mkdir(parents=True)
    rows, counts = [], {}
    with (
        tarfile.open(args.selection) as selection,
        tarfile.open(args.output / "images.tar", "w") as archive,
    ):
        for shard in sorted({name for name, _ in pools}):
            retained = json.load(selection.extractfile(f"{shard}.indices.json"))
            table = parquet.read_table(
                args.shards / f"{shard}.parquet", columns=["assistant_content"]
            )
            targets = table.column(0).to_pylist()
            fences = {i: targets[i].split("\n", 1)[0][3:].strip() for i in retained}
            chosen = {}
            for (pool_shard, language), (group, _, count) in pools.items():
                if pool_shard != shard:
                    continue
                pool = sorted(
                    i
                    for i in retained
                    if fences[i] == language and i not in used[shard]
                )
                picked = random.Random(f"{args.seed}:{shard}:{language}").sample(
                    pool, count
                )
                for index in picked[: args.per_pool]:
                    chosen[index] = (group, language)
                counts[group] = [len(picked[: args.per_pool]), len(pool)]
            images = parquet.read_table(
                args.shards / f"{shard}.parquet", columns=["image"]
            ).column(0)
            for index in sorted(chosen):
                group, language = chosen[index]
                png = images[index].as_py()
                if png[:4] != b"\x89PNG":
                    raise ValueError(f"{shard}:{index} is not a PNG")
                ((fence, code),) = FENCE.findall(targets[index])
                record_id = f"{shard}.parquet:{index}"
                row_id = sample_identifier(
                    SOURCE, SOURCE_REVISION, record_id, Task.TWO_D_DIRECT
                )
                name = row_id + ".png"
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(png), 0o644
                archive.addfile(info, io.BytesIO(png))
                rows.append(
                    {
                        "id": row_id,
                        "source": SOURCE,
                        "source_record_id": record_id,
                        "group": group,
                        "language": POOLS[shard, language][1],
                        "fence": fence.strip(),
                        "image_name": name,
                        "image_sha256": hashlib.sha256(png).hexdigest(),
                        "code": code,
                    }
                )
    # Interleave the pools, so any prefix (and every batch) has all of them.
    rows.sort(key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())
    (args.output / "sources.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    print(json.dumps({"rows": len(rows), "picked_of_pool": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
