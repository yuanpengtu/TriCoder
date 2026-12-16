"""Sources for the R plotting-data pilot (tricoder/data/rplot_pilot.py).

Samples 2,000 of the 10,326 chart2code rows of the mixed-SFT replay manifest
(3dcode_training_data_20261012/manifests/train.jsonl) with seed 20261014;
with --rest, takes the other 8,326 instead (the scale-up). Each image is
checked against the manifest's content hash.

Usage: python -m tricoder.data.translation.rplot_sources TRAIN_JSONL IMAGE_ROOT OUTPUT_DIR [--rest]
IMAGE_ROOT holds the manifest's image_paths (vinci2d_replay/...). Writes
OUTPUT_DIR/sources.jsonl and OUTPUT_DIR/images.tar.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import tarfile
from pathlib import Path

SEED = 20261014
ROWS = 2000
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("image_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rest", action="store_true")
    args = parser.parse_args()
    records = []
    with args.train.open() as stream:
        for line in stream:
            if "chart2code_" in line:  # a cheap skip; the group decides
                record = json.loads(line)["record"]
                if record["group_id"].startswith("chart2code_"):
                    records.append(record)
    records.sort(key=lambda record: record["sample_id"])
    chosen = random.Random(SEED).sample(records, ROWS)
    if args.rest:
        pilot = {record["sample_id"] for record in chosen}
        chosen = [record for record in records if record["sample_id"] not in pilot]
    args.output.mkdir(parents=True)
    rows = []
    with tarfile.open(args.output / "images.tar", "w") as archive:
        for record in chosen:
            (path,) = record["image_paths"]
            png = (args.image_root / path).read_bytes()
            checksum = hashlib.sha256(png).hexdigest()
            if checksum != record["content_hashes"]["image_sha256:" + path]:
                raise ValueError("image differs from the manifest: " + path)
            (code,) = FENCE.findall(record["target_code"])
            name = record["sample_id"] + ".png"
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(png), 0o644
            archive.addfile(info, io.BytesIO(png))
            rows.append(
                {
                    "id": record["sample_id"],
                    "source": record["source"],
                    "source_record_id": record["source_record_id"],
                    "group_id": record["group_id"],
                    "image_name": name,
                    "image_sha256": checksum,
                    "code": code,
                }
            )
    (args.output / "sources.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    print(json.dumps({"candidates": len(records), "rows": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
