"""Stage-2 RL supplement: R, TikZ, Python and 3D rows beside the ViRL corpus.

Contents:
- R, TikZ and Python (FigCodeBench's prompt format, because ViRL's inch
  figsize hints taught copying FigCodeBench's pixel sizes):
  the data pipeline's RL problem sets without their dev-set problems, kept by SFT-orig's
  pass@8 at SFT-orig's own sampling (T 0.7, top-p 0.8, top-k 20): at least one of
  eight samples renders, and not all eight render at visual >= 0.95.
- 3D: every 3DCode train instance whose target program has at most 6,000 tokens
  (rollouts stop at 10,240), once as text-to-3D and once as image-to-3D (the
  four views), each under its SFT system prompt. There is no pass@8 filter.

Rows take the converted corpus schema (tricoder.data.prepare_rl_corpus.OUTPUT_SCHEMA),
so EasyR1 loads them with that corpus. A 3D row's `answer` names its reward
route, its four reference views (a directory relative to the RL image
directory) and its system prompt: {"reward": "3d", "references": ..., "system": ...}.
supplement.tar holds stage2/ (shards, and the official 3DCodeBench files the 3D
reward reads) and images/stage2/; receipt.json pins every member and source.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tricoder.data.prepare_rl_corpus import OUTPUT_SCHEMA
from tricoder.sandbox.blender import TOOLS, VIEWS

KIND = "vincicoder_stage2_supplement"
POOLS = ("r", "tikz", "python")
TASKS = {"3d_text": "text_to_3d", "3d_image": "image_to_3d"}
MAX_TARGET_TOKENS = 6000
THREEDCB_FILES = ("inputs.py", *sorted(TOOLS))
POOL_FILTER = (
    "SFT-orig pass@8 at T 0.7, top-p 0.8, top-k 20: >= 1 of 8 samples renders and "
    "not all 8 render at visual >= 0.95; the data pipeline's dev problems removed"
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def row(task: str, index: int, problem: str, answer: str, images: dict, source: str):
    """`images`: {path relative to the RL image directory: SHA-256}, in order."""
    return {
        "problem": problem,
        "answer": answer,
        "images": list(images),
        "source_row_id": f"stage2:stage2_{task}.parquet:{index}",
        "source_shard": f"stage2_{task}.parquet",
        "source_row_index": index,
        "source_parquet_sha256": source,
        "image_sha256": ",".join(images.values()),
        "image_status": "readable" if images else "no_image",
        "conversion_error": None,
        "source_image_was_null": False,
        "original_image_recovered": False,
        "repaired_research_variant": False,
    }


def pool_rows(pool: str, directory: Path, keep: list[int], members: dict):
    """The kept problems in pool order; their PNGs unchanged under stage2/<pool>/."""
    source = sha((directory / "problems.jsonl").read_bytes())
    problems = (directory / "problems.jsonl").read_text().splitlines()
    rows = []
    with tarfile.open(directory / "images.tar") as archive:
        for index in keep:
            problem = json.loads(problems[index])
            (name,) = problem["images"]
            data = archive.extractfile(name).read()
            if (
                sha(data) != problem["image_sha256"]
                or problem["problem"].count("<image>") != 1
            ):
                raise ValueError(f"{pool} problem {index} differs from its record")
            relative = f"stage2/{pool}/{Path(name).name}"
            members["images/" + relative] = data
            rows.append(
                row(
                    pool,
                    len(rows),
                    problem["problem"],
                    problem["answer"],
                    {relative: sha(data)},
                    source,
                )
            )
    return rows


def three_d_rows(manifest: Path, renders: Path, tokenizer, members: dict):
    """Both tasks of every short-target train instance; the views are copied once."""
    source = sha(manifest.read_bytes())
    pairs: dict[str, dict] = {}
    with manifest.open() as stream:
        for line in stream:
            entry = json.loads(line)
            record = entry["record"]
            if record["task"] in TASKS.values():
                if record["split"] != "train" or record["official_test"]:
                    raise ValueError("3D supplement rows come from the train split")
                pairs.setdefault(record["source_record_id"], {})[record["task"]] = (
                    record,
                    entry.get("reference_render_sha256s"),
                )
    rows = {task: [] for task in TASKS}
    lengths = {}
    for instance in sorted(pairs):
        pair = pairs[instance]
        text, image = pair["text_to_3d"][0], pair["image_to_3d"][0]
        if text["target_code"] != image["target_code"]:
            raise ValueError(f"{instance}: text and image targets differ")
        lengths[instance] = len(
            tokenizer.encode(text["target_code"], add_special_tokens=False)
        )
        if lengths[instance] > MAX_TARGET_TOKENS:
            continue
        references = f"stage2/3d/{instance}"
        views = {}
        for view, path in zip(VIEWS, image["image_paths"], strict=True):
            data = (renders / path).read_bytes()
            if (
                Path(path).name != view
                or sha(data) != image["content_hashes"]["image_sha256:" + path]
            ):
                raise ValueError(f"{instance}: view {view} differs from its record")
            views[f"{references}/{view}"] = sha(data)
            members[f"images/{references}/{view}"] = data
        if list(views.values()) != pair["text_to_3d"][1]:
            raise ValueError(f"{instance}: views differ from the target's renders")
        for task, (record, _) in (
            ("3d_text", pair["text_to_3d"]),
            ("3d_image", pair["image_to_3d"]),
        ):
            system, user, _ = record["messages"]
            if (system["role"], user["role"]) != ("system", "user") or "<image>" in (
                user["text"]
            ):
                raise ValueError(f"{instance}: unexpected {task} messages")
            answer = {
                "reward": "3d",
                "references": references,
                "system": system["text"],
            }
            rows[task].append(
                row(
                    task,
                    len(rows[task]),
                    # Text before the images, as SFT placed them.
                    user["text"] + "<image>" * len(user["image_paths"]),
                    json.dumps(answer),
                    views if user["image_paths"] else {},
                    source,
                )
            )
    return rows, lengths


def build(args) -> dict:
    from transformers import AutoTokenizer

    members: dict[str, bytes] = {}
    shards = {
        pool: pool_rows(
            pool,
            getattr(args, pool + "_pool"),
            json.loads(getattr(args, pool + "_keep").read_text()),
            members,
        )
        for pool in POOLS
    }
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer), local_files_only=True
    )
    three_d, lengths = three_d_rows(args.manifest, args.renders, tokenizer, members)
    shards.update(three_d)
    for name in THREEDCB_FILES:
        data = (args.threedcb_root / "core" / name).read_bytes()
        if name in TOOLS and sha(data) != TOOLS[name]:
            raise ValueError(f"3DCodeBench {name} differs from its pin")
        members[f"stage2/threedcb/core/{name}"] = data
    receipt_shards = []
    for task, rows in shards.items():
        buffer = io.BytesIO()
        pq.write_table(
            pa.Table.from_pylist(rows, schema=OUTPUT_SCHEMA), buffer, compression="zstd"
        )
        path = f"stage2/stage2_{task}.parquet"
        members[path] = buffer.getvalue()
        receipt_shards.append(
            {
                "output": path,
                "task": task,
                "output_rows": len(rows),
                "output_sha256": sha(members[path]),
            }
        )
    args.output.mkdir(parents=True)
    with tarfile.open(
        args.output / "supplement.tar", "w", format=tarfile.PAX_FORMAT
    ) as archive:
        for name in sorted(members):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(members[name]), 0o644
            archive.addfile(info, io.BytesIO(members[name]))
    archive_bytes = (args.output / "supplement.tar").read_bytes()
    receipt = {
        "schema_version": 1,
        "kind": KIND,
        "archive": {
            "path": "supplement.tar",
            "bytes": len(archive_bytes),
            "sha256": sha(archive_bytes),
        },
        "shards": receipt_shards,
        "rows": sum(len(rows) for rows in shards.values()),
        "max_images_per_row": max(
            len(item["images"]) for rows in shards.values() for item in rows
        ),
        "threedcb_root": "stage2/threedcb",
        "files": [
            {"path": name, "bytes": len(data), "sha256": sha(data)}
            for name, data in sorted(members.items())
        ],
        "sources": {
            **{
                pool: {
                    "problems_sha256": sha(
                        (getattr(args, pool + "_pool") / "problems.jsonl").read_bytes()
                    ),
                    "images_tar_sha256": sha(
                        (getattr(args, pool + "_pool") / "images.tar").read_bytes()
                    ),
                    "keep_sha256": sha(getattr(args, pool + "_keep").read_bytes()),
                    "kept": len(shards[pool]),
                    "filter": POOL_FILTER,
                }
                for pool in POOLS
            },
            "3d": {
                "manifest_sha256": sha(args.manifest.read_bytes()),
                "tokenizer_sha256": sha(
                    (args.tokenizer / "tokenizer.json").read_bytes()
                ),
                "instances": len(lengths),
                "kept_instances": len(shards["3d_text"]),
                "max_target_tokens": MAX_TARGET_TOKENS,
                "pass8_filtered": False,
            },
        },
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for pool in POOLS:
        parser.add_argument(f"--{pool}-pool", type=Path, required=True)
        parser.add_argument(f"--{pool}-keep", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--threedcb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    receipt = build(parser.parse_args(argv))
    print(json.dumps({k: receipt[k] for k in ("archive", "shards", "rows")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
