"""Stage-2 RL data of the main run: SFT-orig's run length, 237 steps x 256 =
60,672 prompts, as 2D 50% / 3D 30% / FCB 20%, without the pass@8 filter and
with the decontamination drop list applied.

- FCB, 12,134 rows: the R/TikZ/Python pools without the data pipeline's dev
  problems (stage2_supplement_20261021nf's keep lists), every problem once and
  a seeded draw twice, split in pool ratio.
- 3D, 18,202 rows: both tasks of every short-target train instance of the decontaminated
  SFT manifests (so without the drop list's 51 supplement instances), every
  instance once and a seeded draw twice, text and image together.
- 2D, 30,336 rows: a ViRL keep-list, stage2/virl_keep.json in the archive,
  drawn per shard in proportion (largest remainder), seeded, without the drop
  list's ViRL row. The runner trains on the base rows it lists.

Rows, archive and receipt come from tricoder.data.stage2_supplement.build().
This script writes the repeated keep lists, wraps three_d_rows() to repeat the
3D instances and add virl_keep.json to the archive, then adds the receipt's
"virl_keep" and "mix" sections and states the pools' real filter.
Usage (from the repository root): python -m tricoder.data.rl_mix --pools DIR
--dev-ids F --manifest F --renders DIR --tokenizer DIR --threedcb-root DIR
--virl-dir DIR --virl-receipt F --drop-dir DIR --output DIR"""

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import tricoder.data.stage2_supplement as builder
import pyarrow.parquet as pq

STEPS, PER_STEP = 237, 256
SHARE = {"2d": 0.5, "3d": 0.3, "fcb": 0.2}
SEED = "tricoder_rl_mix:{}"
# stage2_supplement_20261021nf's keep lists: every pool problem but the dev ones.
NF_KEEP_SHA256 = {
    "r": "837ee645ff2ba411a8109f0244557bbbb02f72ca4919fe397923c9ed1e0fbccf",
    "tikz": "626395579fb92d7949926a3c43cd19940af3450fc6b6e13af99a19e872dc79ad",
    "python": "e2cc33c68f18ebf538c4bc974cd8eff9bcdfa0d5f191e42e1760687fa720f465",
}
# The ViRL corpus receipt the RL launch pins (SHA-256 of its conversion receipt).
CORPUS_RECEIPT_SHA256 = (
    "850488e5cfd66c9b8618aee0a1ab42239cd9cd9e46a5bb5639a573cf8b6fce2a"
)
POOL_FILTER = (
    "no pass@8 filter: every pool problem except the data pipeline's dev "
    "problems, repeated to the RL mix (receipt mix.fcb)"
)
B = "store://tricoder/"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def quotas(sizes: dict, total: int) -> dict:
    """Largest-remainder split of `total` in proportion to `sizes`."""
    whole = sum(sizes.values())
    exact = {k: total * n / whole for k, n in sizes.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: out[k] - exact[k])[
        : total - sum(out.values())
    ]:
        out[k] += 1
    return out


def repeated(items: list, total: int, seed: str) -> list:
    """Every item once and a seeded draw of them a second time, in item order."""
    assert len(items) <= total <= 2 * len(items)
    return sorted(items + random.Random(seed).sample(items, total - len(items)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "pools",
        "dev-ids",
        "manifest",
        "renders",
        "tokenizer",
        "threedcb-root",
        "virl-dir",
        "virl-receipt",
        "drop-dir",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    total = STEPS * PER_STEP
    rows = {k: round(total * v) for k, v in SHARE.items()}
    assert sum(rows.values()) == total and rows["3d"] % 2 == 0

    # FCB: the nf keep lists, repeated in pool ratio.
    dev = json.loads(a.dev_ids.read_text())["pools"]
    base_keep = {}
    for pool in builder.POOLS:
        path = a.pools / pool / "problems.jsonl"
        problems = [json.loads(line) for line in path.open()]
        if dev[pool]["sha256"] == sha(path.read_bytes()):
            assert [problems[i]["id"] for i in dev[pool]["indices"]] == dev[pool]["ids"]
            skip = set(dev[pool]["indices"])
        else:  # Python's dev problems are a separate bundle, none in the pool.
            assert not {p["id"] for p in problems} & set(dev[pool]["ids"])
            skip = set()
        base_keep[pool] = [i for i in range(len(problems)) if i not in skip]
        assert sha(json.dumps(base_keep[pool]).encode()) == NF_KEEP_SHA256[pool]
    fcb = quotas({p: len(k) for p, k in base_keep.items()}, rows["fcb"])
    keep_dir = a.output / "keep"
    keep_dir.mkdir(parents=True)
    for pool, keep in base_keep.items():
        (keep_dir / f"keep_{pool}.json").write_text(
            json.dumps(repeated(keep, fcb[pool], SEED.format(pool)))
        )

    # 2D: the ViRL keep-list, per shard in proportion.
    corpus = json.loads(a.virl_receipt.read_text())
    assert sha(a.virl_receipt.read_bytes()) == CORPUS_RECEIPT_SHA256
    pins = {f["path"]: f["sha256"] for f in corpus["files"]}
    drop_2d = (a.drop_dir / "drop_2d_keys.txt").read_text().split()
    virl_drop = {k.split(":", 2)[2] for k in drop_2d if k.startswith("virl:")}
    shards = {}
    for path in sorted(a.virl_dir.glob("*.parquet")):
        assert pins["train/" + path.name] == sha(path.read_bytes())
        ids = pq.read_table(path, columns=["source_row_id"]).column(0).to_pylist()
        shards[path.name] = [i for i in ids if i not in virl_drop]
    assert len(virl_drop) == 1 and sum(map(len, shards.values())) == 42835 - 1
    virl = quotas({k: len(v) for k, v in shards.items()}, rows["2d"])
    keep_ids = []
    for name, ids in shards.items():
        keep_ids += random.Random(SEED.format("virl:" + name)).sample(ids, virl[name])
    keep_ids.sort(key=lambda s: (s.rsplit(":", 2)[1], int(s.rsplit(":", 1)[1])))
    assert len(set(keep_ids)) == len(keep_ids) == rows["2d"]
    virl_keep = json.dumps(keep_ids).encode()
    (keep_dir / "virl_keep.json").write_bytes(virl_keep)

    # 3D: the builder's rows of every short instance, repeated per instance.
    plan = {}
    original = builder.three_d_rows

    def three_d_rows(manifest, renders, tokenizer, members):
        built, lengths = original(manifest, renders, tokenizer, members)
        names = {
            task: [json.loads(r["answer"])["references"].rsplit("/", 1)[1] for r in rs]
            for task, rs in built.items()
        }
        instances = names["3d_text"]
        assert instances == names["3d_image"] == sorted(instances)
        plan["instances"] = instances
        plan["copies"] = repeated(instances, rows["3d"] // 2, SEED.format("3d"))
        out = {}
        for task, rs in built.items():
            by = dict(zip(instances, rs))
            out[task] = [
                builder.row(
                    task,
                    index,
                    r["problem"],
                    r["answer"],
                    (
                        dict(zip(r["images"], r["image_sha256"].split(",")))
                        if r["images"]
                        else {}
                    ),
                    r["source_parquet_sha256"],
                )
                for index, r in enumerate(by[name] for name in plan["copies"])
            ]
        # The runner reads the keep-list from the extracted archive.
        members["stage2/virl_keep.json"] = virl_keep
        return out, lengths

    builder.three_d_rows = three_d_rows
    build = a.output / "build"
    receipt = builder.build(
        argparse.Namespace(
            **{f"{pool}_pool": a.pools / pool for pool in builder.POOLS},
            **{
                f"{pool}_keep": keep_dir / f"keep_{pool}.json" for pool in builder.POOLS
            },
            manifest=a.manifest,
            renders=a.renders,
            tokenizer=a.tokenizer,
            threedcb_root=a.threedcb_root,
            output=build,
        )
    )
    for name in ("supplement.tar", "receipt.json"):
        shutil.move(build / name, a.output / name)
    build.rmdir()
    (keep_dir / "three_d_copies.json").write_text(json.dumps(plan["copies"]))

    assert receipt["rows"] == rows["3d"] + rows["fcb"]
    for pool in builder.POOLS:
        receipt["sources"][pool]["filter"] = POOL_FILTER
        receipt["sources"][pool]["problems"] = len(base_keep[pool])
    receipt["sources"]["3d"]["kept_instances"] = len(plan["instances"])
    receipt["sources"]["3d"]["rows_per_task"] = len(plan["copies"])
    receipt["virl_keep"] = {
        "path": "stage2/virl_keep.json",
        "sha256": sha(virl_keep),
        "rows": len(keep_ids),
    }
    receipt["mix"] = {
        "recipe": "2D 50% / 3D 30% / FCB 20% of SFT-orig's "
        "237 steps x 256 prompts; no pass@8 filter; the drop list applied",
        "prompts": total,
        "steps": STEPS,
        "prompts_per_step": PER_STEP,
        "rows": rows,
        "virl": {
            "corpus_receipt_sha256": CORPUS_RECEIPT_SHA256,
            "shards": {k: {"rows": len(v), "kept": virl[k]} for k, v in shards.items()},
            "dropped": sorted(virl_drop),
            "seed": SEED.format("virl:<shard>"),
        },
        "3d": {
            "manifest_sha256": receipt["sources"]["3d"]["manifest_sha256"],
            "instances": len(plan["instances"]),
            "twice": len(plan["copies"]) - len(plan["instances"]),
            "rows_per_task": len(plan["copies"]),
            "copies_sha256": sha((keep_dir / "three_d_copies.json").read_bytes()),
            "seed": SEED.format("3d"),
        },
        "fcb": {
            "pools": {
                p: {"problems": len(base_keep[p]), "rows": fcb[p]}
                for p in builder.POOLS
            },
            "seed": SEED.format("<pool>"),
        },
        "drop_list": {
            "source": B + "data/drop_list/",
            "drop_2d_keys_sha256": sha((a.drop_dir / "drop_2d_keys.txt").read_bytes()),
            "drop_3d_instances_sha256": sha(
                (a.drop_dir / "drop_3d_instances.txt").read_bytes()
            ),
        },
        "sft_manifests": B + "data/sft_manifests/",
    }
    (a.output / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(
        json.dumps(
            {k: receipt[k] for k in ("archive", "shards", "rows", "virl_keep")},
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
