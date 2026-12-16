"""Decontaminated SFT manifests (SFT-clean): SFT-orig's
manifests without the rows of the frozen drop list, with
the close/clf replay fix applied. Validation is copied unchanged.
Untouched lines are copied byte for byte; a rewritten line is re-serialized the
way the builders wrote it (json.dumps(..., sort_keys=True)), checked by a
round trip of the original line first.
Usage: python -m tricoder.data.sft_decontam_manifest BASE_DIR DROP_DIR FIX_DIR OUT_DIR"""

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

if len(sys.argv) != 5:
    sys.exit(__doc__)
base, drop, fix, out = map(Path, sys.argv[1:5])
THREE_D = ("text_to_3d", "image_to_3d")
VINCI = "hf://datasets/DocTron-Hub/VinciCoder-1.6M-SFT"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


instances = set((drop / "drop_3d_instances.txt").read_text().split())
drop_3d_ids = {
    sample_id
    for line in (drop / "drop_3d.jsonl").open()
    for _, sample_id in json.loads(line)["sft_sample_ids"]["20261016rt"]
}
replay = {}
for line in (drop / "drop_2d.jsonl").open():
    row = json.loads(line)
    if row["source"] == "replay":
        replay[row["source_record_id"]] = (row["image_path"], row["target_sha256"])
fixed = {r["sample_id"]: r for r in map(json.loads, (fix / "fixed_rows.jsonl").open())}
assert (len(instances), len(drop_3d_ids), len(replay), len(fixed)) == (
    110,
    220,
    15,
    2195,
)

summary = json.loads((base / "summary.json").read_text())
assert summary["manifest_sha256"]["train"] == sha(base / "train.jsonl")
assert summary["manifest_sha256"]["validation"] == sha(base / "validation.jsonl")
out.mkdir(parents=True)
counts, dropped, rewritten = Counter(), [], []
with (base / "train.jsonl").open() as source, (out / "train.jsonl").open("w") as sink:
    for line in source:
        row = json.loads(line)
        record = row["record"]
        task, key = record["task"], record["source_record_id"]
        if task in THREE_D and key in instances:
            assert record["sample_id"] in drop_3d_ids
            dropped.append(record["sample_id"])
            counts[f"dropped/{task}"] += 1
            continue
        if task == "two_d_direct" and record["source"] == VINCI and key in replay:
            assert (
                record["image_paths"][0],
                record["content_hashes"]["target_sha256"],
            ) == replay[key]
            dropped.append(record["sample_id"])
            counts["dropped/replay"] += 1
            continue
        if record["sample_id"] in fixed:
            new = fixed[record["sample_id"]]
            assert json.dumps(row, sort_keys=True) + "\n" == line, (
                "serialization differs"
            )
            assert task == "two_d_direct" and record["source"] == VINCI
            assert new["source_record_id"] == key
            assert record["content_hashes"]["target_sha256"] == new["old_target_sha256"]
            assert record["messages"][1]["role"] == "assistant"
            assert record["messages"][1]["text"] == record["target_code"]
            target = new["target_code"]
            assert hashlib.sha256(target.encode()).hexdigest() == new["target_sha256"]
            record["target_code"] = record["messages"][1]["text"] = target
            record["content_hashes"]["target_sha256"] = new["target_sha256"]
            line = json.dumps(row, sort_keys=True) + "\n"
            rewritten.append(record["sample_id"])
            counts["rewritten/replay"] += 1
        counts[f"train/{task}"] += 1
        sink.write(line)
shutil.copyfile(base / "validation.jsonl", out / "validation.jsonl")
for line in (out / "validation.jsonl").open():
    record = json.loads(line)["record"]
    assert record["source_record_id"] not in instances, record["source_record_id"]

assert counts["dropped/text_to_3d"] == counts["dropped/image_to_3d"] == 110
assert counts["dropped/replay"] == 15 and counts["rewritten/replay"] == 2195
for task in (*THREE_D, "two_d_direct"):
    assert (
        counts[f"train/{task}"]
        == summary["rows"][f"train/{task}"]
        - counts[f"dropped/{task}" if task in THREE_D else "dropped/replay"]
    )
    summary["rows"][f"train/{task}"] = counts[f"train/{task}"]
summary["manifest_sha256"] = {
    split: sha(out / f"{split}.jsonl") for split in ("train", "validation")
}
pins = {
    "drop_3d_instances.txt": sha(drop / "drop_3d_instances.txt"),
    "drop_3d.jsonl": sha(drop / "drop_3d.jsonl"),
    "drop_2d.jsonl": sha(drop / "drop_2d.jsonl"),
    "fixed_rows.jsonl": sha(fix / "fixed_rows.jsonl"),
}
B = "store://tricoder/"
summary["decontam"] = {
    "recipe": "SFT-orig's SFT data without the frozen "
    "drop list (110 3D instances, both tasks; 15 replay rows), with the "
    "close/clf replay fix (2,195 rows; the 102 not-fixed rows unchanged)",
    "base_train_manifest_sha256": "7c03b400090afa8e3cd3f372a80afd7180894c6e33f94827f4deb936195d0580",
    "drop_list": {
        "source": B + "data/drop_list/",
        "dropped_3d_instances": len(instances),
        "dropped_3d_rows": counts["dropped/text_to_3d"] + counts["dropped/image_to_3d"],
        "dropped_replay_rows": counts["dropped/replay"],
        **{k + "_sha256": v for k, v in pins.items() if k.startswith("drop")},
    },
    "replay_fix": {
        "source": B
        + "failure_checks_20261016/py_close_after_save_20261017/replay_fix_20261018/",
        "fixed_rows_sha256": pins["fixed_rows.jsonl"],
        "rewritten_rows": counts["rewritten/replay"],
        "replay_manifest_sha256": summary["replay"]["manifest_sha256"],
    },
    "validation_rows_changed": 0,
}
(out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
receipt = {
    "inputs": {
        "base_train_sha256": "7c03b400090afa8e3cd3f372a80afd7180894c6e33f94827f4deb936195d0580",
        "base_validation_sha256": summary["manifest_sha256"]["validation"],
        **pins,
    },
    "counts": dict(sorted(counts.items())),
    "manifest_sha256": summary["manifest_sha256"],
    "summary_sha256": sha(out / "summary.json"),
    "dropped_sample_ids": sorted(dropped),
    "rewritten_sample_ids": sorted(rewritten),
}
(out / "decontam_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print(json.dumps({k: receipt[k] for k in ("counts", "manifest_sha256")}, indent=1))
