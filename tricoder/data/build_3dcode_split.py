#!/usr/bin/env python3

"""Propose the shared 3DCode train/validation/test split by template lineage.

Every row keeps its raw Parquet text; nothing is executed or rewritten.

* Lineage: families (`normalize_3dcode_family`) whose code_geo templates are
  similar are one group. A family's template is the set of normalized lines
  (comments dropped, numeric literals replaced) present in at least half of its
  rows; similarity is IDF-weighted Jaccard over those sets, so helper code
  shared by every family counts little. Families at or above MERGE_THRESHOLD
  are merged (union-find), so no cross-split pair reaches it.
* Exclusions, each keeping its group's split:
  - a record any of whose targets exactly equals an official 3DCodeBench
    script (SHA-256 of the text), with its paired variant;
  - `*Factory` generator records: their captions are the official prompts
    (instruction 212/212, description 185/212);
  - seed-0 instances (`<family>_000`) of official categories: the benchmark is
    each factory's seed 0, and `_000` equals its script for 89 categories and
    is within a median of 6 lines for the other 123.
  Placement counts ignore the seed-0 rule, so adding it moved no group.
* Assignment: groups, largest first (seeded hash breaks ties), go to the split
  with the largest remaining row deficit, so each group lands in exactly one
  split and fractions track the config over active rows.

The output is a proposal: it still needs row-level execution evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from tricoder.data.three_dcode_source import normalize_3dcode_family  # noqa: E402

MERGE_THRESHOLD = 0.1
SPLITS = ("train", "validation", "test")
NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def template_lines(code: str) -> set[str]:
    lines = set()
    for raw in code.splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.add(NUMBER.sub("<N>", line))
    return lines


def family_similarity(rows: list[dict]) -> list[tuple[float, str, str]]:
    """(similarity, family, family) for every pair sharing template lines."""
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(template_lines(row["code_geo"]))
    cores = {}
    for family, sets in by_family.items():
        counts = Counter(line for lines in sets for line in lines)
        cores[family] = {line for line, n in counts.items() if 2 * n >= len(sets)}
    document = Counter(line for core in cores.values() for line in core)
    weight = {line: math.log(len(cores) / n) for line, n in document.items()}
    families = sorted(cores)
    pairs = []
    for index, first in enumerate(families):
        for second in families[index + 1 :]:
            shared = sum(weight[line] for line in cores[first] & cores[second])
            if shared:
                union = sum(weight[line] for line in cores[first] | cores[second])
                pairs.append((shared / union, first, second))
    return sorted(pairs, reverse=True)


def lineage_groups(families, pairs, threshold=MERGE_THRESHOLD) -> dict[str, str]:
    """family -> group id (the group's alphabetically first family)."""
    parent = {family: family for family in families}

    def root(family):
        while parent[family] != family:
            parent[family] = parent[parent[family]]
            family = parent[family]
        return family

    for similarity, first, second in pairs:
        if similarity >= threshold:
            parent[root(first)] = root(second)
    members = defaultdict(list)
    for family in families:
        members[root(family)].append(family)
    return {family: min(group) for group in members.values() for family in group}


def exclusions(row: dict, official: dict[str, str]) -> list[str]:
    reasons = [
        f"official_target_exact_match:{variant}:{official[row[variant + '_sha256']]}"
        for variant in ("code", "code_geo")
        if row[variant + "_sha256"] in official
    ]
    if row["factory"].endswith("Factory"):
        reasons.append("factory_record_carries_official_prompts")
    return reasons


def seed0_exclusion(row: dict, official: dict[str, str]) -> list[str]:
    case = f"{row['family']}_seed0"
    official_cases = set(official.values())
    return (
        [f"official_seed0_instance:{case}"]
        if (row["factory"].endswith("_000") and case in official_cases)
        else []
    )


def assign(group_rows: dict[str, int], fractions: dict, seed: int) -> dict[str, str]:
    """group -> split; largest first into the largest remaining deficit."""
    total = sum(group_rows.values())
    target = {split: fractions[split] * total for split in SPLITS}
    filled = dict.fromkeys(SPLITS, 0)

    def order(group):
        tie = hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()
        return (-group_rows[group], tie)

    placement = {}
    for group in sorted(group_rows, key=order):
        split = max(SPLITS, key=lambda name: (target[name] - filled[name], name))
        placement[group] = split
        filled[split] += group_rows[group]
    return placement


def build(rows: list[dict], official: dict[str, str], fractions: dict, seed: int):
    for row in rows:
        row["family"] = normalize_3dcode_family(row["factory"])
        row["code_sha256"] = sha256_text(row["code"])
        row["code_geo_sha256"] = sha256_text(row["code_geo"])
        row["exclusions"] = exclusions(row, official)
    pairs = family_similarity(rows)
    group_of = lineage_groups({row["family"] for row in rows}, pairs)
    active = Counter(group_of[row["family"]] for row in rows if not row["exclusions"])
    placement = assign(
        {group: active.get(group, 0) for group in set(group_of.values())},
        fractions,
        seed,
    )
    for row in rows:
        row["exclusions"] += seed0_exclusion(row, official)
    assignments = [
        {
            "source_record_id": row["factory"],
            "family_id": row["family"],
            "lineage_group": group_of[row["family"]],
            "split": placement[group_of[row["family"]]],
            "status": "excluded" if row["exclusions"] else "active",
            "exclusions": row["exclusions"],
            "code_sha256": row["code_sha256"],
            "code_geo_sha256": row["code_geo_sha256"],
        }
        for row in sorted(rows, key=lambda row: row["factory"])
    ]
    return assignments, pairs, group_of, placement


def report(assignments, pairs, group_of, placement, official_cases) -> dict:
    split_of_family = {family: placement[group] for family, group in group_of.items()}
    cross = [
        (round(similarity, 4), first, second)
        for similarity, first, second in pairs
        if split_of_family[first] != split_of_family[second]
    ]
    active = [row for row in assignments if row["status"] == "active"]
    per_split = {
        split: {
            "active_rows": sum(row["split"] == split for row in active),
            "families": len({r["family_id"] for r in active if r["split"] == split}),
            "groups": sum(value == split for value in placement.values()),
        }
        for split in SPLITS
    }
    merged = defaultdict(list)
    for family, group in group_of.items():
        merged[group].append(family)
    official_families = {case.rsplit("_seed", 1)[0] for case in official_cases}
    return {
        "rows": len(assignments),
        "families": len(group_of),
        "lineage_groups": len(placement),
        "merge_threshold": MERGE_THRESHOLD,
        "per_split": per_split,
        "active_fractions": {
            split: round(per_split[split]["active_rows"] / len(active), 4)
            for split in SPLITS
        },
        "excluded_by_reason": dict(
            Counter(
                reason.split(":")[0]
                for row in assignments
                for reason in row["exclusions"]
            )
        ),
        "official_target_exclusions": sorted(
            (row["source_record_id"], reason)
            for row in assignments
            for reason in row["exclusions"]
            if reason.startswith("official_target_exact_match")
        ),
        "official_case_family_split": dict(
            Counter(
                split_of_family.get(family, "absent") for family in official_families
            )
        ),
        "max_cross_split_similarity": cross[0][0] if cross else 0.0,
        "top_cross_split_pairs": cross[:20],
        "multi_family_groups": {
            group: sorted(families)
            for group, families in sorted(merged.items())
            if len(families) > 1
        },
    }


def canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n").encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument(
        "--parquet-sha256",
        default="f5655cebf10ca5646dd2a24ef12fb9200eaa64ccdd88d6ce9626d3c773a3df28",
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs/experiments.json"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    import pyarrow.parquet as parquet

    if hashlib.sha256(args.parquet.read_bytes()).hexdigest() != args.parquet_sha256:
        raise ValueError("3DCode Parquet differs from its pin")
    config = json.loads(args.config.read_text())
    pin = config["evaluation"]["official_inventories"]["3dcodebench"]
    inventory_path = PROJECT_ROOT / pin["artifact"]
    inventory = json.loads(inventory_path.read_text())
    if inventory["inventory_sha256"] != pin["expected_inventory_sha256"]:
        raise ValueError("official target inventory differs from its config pin")
    official = {target["sha256"]: target["case_id"] for target in inventory["targets"]}
    split = config["data_split"]
    table = parquet.read_table(args.parquet, columns=["factory", "code", "code_geo"])
    assignments, pairs, group_of, placement = build(
        table.to_pylist(), official, split["fractions"], split["seed"]
    )
    summary = report(assignments, pairs, group_of, placement, official.values())
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "assignments.jsonl").write_bytes(
        b"".join(canonical(row) for row in assignments)
    )
    summary["inputs"] = {
        "parquet_sha256": args.parquet_sha256,
        "official_inventory_sha256": inventory["inventory_sha256"],
        "fractions": split["fractions"],
        "seed": split["seed"],
    }
    summary["assignments_sha256"] = hashlib.sha256(
        (args.output_dir / "assignments.jsonl").read_bytes()
    ).hexdigest()
    (args.output_dir / "report.json").write_bytes(canonical(summary))
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "per_split",
                    "active_fractions",
                    "excluded_by_reason",
                    "max_cross_split_similarity",
                )
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
