"""2D-suite and FigCodeBench tables for the paper (evaluation harness, 2026-10-21).

Per benchmark and run: the headline metrics recomputed from the per-item
scores (checked against the eval's metrics.json or judge_metrics.json), on all
items and on each --subset list; per --pair A B: B - A with a paired bootstrap
95% interval over items. The 2D suite and FigCodeBench decode greedily, so one
eval per checkpoint is the whole sample; the interval is case variation.

CONFIG (JSON): {benchmark: {"runs": {run: eval_dir}, "judges": {run: judge_scores.jsonl}}}
with benchmark one of chartmimic, design2code, image2struct, chemdraw, unisvg,
figcodebench, figcodebenchr, figcodebenchlatex ("judges" only for FigCodeBench).

--mean NAME=A,B,... adds a run whose per-item value is the mean of those runs'
values (None, an unrendered UniSVG item, is skipped): rule 3's comparator, the
per-item mean of the two RL seeds (2026-10-31).

Usage: python -m tricoder.eval.tables_2d_fcb CONFIG.json [--subset BENCH:NAME=FILE ...]
    [--mean NAME=A,B ...] [--pair A B ...] --out OUT.json"""

import argparse
import json
import random
from pathlib import Path


def d2c_low(row, judged):
    parts = ("block", "text", "position", "color")
    return sum(row[k] for k in parts) / 4 if row.get("rendered") else 0.0


def unisvg_score(row, judged):
    """Per rendered SVG: 0.6 high level (CLIP) + 0.4 low level (SSIM, 1 - LPIPS)."""
    if not row.get("rendered"):
        return None  # the headline score averages rendered items only
    return 0.6 * row["clip"] + 0.4 * (row["ssim"] + 1 - row["lpips"]) / 2


FCB = {
    "exec": (lambda row, judged: float(row["executed"]), None),
    "mmos": (lambda row, judged: judged.get(row["id"], 0.0) / 100, "judge"),
}
# benchmark: {metric: (per-item value in [0, 1] or None, metrics.json key)}
METRICS = {
    "chartmimic": {
        "low_level": (
            lambda row, judged: (
                (row.get("low_level") or 0.0) if row.get("executed") else 0.0
            ),
            "low_level",
        ),
        # High-L with our self-hosted judge (unjudged rows score 0, as in the paper)
        "high_level": (lambda row, judged: judged.get(row["id"], 0.0) / 100, "judge"),
    },
    "design2code": {"low_level": (d2c_low, "low_level")},
    "image2struct": {  # checked against ems_clamped: "ems" keeps negative EMS
        "ems": (
            lambda row, judged: (
                (row.get("ems_clamped") or 0.0) if row.get("compiled") else 0.0
            ),
            "ems_clamped",
        )
    },
    "chemdraw": {
        "tanimoto": (lambda row, judged: row.get("tanimoto") or 0.0, "tanimoto"),
        "exec": (lambda row, judged: float(bool(row.get("executed"))), "exec_rate"),
    },
    "unisvg": {  # strict: over all items, an SVG that fails to render scores 0
        "score": (unisvg_score, "score"),
        "strict": (
            lambda row, judged: unisvg_score(row, judged) or 0.0,
            "strict_score",
        ),
    },
    "figcodebench": FCB,
    "figcodebenchr": FCB,
    "figcodebenchlatex": FCB,
}


def mean(values):
    values = [v for v in values if v is not None]
    return 100 * sum(values) / len(values) if values else None


def load(bench, eval_dir, judge_path):
    rows = [json.loads(line) for line in (Path(eval_dir) / "scores.jsonl").open()]
    judged = {}
    if judge_path:
        judged = {r["id"]: r["score"] for r in map(json.loads, Path(judge_path).open())}
    values = {  # MMOS only for runs with a judge file
        metric: {row["id"]: fn(row, judged) for row in rows}
        for metric, (fn, key) in METRICS[bench].items()
        if key != "judge" or judge_path
    }
    official = json.loads((Path(eval_dir) / "metrics.json").read_text())
    if judge_path:
        judge_metrics = json.loads(
            (Path(judge_path).parent.parent / "judge_metrics.json").read_text()
        )
        official["judge"] = judge_metrics[Path(eval_dir).name]["high_level"]
    for metric, (_, key) in METRICS[bench].items():
        if key is None or metric not in values:  # FCB execution: no summary field
            continue
        got = mean(values[metric].values())
        assert abs(got - official[key]) < 0.05, (
            bench,
            eval_dir,
            metric,
            got,
            official[key],
        )
    return values


def paired(a: dict, b: dict, items: list, draws: int = 10000, seed: int = 0) -> dict:
    """B - A on common items, with a paired bootstrap 95% interval."""
    rng = random.Random(seed)
    point = mean(b[i] for i in items) - mean(a[i] for i in items)
    stats = []
    for _ in range(draws):
        sample = rng.choices(items, k=len(items))
        stats.append(mean(b[i] for i in sample) - mean(a[i] for i in sample))
    stats.sort()
    low, high = stats[int(0.025 * draws)], stats[int(0.975 * draws) - 1]
    return {
        "items": len(items),
        "diff": round(point, 2),
        "ci": [round(low, 2), round(high, 2)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--subset", action="append", default=[])
    parser.add_argument("--mean", action="append", default=[])
    parser.add_argument("--pair", nargs=2, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    subsets = {}
    for spec in args.subset:
        bench, rest = spec.split(":", 1)
        name, path = rest.split("=", 1)
        lines = Path(path).read_text().splitlines()
        subsets.setdefault(bench, {})[name] = {
            line.strip() for line in lines if line.strip()
        }
    out = {}
    for bench, spec in config.items():
        runs = {
            run: load(bench, eval_dir, spec.get("judges", {}).get(run))
            for run, eval_dir in spec["runs"].items()
        }
        for mean_spec in args.mean:
            name, members = mean_spec.split("=", 1)
            if not all(m in runs for m in members.split(",")):
                continue  # a partial mean would be wrong
            parts = [runs[m] for m in members.split(",")]
            runs[name] = {}
            for metric in set.intersection(*(set(p) for p in parts)):
                items = parts[0][metric].keys()
                assert all(p[metric].keys() == items for p in parts), (bench, name)
                values = {i: [p[metric][i] for p in parts] for i in items}
                runs[name][metric] = {
                    i: (
                        sum(x for x in v if x is not None)
                        / len([x for x in v if x is not None])
                        if any(x is not None for x in v)
                        else None
                    )
                    for i, v in values.items()
                }
        some = next(iter(next(iter(runs.values())).values()))
        sets = {"all": set(some), **subsets.get(bench, {})}
        table = {}
        for run, values in runs.items():
            table[run] = {
                name: {
                    metric: round(mean(v[i] for i in cases if i in v), 2)
                    for metric, v in values.items()
                }
                | {"items": len(cases & set(some))}
                for name, cases in sets.items()
            }
        pairs = {}
        for a, b in args.pair:
            if a not in runs or b not in runs:
                continue
            pairs[f"{a} -> {b}"] = {
                name: {
                    metric: paired(
                        runs[a][metric], runs[b][metric], sorted(cases & set(some))
                    )
                    for metric in runs[a].keys() & runs[b].keys()
                }
                for name, cases in sets.items()
            }
        out[bench] = {"table": table, "pairs": pairs}
        print(bench, json.dumps(out[bench]))
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
