"""3DCodeBench tables for the paper (evaluation harness, 2026-10-21).

Per eval directory (its metrics.json): executability over all cases, and per
metric (SigLIP-2, DINOv3, Uni3D 3D-3D, Chamfer yaw-min) the penalized mean
(failures score 0; the official all-211 summary) and the conditional mean over
the cases the scorer scored, on all cases and on each --cases NAME=FILE list (one
instance per line; the data pipeline's frozen P0-D1 lists: clean, unseen factories).
Chamfer has no penalized mean here: the official penalty is 1.5 x the run's worst CD.

--seeds NAME=DIR,DIR,... (eval directory names, repeatable): one checkpoint's
sampling seeds (seed 0 = the standard eval, then --threedcb-seed 1, 2) as one
run. Executability becomes the per-case pass rate, the penalized means average
the seeds per case, the conditional means pool executed (case, seed) pairs, and
the row adds each seed's executability and a 95% bootstrap interval over cases,
and the stable-solve share: cases that execute in a majority of the seeds (2 of
3).

--pair A B (eval directory or --seeds names, repeatable): a paired bootstrap
95% interval of B - A over cases for executability (per-case pass rates) and
penalized SigLIP-2 / Uni3D, exact McNemar on executability per seed (seed k
of A vs seed k of B) and, for seeded runs, the stable-solve difference, per case
set.

Usage: python -m tricoder.eval.tables_3dcb [--cases NAME=FILE ...] [--seeds NAME=DIR,DIR ...]
    [--pair A B ...] --out OUT.json EVAL_DIR [EVAL_DIR ...]"""

import argparse
import json
import random
from math import comb
from pathlib import Path

METRICS = {  # name: (metrics.json key, per-instance field)
    "siglip2": ("image_similarity_siglip2", "score_mean"),
    "dinov3": ("image_similarity_dinov3", "score_mean"),
    "uni3d": ("shape_uni3d", "cos_3d_3d"),
    "chamfer": ("shape_chamfer", "cd_yawmin"),
}


def load(path: Path) -> dict:
    """Per case, one entry per seed (here one): rendered, and each score."""
    data = json.loads((path / "metrics.json").read_text())
    # An answer still unparsable after the retries has no program: a failure.
    ok = {i: [False] for i in data.get("unparsed_after_retries", [])}
    ok |= {e["instance"]: [e["render"] == "OK"] for e in data["execution"]}
    # The official per-case scores, None where the scorer had none (a failure).
    # A mesh can score without a successful render (2 cases per Qwen3-VL-8B task).
    scores = {}
    for name, (key, field) in METRICS.items():
        per = data["metrics"]["all"][key]["per_instance"]
        scores[name] = {p["instance"]: [p[field]] for p in per}
    return {
        "task": data["task"],
        "ok": ok,
        "scores": scores,
        "official": data["metrics"],
    }


def merge(seeds: list) -> dict:
    """One checkpoint's seeds as one run: per case, the seeds' entries."""
    if len({run["task"] for run in seeds}) != 1 or any(
        run["ok"].keys() != seeds[0]["ok"].keys() for run in seeds
    ):
        raise ValueError("seeds must share the task and the case set")
    return {
        "task": seeds[0]["task"],
        "ok": {c: [x for run in seeds for x in run["ok"][c]] for c in seeds[0]["ok"]},
        "scores": {
            name: {
                c: [x for run in seeds for x in run["scores"][name].get(c, [None])]
                for c in seeds[0]["scores"][name]
            }
            for name in METRICS
        },
    }


def average(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def mean(values) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def stable(oks: list) -> bool:
    return 2 * sum(oks) > len(oks)


def summarize(run: dict, cases: set) -> dict:
    common = sorted(cases & run["ok"].keys())
    rates = [average(run["ok"][c]) for c in common]
    row = {"cases": len(rates), "exec": mean(rates)}
    seeds = len(run["ok"][common[0]])
    if seeds > 1:
        row["exec_seeds"] = [
            mean(run["ok"][c][k] for c in common) for k in range(seeds)
        ]
        row["exec_ci"] = bootstrap(rates)
        stables = [stable(run["ok"][c]) for c in common]
        row["exec_stable"] = mean(stables)
        row["exec_stable_ci"] = bootstrap(stables)
    for name, scores in run["scores"].items():
        scored = cases & scores.keys()
        valid = [v for c in scored for v in scores[c] if v is not None]
        if name != "chamfer":
            row[f"{name}_pen"] = mean(
                average(v or 0.0 for v in scores[c]) for c in scored
            )
        row[f"{name}_cond"] = mean(valid)
    return row


def mcnemar(a: list, b: list) -> float:
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    n = a_only + b_only
    return (
        min(1.0, 2 * sum(comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2**n)
        if n
        else 1.0
    )


def bootstrap(diffs: list, draws: int = 10000, seed: int = 0) -> list:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(draws))
    return [
        round(means[int(0.025 * draws)], 4),
        round(means[int(0.975 * draws) - 1], 4),
    ]


def compare(a: dict, b: dict, cases: set) -> dict:
    common = sorted(cases & a["ok"].keys() & b["ok"].keys())
    diffs = [average(b["ok"][c]) - average(a["ok"][c]) for c in common]
    seeds = min(len(a["ok"][common[0]]), len(b["ok"][common[0]]))
    row = {
        "cases": len(common),
        "exec_diff": round(average(diffs), 4),
        "exec_ci": bootstrap(diffs),
        "mcnemar_p": [
            round(
                mcnemar(
                    [a["ok"][c][k] for c in common], [b["ok"][c][k] for c in common]
                ),
                4,
            )
            for k in range(seeds)
        ],
    }
    if seeds > 1:
        diffs = [stable(b["ok"][c]) - stable(a["ok"][c]) for c in common]
        row["stable_diff"] = round(average(diffs), 4)
        row["stable_ci"] = bootstrap(diffs)
    for name in ("siglip2", "uni3d"):
        sa, sb = a["scores"][name], b["scores"][name]
        scored = [c for c in common if c in sa and c in sb]
        diffs = [
            average(v or 0.0 for v in sb[c]) - average(v or 0.0 for v in sa[c])
            for c in scored
        ]
        row[f"{name}_pen_diff"] = round(average(diffs), 4)
        row[f"{name}_pen_ci"] = bootstrap(diffs)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", action="append", default=[])
    parser.add_argument("--seeds", action="append", default=[])
    parser.add_argument("--pair", nargs=2, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("evals", type=Path, nargs="+")
    args = parser.parse_args()
    extra = {}
    for spec in args.cases:
        name, path = spec.split("=", 1)
        extra[name] = {
            line.strip() for line in Path(path).read_text().splitlines() if line.strip()
        }
    runs = {path.name: load(path) for path in args.evals}
    for spec in args.seeds:
        name, members = spec.split("=", 1)
        runs[name] = merge([runs[member] for member in members.split(",")])
    tables, pairs = {}, {}
    for name, run in runs.items():
        every = set(run["ok"])
        sets = {"all": every, **extra}
        tables[name] = {
            "task": run["task"],
            **{s: summarize(run, c) for s, c in sets.items()},
        }
        if "official" not in run:  # seeds: each member is checked on its own
            continue
        # The full-set penalized/conditional means must match the official summary.
        # A run with no executed case has no conditional mean (None).
        official = run["official"]["all"]["shape_uni3d"]["cos_3d_3d"]
        for key, ours in (("penalized_mean", "pen"), ("conditional_mean", "cond")):
            want, got = official[key], tables[name]["all"][f"uni3d_{ours}"]
            assert want == got or abs(want - got) < 1e-3, name
    for a, b in args.pair:
        every = set(runs[a]["ok"]) & set(runs[b]["ok"])
        sets = {"all": every, **extra}
        pairs[f"{a} -> {b}"] = {
            s: compare(runs[a], runs[b], c) for s, c in sets.items()
        }
    args.out.write_text(json.dumps({"tables": tables, "pairs": pairs}, indent=1))
    for name, table in tables.items():
        print(name, json.dumps({s: v for s, v in table.items() if s != "task"}))
    for key, rows in pairs.items():
        print(key, json.dumps(rows))


if __name__ == "__main__":
    main()
