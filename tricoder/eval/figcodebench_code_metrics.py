# Portions adapted from FigCodeBench (github.com/zijianchen98/FigCodeBench, rev 89f78161),
# Copyright (c) 2026 Zijian Chen, MIT License. See THIRD_PARTY_LICENSES.md.
"""FigCodeBench code-oriented metrics for our eval jobs' generations, computed
with the official metrics/code-oriented functions (FigCodeBench@89f78161).

Generations (scores.jsonl rows of tricoder.eval.figcodebench) are laid out
as the official results_final/<model>/<language>/... tree, so its
collect_targets, read_code, code_tokens, build_ignored_ngrams (CrystalBLEU's
500 most frequent ground-truth n-grams per language), get_ast, api_calls,
multiset_scores, compute_codebert (neulab/codebert-python) and corpus_bleu
(SmoothingFunction().method3) run unchanged. Departures from its main():
Matlab is not evaluated (no licence); R AST similarity is not computed, as the
official extract_r_ast_features.R is not released (an empty feature set would
score 1.0); targets are the items that have a figure (the model's input);
groups add the figure category and difficulty tier. With --ast-timeout, a
generation whose AST takes longer (pylatexenc recursing for hours on a few
degenerate LaTeX outputs) scores as unparsable, the official failure value.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import signal
import sys
from collections import Counter, defaultdict
from pathlib import Path

LANGUAGES = ("python", "R", "latex")
SUFFIX = {"python": ".py", "R": ".R", "latex": ".tex"}


def official(repo: Path):
    path = repo / "metrics/code-oriented/compute_code_oriented_metrics.py"
    spec = importlib.util.spec_from_file_location("fcb_official_code_metrics", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


class AstTimeout(BaseException):
    """Not an Exception, so the parsers' own handlers do not swallow it."""


def timed_ast(m, target, code: str, path: Path, seconds: float | None):
    """get_ast, or the official parse-failure value after `seconds`."""
    if not seconds:
        return m.get_ast(target.language, code, path, {})

    def expire(signum, frame):
        raise AstTimeout

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        try:
            signal.setitimer(signal.ITIMER_REAL, seconds)
            return m.get_ast(target.language, code, path, {})
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    except AstTimeout:
        print(f"AST timeout ({seconds:g} s): {target.record_id}", file=sys.stderr)
        return Counter(), False
    finally:
        signal.signal(signal.SIGALRM, previous)


def pairs_for(
    m, targets, model: str, gt_cache, gt_struct, ast_timeout: float | None = None
) -> list:
    pairs = []
    for target in targets:
        pred_path = m.RESULTS_ROOT / model / target.language / target.relative_path
        if not pred_path.exists():
            pairs.append(m.PairMetric(target=target, matched=False))
            continue
        pred_code = m.read_code(pred_path)
        gt_code, gt_tokens = gt_cache[target.gt_path]
        gt_ast, gt_ok, gt_api = gt_struct[target.gt_path]
        if target.language == "R":  # official R parser helper not released
            ast_f1, pred_ok = None, False
        else:
            pred_ast, pred_ok = timed_ast(m, target, pred_code, pred_path, ast_timeout)
            ast_f1 = m.multiset_scores(gt_ast, pred_ast)[2]
        api_p, api_r, api_f1, api_i, gt_n, pred_n = m.multiset_scores(
            gt_api, m.api_calls(target.language, pred_code)
        )
        pairs.append(
            m.PairMetric(
                target=target,
                matched=True,
                gt_tokens=gt_tokens,
                pred_tokens=m.code_tokens(pred_code, pred_path.name),
                ast_similarity=ast_f1,
                gt_ast_ok=gt_ok,
                pred_ast_ok=pred_ok,
                api_precision=api_p,
                api_recall=api_r,
                api_f1=api_f1,
                api_intersection=api_i,
                gt_api_count=gt_n,
                pred_api_count=pred_n,
            )
        )
    return pairs


def summary(m, items: list, ignored: dict) -> dict:
    """One group, each metric computed as the official summarize() does."""
    matched = [p for p in items if p.matched]
    language = items[0].target.language
    out = {"n": len(items), "matched": len(matched)}
    if not matched:
        return out
    out["crystalbleu"] = m.corpus_bleu(
        [[p.gt_tokens] for p in matched],
        [p.pred_tokens for p in matched],
        ignoring=ignored[language],
        smoothing_function=m.SmoothingFunction().method3,
    )
    ast_values = [p.ast_similarity for p in matched if p.ast_similarity is not None]
    out["ast_similarity"] = m.mean_or_blank(ast_values) if ast_values else None
    overlap = sum(p.api_intersection for p in matched)
    gt_api, pred_api = (
        sum(p.gt_api_count for p in matched),
        sum(p.pred_api_count for p in matched),
    )
    precision = overlap / pred_api if pred_api else (1.0 if gt_api == 0 else 0.0)
    recall = overlap / gt_api if gt_api else (1.0 if pred_api == 0 else 0.0)
    out["api_f1_micro"] = (
        2 * precision * recall / (precision + recall) if precision + recall else 0.0
    )
    # The paper's F_API: the per-item F1 averaged over every item (missing = 0).
    out["api_f1_mean"] = m.zero_filled_mean(
        [p.api_f1 for p in matched if p.api_f1 is not None], len(items)
    )
    f1 = [p.codebert_f1 for p in matched if p.codebert_f1 is not None]
    out["codebertscore_f1"] = sum(f1) / len(f1) if f1 else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--tiers", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--scores", action="append", required=True, help="LABEL=scores.jsonl"
    )
    parser.add_argument("--codebert-model", type=Path)
    parser.add_argument("--ast-timeout", type=float, help="seconds per generation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    m = official(args.repo)
    m.DATA_ROOT, m.LANGUAGES = args.data_root, LANGUAGES
    m.RESULTS_ROOT, m.CHECKPOINT_DIR = (
        args.work / "results_final",
        args.work / "codebert",
    )
    tiers = json.loads(args.tiers.read_text())["items"]
    rows = {}
    for item in args.scores:
        label, path = item.split("=", 1)
        rows[label] = {
            r["id"]: r for r in map(json.loads, Path(path).read_text().splitlines())
        }
    case_ids = set.union(*(set(r) for r in rows.values()))
    targets = [t for t in m.collect_targets() if t.record_id in case_ids]
    for label, by_id in rows.items():
        for target in targets:
            if target.record_id in by_id:
                path = m.RESULTS_ROOT / label / target.language / target.relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(by_id[target.record_id]["code"], encoding="utf-8")
    gt_cache = {}
    for target in targets:
        code = m.read_code(target.gt_path)
        gt_cache[target.gt_path] = (code, m.code_tokens(code, target.gt_path.name))
    ignored = m.build_ignored_ngrams(targets, gt_cache)
    gt_struct = {}
    for target in targets:
        code = gt_cache[target.gt_path][0]
        ast_features, ok = (
            (None, False)
            if target.language == "R"
            else m.get_ast(target.language, code, target.gt_path, {})
        )
        gt_struct[target.gt_path] = (
            ast_features,
            ok,
            m.api_calls(target.language, code),
        )
    metrics = {
        label: pairs_for(m, targets, label, gt_cache, gt_struct, args.ast_timeout)
        for label in rows
    }
    if args.codebert_model:
        m.compute_codebert(metrics, args.codebert_model, 8, 128)
    report = {}
    for label, pairs in metrics.items():
        groups = defaultdict(list)
        for pair in pairs:
            t = pair.target
            category = rows[label][t.record_id]["category"]
            tier = tiers[t.record_id]["tier"]
            for key in (
                "all",
                t.language,
                f"{t.language}/{category}",
                f"{t.language}/{tier}",
                f"{t.language}/{category}/{tier}",
                f"{t.language}/{t.variant}",
                f"{t.language}/{t.source}",
            ):
                groups[key].append(pair)
        report[label] = {
            key: summary(m, items, ignored)
            for key, items in sorted(groups.items())
            if key != "all"  # CrystalBLEU's ignored n-grams are per language
        }
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True))
    print(
        json.dumps(
            {label: groups.get("python", {}) for label, groups in report.items()},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
