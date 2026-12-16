"""Clean-state replay of a data pilot (the R plotting pilot; --pilot
tricoder.data.tikz_pilot for LaTeX figures): the recorded completions run through
tricoder.eval.run_eval.evaluate() again, each program in a fresh sandbox. Only generation is replaced (by the recorded text). filter_pairs.py
keeps a pair only if the replayed render has the same pixels as the recorded
one.

With --repair, every program that failed is first passed through
tricoder.data.rplot_pilot.repair() (missing library() lines added); the repaired
ones run in place of the recorded text and are listed in repaired.json. Replay
that output again for its own clean-state check.

Writes OUTPUT_DIR as an eval output (generations.jsonl, scores.jsonl,
metrics.json, renders/) plus renders.tar.
"""

import argparse
import importlib
import json
import shutil
from pathlib import Path

import tricoder.eval.run_eval as vincicoder_eval
from tricoder.eval.figcodebench import code_of


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sandbox-cli", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--pilot", default="tricoder.data.rplot_pilot")
    args = parser.parse_args()
    pilot = importlib.import_module(args.pilot)
    vincicoder_eval.BENCHMARKS.setdefault(pilot.NAME, args.pilot)

    def lines(name):
        text = (args.eval_dir / name).read_text()
        return [json.loads(line) for line in text.splitlines()]

    recorded = lines("generations.jsonl")
    cases = pilot.cases(args.dataset_root)[: len(recorded)]
    if [case["id"] for case in cases] != [row["id"] for row in recorded]:
        raise ValueError("the recorded generations do not match the sources")
    repaired = []
    if args.repair:
        for row, score in zip(recorded, lines("scores.jsonl"), strict=True):
            fixed = (
                None if score["executed"] else pilot.repair(code_of(row["completion"]))
            )
            if fixed:
                row["completion"] = "```r\n" + fixed + "```"
                repaired.append(row["id"])

    def replay(model, items, *_, **__):
        assert len(items) == len(recorded)
        return [row["completion"] for row in recorded]

    vincicoder_eval.generate = replay
    metrics = vincicoder_eval.evaluate(
        argparse.Namespace(
            benchmark=pilot.NAME,
            model=Path("replay"),
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            gpus=0,
            tensor_parallel=1,
            concurrency=args.concurrency,
            limit=len(recorded),
            max_tokens=0,
            chat_template_kwargs="",
            sampling="benchmark",
            sandbox_cli=args.sandbox_cli,
            render_worker=pilot.WORKER,
            # The pilot's own SANDBOX_RUNTIMES pin the runtime.
            sandbox_runtime_uri=None,
            sandbox_runtime_sha256=None,
            sandbox_python_runtime_uri=None,
            sandbox_python_runtime_sha256=None,
        )
    )
    if args.repair:
        (args.output_dir / "repaired.json").write_text(json.dumps(repaired) + "\n")
    shutil.make_archive(
        str(args.output_dir / "renders"), "tar", args.output_dir, "renders"
    )
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
