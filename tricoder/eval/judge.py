"""Judge published evaluation renders with one frozen VLM (High-L columns).

The paper's judge (GPT-4o-2024-05-13) is retired, so a current judge scores
the released models' outputs first; ours are then scored by the identical
frozen judge and decoding. Evaluation only: never training, rewards or data
filtering. The benchmark module supplies `judge_parts(reference_png,
generated_png)`, `judge_score(text)` and `blank(image)`, optionally
`judge_system()` and `JUDGE_SAMPLING` (FigCodeBench MMOS); a row is judged when
it executed and its render is not blank, and High-L divides by every row
(official: failures count 0). A response `judge_score` cannot read (None)
counts 0 and is reported as invalid.
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import tarfile
from pathlib import Path

from tricoder.eval.run_eval import BENCHMARKS, canonical, messages

SAMPLING = {"max_tokens": 1024, "temperature": 0.0}  # VLMEvalKit's judge settings


def renders(path: Path) -> dict[int, bytes]:
    """renders.tar members renders/{index:05d}_0.png (first program's render)."""
    with tarfile.open(path) as archive:
        return {
            int(member.name[8:13]): archive.extractfile(member).read()
            for member in archive
            if member.isfile() and member.name.endswith("_0.png")
        }


def requests(module, cases: list[dict], rows: list[dict], images: dict) -> list:
    from PIL import Image

    jobs = []
    for position, (case, row) in enumerate(zip(cases, rows)):
        if row["id"] != case["id"]:
            raise ValueError("scores.jsonl and the benchmark cases are not aligned")
        png = images.get(case.get("index", position)) if row["executed"] else None
        if png is not None and not module.blank(Image.open(io.BytesIO(png))):
            reference = case.get("image") or Path(case["image_path"]).read_bytes()
            jobs.append((case, module.judge_parts(reference, png)))
    return jobs


def judge(
    model: Path,
    prompts: list[list],
    tensor_parallel: int,
    system: str | None = None,
    sampling: dict = SAMPLING,
) -> list[str]:
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=str(model),
        tensor_parallel_size=tensor_parallel,
        max_model_len=32768,
        limit_mm_per_prompt={"image": 2},
        gpu_memory_utilization=0.9,
        seed=0,
        # One reference figure recurs across the judged evals; with the
        # processor cache on, vLLM asserts "Expected a cached item" once the
        # engine side has evicted it (FigCodeBench LaTeX, 5 evals per job).
        mm_processor_cache_gb=0,
    )
    outputs = engine.chat(
        [messages({"parts": parts, "system": system}) for parts in prompts],
        SamplingParams(seed=0, **sampling),
        use_tqdm=False,
    )
    return [output.outputs[0].text for output in outputs]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), required=True)
    parser.add_argument("--judge-model", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensor-parallel", type=int, default=4)
    args = parser.parse_args()
    module = importlib.import_module(BENCHMARKS[args.benchmark])
    if hasattr(module, "prepare"):
        module.prepare(args.dataset_root)
    cases = module.cases(args.dataset_root)
    batches = []
    for directory in args.eval_dir:
        rows = [json.loads(line) for line in (directory / "scores.jsonl").open()]
        if len(rows) != len(cases):
            raise ValueError(f"{directory}: every case needs one scored row")
        jobs = requests(module, cases, rows, renders(directory / "renders.tar"))
        batches.append((directory, rows, jobs))
    prompts = [parts for _, _, jobs in batches for _, parts in jobs]
    sampling = getattr(module, "JUDGE_SAMPLING", SAMPLING)
    system = module.judge_system() if hasattr(module, "judge_system") else None
    texts = iter(
        judge(args.judge_model, prompts, args.tensor_parallel, system, sampling)
    )
    summary = {}
    for directory, rows, jobs in batches:
        judged = {case["id"]: next(texts) for case, _ in jobs}
        results = []
        for row in rows:
            score = module.judge_score(judged[row["id"]]) if row["id"] in judged else 0
            results.append(
                {
                    "id": row["id"],
                    "judged": row["id"] in judged,
                    "invalid": score is None,
                    "score": score or 0,
                    "response": judged.get(row["id"]),
                }
            )
        out = args.output_dir / directory.name
        out.mkdir(parents=True)
        (out / "judge_scores.jsonl").write_bytes(
            b"".join(canonical(row) for row in results)
        )
        summary[directory.name] = {
            "rows": len(results),
            "judged": len(judged),
            "invalid": sum(row["invalid"] for row in results),
            "high_level": sum(row["score"] for row in results) / len(results),
            "sampling": sampling,
        }
    (args.output_dir / "judge_metrics.json").write_bytes(canonical(summary))
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
