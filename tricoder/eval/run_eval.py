"""Official-benchmark evaluation on one 4-GPU node: generate, execute, score.

Generation runs vLLM greedily, one engine per GPU over disjoint shards. Every
generated program runs only in the sandbox (the benchmark's own worker,
or the shared render worker); scores come from each benchmark module, whose
failures stay in the denominator. Benchmark modules expose `NAME`, `SAMPLING`,
`cases(root)`, `prompt(case)` ({"image", "text", "system"} or ordered
{"parts": [("text", str) | ("image", PNG bytes), ...]}), `programs(case,
completion)`, `score(case, completion, results)` and `aggregate(rows)`, plus an
optional `WORKER` (sandbox worker script path), `prepare(root)` hook and
`SCORE_IN_PROCESSES` (CPU-bound scorers run in a process pool; GPU ones stay
serial in this process). Optional `WORKERS` (label -> worker script) runs a
program whose language reads "label:language" in that worker, and
`prescore(cases, completions, outcomes)` returns the cases score() receives,
after GPU scoring here (the candidate pool's DINOv2).

When sandbox cannot lease VMs, `--generate-only` stops after generations.jsonl, and
a later `--generations DIR` run scores that run's completions without
generating, once DIR/metrics.json shows the same benchmark and sampling. DIR
can also be a full run, to re-score its completions with the current worker.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

BENCHMARKS = {
    "chartmimic": "tricoder.eval.chartmimic",
    # direct_1800 (VINCICODER_CHARTMIMIC_SPLIT=1800, set by the eval worker).
    "chartmimic1800": "tricoder.eval.chartmimic",
    "chemdraw": "tricoder.eval.chemdraw",
    "design2code": "tricoder.eval.design2code",
    # Sensitivity: no check_repetitive_content cut (set by the eval worker).
    "design2codenorep": "tricoder.eval.design2code",
    "figcodebench": "tricoder.eval.figcodebench",
    "figcodebenchdev": "tricoder.eval.figcodebench",
    # The same module for R and LaTeX (VINCICODER_FIGCODEBENCH_LANGUAGES, set by
    # the eval worker).
    "figcodebenchr": "tricoder.eval.figcodebench",
    "figcodebenchlatex": "tricoder.eval.figcodebench",
    "image2struct": "tricoder.eval.image2struct",
    # Non-test dev sets for checkpoint choice (data pipeline, P0-D3): the same
    # modules on dev data at the test files' relative paths.
    "chartmimicdev": "tricoder.eval.chartmimic",
    "chartmimicinterv": "tricoder.eval.chartmimic",
    "chemdrawdev": "tricoder.eval.chemdraw",
    "design2codedev": "tricoder.eval.design2code",
    "image2structdev": "tricoder.eval.image2struct",
    "unisvgdev": "tricoder.eval.unisvg",
    # the data pipeline's R plotting-data pilot: teacher generation, not an evaluation.
    "rlpoolr": "tricoder.data.rlpool",  # RL problem pool sampling, not an evaluation
    "rlpooltikz": "tricoder.data.rlpool",
    "rlpoolpython": "tricoder.data.rlpool",
    # 2D candidate pool for the structure-term SNR test, not an evaluation.
    "pool2dchemdraw": "tricoder.data.pool2d",
    "pool2dchart": "tricoder.data.pool2d",
    "pool2dweb": "tricoder.data.pool2d",
    "rplotpilot": "tricoder.data.rplot_pilot",
    "unisvg": "tricoder.eval.unisvg",
    # Held-out same-image Python/R/TikZ dev eval (cross-language plan stage 1).
    "xlang": "tricoder.eval.xlang",
    # Its native-style view (VINCICODER_XLANG_VIEW, set by the eval worker).
    "xlangnative": "tricoder.eval.xlang",
}
MAX_MODEL_LEN = 32768
# Latest-Qwen runtime (vLLM 0.31, VINCICODER_EVAL_MODERN=1): FlashInfer's
# prebuilt cubins are not on PyPI and the node has no nvcc for its JIT, so the
# kernels that default to FlashInfer on newer GPU architectures stay on Triton/torch (the sampler
# is switched off by the environment script).
MODERN_ENGINE = {
    "attention_backend": "TRITON_ATTN",
    "mm_encoder_attn_backend": "TORCH_SDPA",
    "gdn_prefill_backend": "triton",
    "moe_backend": "triton",
}


def engine_options() -> dict:
    options = MODERN_ENGINE if os.environ.get("VINCICODER_EVAL_MODERN") == "1" else {}
    # Our trained exports keep their FP32 masters; they decode in BF16, as they
    # trained under autocast (vLLM's "auto" may pick FP16 for FP32 weights).
    if os.environ.get("VINCICODER_EVAL_DTYPE"):
        options = {**options, "dtype": os.environ["VINCICODER_EVAL_DTYPE"]}
    return options


def canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n").encode()


def part(kind: str, value) -> dict:
    if kind == "text":
        return {"type": "text", "text": value}
    if kind == "image":
        encoded = base64.b64encode(value).decode()
        return {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + encoded},
        }
    raise ValueError("prompt parts are ('text', str) or ('image', PNG bytes)")


def messages(item: dict) -> list[dict]:
    """One user turn: the benchmark's ordered `parts`, else the image first,
    then the official instruction text."""
    parts = item.get("parts") or [("image", item["image"]), ("text", item["text"])]
    content = [part(kind, value) for kind, value in parts]
    turns = (
        [{"role": "system", "content": item["system"]}] if item.get("system") else []
    )
    # `prefix`: the assistant turn starts with this text and the model continues it.
    reply = (
        [{"role": "assistant", "content": item["prefix"]}] if item.get("prefix") else []
    )
    return turns + [{"role": "user", "content": content}] + reply


def model_sampling(model: Path) -> dict:
    """The model's generation_config.json decoding (greedy unless do_sample)."""
    config = json.loads((model / "generation_config.json").read_text())
    if not config.get("do_sample"):
        return {"temperature": 0.0}
    keys = ("temperature", "top_p", "top_k", "repetition_penalty")
    return {key: config[key] for key in keys if key in config}


def generate_shard(
    model: str,
    shard: list[dict],
    sampling: dict,
    device: int | str,
    out: str,
    chat_kwargs: dict | None = None,
    tensor_parallel: int = 1,
):
    """Child process: one vLLM engine on its GPU(s), completions in input order."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=model,
        tensor_parallel_size=tensor_parallel,
        max_model_len=MAX_MODEL_LEN,
        # 3DCodeBench image-to-3D sends four reference views per prompt.
        limit_mm_per_prompt={
            "image": max(
                sum(kind == "image" for kind, _ in item.get("parts", [])) or 1
                for item in shard
            )
        },
        gpu_memory_utilization=0.85,
        seed=0,
        **engine_options(),
    )
    params = SamplingParams(**{"seed": 0, **sampling})  # resamples pass their own seed
    if any("seed" in item for item in shard):
        # Repeated prompts (RL pool samples) carry their own seeds: engines are
        # seeded alike, so unseeded copies on different GPUs decode identically.
        params = [
            SamplingParams(**{**sampling, "seed": item["seed"]}) for item in shard
        ]
    prefixed = {bool(item.get("prefix")) for item in shard}
    if len(prefixed) > 1:
        raise ValueError("a shard's prompts must all carry a prefix or none")
    outputs = engine.chat(
        [messages(item) for item in shard],
        params,
        use_tqdm=False,
        # e.g. {"enable_thinking": false}: Qwen3.5+ think by default.
        chat_template_kwargs=chat_kwargs,
        **(
            {"add_generation_prompt": False, "continue_final_message": True}
            if prefixed == {True}
            else {}
        ),
    )
    Path(out).write_bytes(
        b"".join(
            canonical({"index": item["index"], "completion": result.outputs[0].text})
            for item, result in zip(shard, outputs)
        )
    )


def generate(
    model: Path,
    items: list[dict],
    sampling: dict,
    gpus: int,
    work: Path,
    chat_kwargs: dict | None = None,
    tensor_parallel: int = 1,
):
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    # One engine per `tensor_parallel` GPUs (a model too large for one GPU).
    engines = gpus // tensor_parallel
    shards = [items[engine::engines] for engine in range(engines)]
    processes = []
    for device, shard in enumerate(shards):
        if not shard:
            continue
        visible = ",".join(
            str(gpu)
            for gpu in range(device * tensor_parallel, (device + 1) * tensor_parallel)
        )
        process = context.Process(
            target=generate_shard,
            args=(
                str(model),
                shard,
                sampling,
                visible,
                str(work / f"shard{device}.jsonl"),
                chat_kwargs,
                tensor_parallel,
            ),
        )
        process.start()
        processes.append((device, process))
    for device, process in processes:
        process.join()
        if process.exitcode:
            raise RuntimeError(f"generation on GPU {device} failed: {process.exitcode}")
    completions = {}
    for device, _ in processes:
        for line in (work / f"shard{device}.jsonl").read_text().splitlines():
            row = json.loads(line)
            completions[row["index"]] = row["completion"]
    if sorted(completions) != list(range(len(items))):
        raise RuntimeError("every prompt needs exactly one completion")
    return [completions[index] for index in range(len(items))]


# A program whose sandbox request fails twice (e.g. a response over the transport
# limit) scores as a failed render instead of stopping the eval; more than this
# share of such programs still stops it as an infrastructure fault.
MAX_INFRA_FAILURE_SHARE = 0.005


def execute(
    renderer,
    jobs: list[tuple[int, int, str, str]],
    concurrency: int,
    failures: list | None = None,
):
    """(case, program, language, payload) -> {(case, program): (image, report)}."""
    from tricoder.sandbox.errors import RenderInfrastructureError

    def run(job):
        case, program, language, payload = job
        try:
            return (case, program), renderer.run(language, payload)
        except RenderInfrastructureError:
            if failures is None:
                raise
        try:  # one retry: transient faults pass, an oversize response fails again
            return (case, program), renderer.run(language, payload)
        except RenderInfrastructureError as error:
            failures.append({"case": case, "program": program, "error": str(error)})
            return (case, program), (None, {"error": f"sandbox infrastructure: {error}"})

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = dict(pool.map(run, jobs))
    if failures and len(failures) > max(1, MAX_INFRA_FAILURE_SHARE * len(jobs)):
        raise RenderInfrastructureError(f"{len(failures)} programs failed in sandbox")
    return results


class LanguageRenderers:
    """Programs go to their language's sandbox renderer; the worker reads the
    language from the request, so the sandbox route is only a label."""

    def __init__(self, renderers: dict):
        self.renderers = renderers

    def run(self, language: str, code: str):
        route = "python" if language == "python" else "latex"
        return self.renderers[language].run(route, code)


class WorkerRenderers:
    """A "label:language" program runs in the module's `WORKERS` label worker,
    any other in the default one; the runtimes are the same."""

    def __init__(self, default, renderers: dict):
        self.default, self.renderers = default, renderers

    def run(self, language: str, code: str):
        label, _, language = language.rpartition(":")
        return (self.renderers[label] if label else self.default).run(language, code)


def evaluate(args) -> dict:
    module = importlib.import_module(BENCHMARKS[args.benchmark])
    out = args.output_dir
    (out / "renders").mkdir(parents=True)
    started = time.monotonic()

    def phase(name, **counts):  # progress in the job log, nothing else
        print(
            json.dumps(
                {"phase": name, "seconds": round(time.monotonic() - started), **counts}
            ),
            flush=True,
        )

    if hasattr(module, "prepare"):
        module.prepare(args.dataset_root)
    cases = module.cases(args.dataset_root)
    # Callers that build their own namespace (replays, tests) have no offset.
    cases = cases[getattr(args, "offset", 0) :]
    if args.limit:
        cases = cases[: args.limit]
    items = [
        {"index": index, **module.prompt(case)} for index, case in enumerate(cases)
    ]
    # Sensitivity runs may raise the generation cap or decode with the model's
    # own generation_config.json (HF/vLLM defaults); everything else is fixed.
    sampling = {
        **module.SAMPLING,
        **({"max_tokens": args.max_tokens} if args.max_tokens else {}),
        **(model_sampling(args.model) if args.sampling == "model" else {}),
    }
    chat_kwargs = json.loads(args.chat_template_kwargs or "null")
    record = {
        "benchmark": module.NAME,
        "model": str(args.model),
        "sampling": sampling,
        "chat_template_kwargs": chat_kwargs,
        "engine": engine_options(),
        "max_model_len": MAX_MODEL_LEN,
    }
    generated = getattr(args, "generations", None)
    if generated:
        earlier = json.loads((generated / "metrics.json").read_bytes())
        if any(earlier[key] != record[key] for key in record if key != "engine"):
            raise ValueError("generations need a run with these settings")
        record["engine"] = earlier["engine"]  # the engine that wrote them
        lines = (generated / "generations.jsonl").read_text().splitlines()
        by_id = {row["id"]: row["completion"] for row in map(json.loads, lines)}
        completions = [by_id[case["id"]] for case in cases]
    else:
        completions = generate(
            args.model,
            items,
            sampling,
            args.gpus,
            out,
            chat_kwargs,
            args.tensor_parallel,
        )
    (out / "generations.jsonl").write_bytes(
        b"".join(
            canonical({"id": case["id"], "completion": completion})
            for case, completion in zip(cases, completions)
        )
    )
    record["generations_sha256"] = hashlib.sha256(
        (out / "generations.jsonl").read_bytes()
    ).hexdigest()
    if generated and record["generations_sha256"] != earlier["generations_sha256"]:
        raise ValueError("generations differ from the generate-only run's")
    if getattr(args, "generate_only", False):
        metrics = {**record, "generate_only": True, "cases": len(cases)}
        (out / "metrics.json").write_bytes(canonical(metrics))
        return metrics
    from tricoder.sandbox.service import BatchingRenderer, ServiceRenderer

    worker = Path(getattr(module, "WORKER", args.render_worker))
    concurrency = args.concurrency
    if hasattr(module, "SANDBOX_RUNTIMES"):
        # One sandbox runtime, limit and batch size per program language
        # (FigCodeBench), for the languages this evaluation runs.
        renderers = {}
        for language in module.LANGUAGES:
            uri, checksum = module.SANDBOX_RUNTIMES[language]
            single = ServiceRenderer(
                cli=args.sandbox_cli,
                worker=worker,
                runtime_uri=uri,
                runtime_sha256=checksum,
                timeout=module.SANDBOX_TIMEOUTS[language],
            )
            size = module.SANDBOX_BATCH[language]
            # One archive per renderer, so every program shares its route (None).
            renderers[language] = (
                BatchingRenderer(single, size=size, routes=(None,))
                if size > 1
                else single
            )
            # As many sandbox requests in flight as unbatched.
            concurrency = max(concurrency, args.concurrency * size)
        renderer = LanguageRenderers(renderers)
    else:

        def sandbox(path: Path):
            return ServiceRenderer(
                cli=args.sandbox_cli,
                worker=path,
                runtime_uri=args.sandbox_runtime_uri,
                runtime_sha256=args.sandbox_runtime_sha256,
                python_runtime_uri=args.sandbox_python_runtime_uri,
                python_runtime_sha256=args.sandbox_python_runtime_sha256,
                timeout=30,
            )

        renderer = sandbox(worker)
        if getattr(module, "WORKERS", None):
            renderer = WorkerRenderers(
                renderer,
                {label: sandbox(Path(path)) for label, path in module.WORKERS.items()},
            )
    counts = [
        len(module.programs(case, completion))
        for case, completion in zip(cases, completions)
    ]
    jobs = [
        (index, number, language, payload)
        for index, (case, completion) in enumerate(zip(cases, completions))
        for number, (language, payload) in enumerate(module.programs(case, completion))
    ]
    infra_failures: list = []
    phase("generated", programs=len(jobs))
    results = execute(renderer, jobs, concurrency, infra_failures)
    phase("rendered", programs=len(jobs))
    outcomes = [
        [results[index, number] for number in range(counts[index])]
        for index in range(len(cases))
    ]
    for index, outcome in enumerate(outcomes):
        for number, (image, _) in enumerate(outcome):
            if image is not None:
                image.save(out / "renders" / f"{index:05d}_{number}.png")
    if hasattr(module, "prescore"):
        cases = module.prescore(cases, completions, outcomes)
    if getattr(module, "SCORE_IN_PROCESSES", False):
        with ProcessPoolExecutor() as pool:
            rows = list(pool.map(module.score, cases, completions, outcomes))
    else:
        rows = list(map(module.score, cases, completions, outcomes))
    phase("scored", rows=len(rows))
    (out / "scores.jsonl").write_bytes(b"".join(canonical(row) for row in rows))
    metrics = {
        **record,
        **module.aggregate(rows),
        **({"sandbox_infrastructure_failures": infra_failures} if infra_failures else {}),
    }
    (out / "metrics.json").write_bytes(canonical(metrics))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)  # cases skipped first
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--chat-template-kwargs", default="")
    parser.add_argument(
        "--sampling", choices=("benchmark", "model"), default="benchmark"
    )
    parser.add_argument("--sandbox-cli", type=Path, required=True)
    parser.add_argument("--render-worker", type=Path, required=True)
    parser.add_argument("--sandbox-runtime-uri", required=True)
    parser.add_argument("--sandbox-runtime-sha256", required=True)
    parser.add_argument("--sandbox-python-runtime-uri", required=True)
    parser.add_argument("--sandbox-python-runtime-sha256", required=True)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--generate-only", action="store_true")
    stage.add_argument("--generations", type=Path, help="a --generate-only output")
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("fresh evaluation output directory required")
    print(json.dumps(evaluate(args), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
