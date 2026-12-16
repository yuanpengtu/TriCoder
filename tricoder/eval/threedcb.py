"""3DCodeBench single-shot text-to-3D / image-to-3D on one 4-GPU node.

Official protocol (gaoypeng/3dcodebench@42c7780e core/runner.py, inputs.py):
the task's system prompt; text-to-3D sends `prompt_description.txt`,
image-to-3D the fixed instruction plus the four reference views; temperature
0.7, 16,384 output tokens, and up to three resamples while the fence-stripped
response fails `ast.parse`. Programs run only in sandbox with the official Blender
tools (blender_sandbox); the official metric scripts then score the official
results tree: executability, SigLIP-2 (and DINOv3 when given) view
similarity, Chamfer, and Uni3D 3D-3D cosine (`--no-clip`).

Reference views/GLBs come from our sandbox reference run; cases whose reference
did not render are listed and scored only for executability.

`--validation-manifest` scores our frozen validation split the same way
(validation_inputs): row-evidence views are the references and there are no
reference meshes, so only executability and view similarity are scored.
`--oracle` executes the target programs instead of generating, a pipeline
check whose view similarity should be ~1.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tarfile
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]

from tricoder.eval.threedcb_sandbox import run_one  # noqa: E402
from tricoder.sandbox import blender as blender_sandbox  # noqa: E402
from tricoder.sandbox.errors import RenderInfrastructureError  # noqa: E402
from tricoder.eval.run_eval import engine_options, generate  # noqa: E402

VIEWS = blender_sandbox.VIEWS
# sandbox INFRA_ERROR cases one eval tolerates (count as failures) before failing
# closed: max(4, 2%). A few are the model's own heavy programs, deterministic
# under seeded sampling (columnar cacti with spikes: 2-3 cases in some seeds),
# so the 2D evals' max(1, 0.5%) killed valid runs; an outage (every case
# failing) still fails. Both rules gave the same conclusions.
MAX_INFRA = (4, 0.02)
# A program sandbox cuts off at its 600 s receive timeout (RECV_TIMEOUT)
# is the program's failure, not an infrastructure error: the official render cap
# is 240 s, so it fails under the official rules anyway. More than this share of
# such timeouts in one eval is still treated as a sandbox outage.
TIMEOUT_OUTAGE = 0.1
SAMPLING = {"temperature": 0.7, "max_tokens": 16384}
PARSE_RETRIES = 3
# Sensitivity only (`--sampling`, not the official protocol): stage-2 RL decides
# its 3D rollout temperature from how often single samples run (no resamples).
SAMPLINGS = {
    "official": (SAMPLING, PARSE_RETRIES),
    "rl": ({**SAMPLING, "temperature": 1.0, "top_p": 1.0}, 0),
    "fcb": ({**SAMPLING, "temperature": 0.7, "top_p": 0.8, "top_k": 20}, 0),
}
# Proportion probe: can the model
# state the input's proportions? Same system prompt and views, this user text,
# greedy; nothing runs in sandbox or is scored here (parsed offline).
DIMS_PROBE_TEXT = (
    "Do not write the script. Reply with exactly one line of Python giving the "
    "overall bounding-box size of the object shown in the following reference "
    "image(s), scaled so the largest of the three is 1.0: "
    "W, D, H = <width>, <depth>, <height> (H is the vertical extent). "
    "Treat all images as views of the SAME object."
)
DIMS_SAMPLING = {"temperature": 0.0, "max_tokens": 256}
# Without a prefix, SFT-orig and TriCoder ignored the text and wrote scripts (98/98). The reply
# now starts with this forced prefix, and the model writes the numbers.
DIMS_PREFIX = "W, D, H = "


def official(evaluator: Path):
    """The official input helpers (IMAGE_TASK_USER_TEXT, strip_code_fence)."""
    sys.path.insert(0, str(evaluator))
    from core import inputs

    return inputs


def data_root(
    benchmark: Path, references: Path, out: Path, require_glb: bool = True
) -> tuple[list, list, list]:
    """Official `data/<case>/` layout: (scorable, reference_missing, off_sandbox).

    off_sandbox: references that needed more than the 2 GB sandbox VM and were rendered
    on the host (`runner` local); generated programs there are sandbox-infeasible.
    """
    scorable, missing, off_sandbox = [], [], []
    for case in sorted(d.name for d in benchmark.iterdir() if d.is_dir()):
        target = out / case
        (target / "images").mkdir(parents=True)
        shutil.copyfile(
            benchmark / case / "prompt_description.txt",
            target / "prompt_description.txt",
        )
        source = references / case
        log = json.loads((source / "renders/render_log.json").read_text())
        glb = source / "glb" / f"{case}.glb"
        if log.get("status") != "OK" or (require_glb and not glb.is_file()):
            missing.append(case)
            continue
        for view in VIEWS:
            shutil.copyfile(source / "renders" / view, target / "images" / view)
        if require_glb:
            (target / "glb").mkdir()
            shutil.copyfile(glb, target / "glb" / f"{case}.glb")
        scorable.append(case)
        stats = source / "sandbox.json"
        if stats.is_file() and json.loads(stats.read_text()).get("runner") == "local":
            off_sandbox.append(case)
    return scorable, missing, off_sandbox


def validation_inputs(
    manifest: Path, data: Path, targets: int, out: Path
) -> dict[str, str]:
    """The first `targets` validation targets (manifest sample_id order, a fixed
    random draw across families) in the official layout under `out`:
    benchmark/<case>/prompt_description.txt is the text-to-3D prompt and
    references/<case>/renders/ the image-to-3D record's row-evidence views.
    Returns case -> target program."""
    records: dict[str, dict] = {}
    for line in manifest.open():
        record = json.loads(line)["record"]
        records.setdefault(record["source_record_id"], {})[record["task"]] = record
    order = sorted(records, key=lambda case: records[case]["text_to_3d"]["sample_id"])
    programs = {}
    for case in order[:targets]:
        text, image = records[case]["text_to_3d"], records[case]["image_to_3d"]
        (out / "benchmark" / case).mkdir(parents=True)
        (out / "benchmark" / case / "prompt_description.txt").write_text(
            text["messages"][1]["text"]
        )
        renders = out / "references" / case / "renders"
        renders.mkdir(parents=True)
        for path in image["messages"][1]["image_paths"]:
            shutil.copyfile(data / path, renders / Path(path).name)
        (renders / "render_log.json").write_text('{"status": "OK"}')
        programs[case] = text["target_code"]
    return programs


def requests(task, cases, data, benchmark, evaluator, inputs, prompt_type):
    system = (evaluator / "prompts" / f"{task}_system_prompt.txt").read_text()
    items = []
    for index, case in enumerate(cases):
        if task == "text_to_3d":
            parts = [
                (
                    "text",
                    (benchmark / case / f"prompt_{prompt_type}.txt")
                    .read_text()
                    .strip(),
                )
            ]
        else:
            images = [
                ("image", (data / case / "images" / v).read_bytes()) for v in VIEWS
            ]
            text = (
                DIMS_PROBE_TEXT
                if prompt_type == "dims"
                else inputs.IMAGE_TASK_USER_TEXT
            )
            parts = [("text", text), *images]
        items.append({"index": index, "case": case, "system": system, "parts": parts})
    return items


def generate_programs(args, items, inputs):
    """Official parse retries: resample (new seed) while ast.parse fails.
    Repeat evaluations (--seed-base N) shift every seed by 1000 * N."""
    programs, responses = {}, {item["case"]: [] for item in items}
    pending = items
    base, retries = SAMPLINGS[args.sampling]
    for attempt in range(retries + 1):
        sampling = {**base, "seed": 1000 * args.seed_base + attempt}
        batch = [{**item, "index": i} for i, item in enumerate(pending)]
        completions = generate(
            args.model, batch, sampling, args.gpus, args.scratch, args.chat_kwargs
        )
        retry = []
        for item, text in zip(pending, completions):
            responses[item["case"]].append(text)
            try:
                # strip_code_fence parses too. Besides SyntaxError, compile
                # raises ValueError (null bytes) and RecursionError/MemoryError
                # (degenerate nesting): all unparseable, so resample.
                candidate = inputs.strip_code_fence(text)
                ast.parse(candidate)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                retry.append(item)
                continue
            programs[item["case"]] = candidate
        pending = retry
        if not pending:
            break
    return programs, responses


UNI3D_REVISION = "3d8233b76aa350d72f6213ecd2123c2026b42355"


def offline_hub(args) -> Path:
    """HF cache holding BAAI/Uni3D uni3d-g, which shape_uni3d.py fetches by id."""
    hub = args.scratch / "hf"
    repo = hub / "hub" / "models--BAAI--Uni3D"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(UNI3D_REVISION)
    target = repo / "snapshots" / UNI3D_REVISION / "modelzoo" / "uni3d-g" / "model.pt"
    target.parent.mkdir(parents=True)
    target.symlink_to(args.uni3d_ckpt.resolve())
    return hub


def score(args, label, results, data, subsets: dict, shape: bool = True) -> dict:
    """Official scorers; the instance-scoped ones once per case subset."""
    environment = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if shape:  # Uni3D fetches BAAI/Uni3D by id
        environment["HF_HOME"] = str(offline_hub(args))
        environment["UNI3D_REPO"] = str(args.uni3d_repo)
    common = ["--model", label, "--results-root", str(results)]
    metrics_dir = results / label / "_metrics"

    def run(name, command):
        with (args.scratch / f"{name}.log").open("ab") as log:
            subprocess.run(
                [sys.executable, *command],
                cwd=args.evaluator_root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    run("executability", ["metrics/executability.py", *common])
    collected = {
        "executability": json.loads((metrics_dir / "executability.json").read_text())
    }
    for subset, cases in subsets.items():
        scoped = [*common, "--data-root", str(data), "--instances", *cases]
        run(
            "image_siglip2",
            [
                "metrics/image_similarity.py",
                *scoped,
                "--encoder",
                "siglip2",
                "--encoder-id",
                str(args.siglip2),
            ],
        )
        if args.dinov3:
            run(
                "image_dinov3",
                [
                    "metrics/image_similarity.py",
                    *scoped,
                    "--encoder",
                    "dinov3",
                    "--encoder-id",
                    str(args.dinov3),
                ],
            )
        if shape:
            run("shape_chamfer", ["metrics/shape_chamfer.py", *scoped])
            # Without --overwrite it skips a results dir that already has
            # shape_uni3d.json, i.e. every subset after the first.
            run(
                "shape_uni3d",
                ["metrics/shape_uni3d.py", *scoped, "--no-clip", "--overwrite"],
            )
        collected[subset] = {
            path.stem: json.loads(path.read_text())
            for path in sorted(metrics_dir.glob("*.json"))
            if path.stem != "executability"
        }
        shutil.copytree(metrics_dir, args.scratch / f"metrics_{subset}")
    return collected


def mark_timeouts(rows: list[dict], output_dir: Path) -> None:
    """INFRA_ERROR rows whose sandbox error is the 600 s receive timeout become
    TIMEOUT: a model failure (metrics already score them as MISSING)."""
    for row in rows:
        error = output_dir / row["instance"] / "sandbox_error.txt"
        if row["render"] == "INFRA_ERROR" and error.is_file():
            if "(RECV_TIMEOUT)" in error.read_text():
                row["render"] = row["export"] = "TIMEOUT"


def check_infra(rows: list[dict]) -> None:
    """Fail closed on a sandbox outage (an eval can COMPLETE with every case
    INFRA_ERROR); up to MAX_INFRA such cases count as model failures."""
    infra = [r["instance"] for r in rows if r["render"] == "INFRA_ERROR"]
    if len(infra) > max(MAX_INFRA[0], MAX_INFRA[1] * len(rows)):
        raise RenderInfrastructureError(f"{len(infra)} programs failed in sandbox")
    timeouts = sum(r["render"] == "TIMEOUT" for r in rows)
    if timeouts > TIMEOUT_OUTAGE * len(rows):
        raise RenderInfrastructureError(f"{timeouts} programs timed out in sandbox")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--task", choices=("text_to_3d", "image_to_3d"), required=True)
    parser.add_argument("--benchmark-root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--validation-manifest", type=Path)
    parser.add_argument("--validation-data-root", type=Path)
    # 212 = the official test size per task.
    parser.add_argument("--validation-targets", type=int, default=212)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--sampling", choices=sorted(SAMPLINGS), default="official")
    parser.add_argument(
        "--seed-base",
        type=int,
        default=0,
        help="repeat evaluations: sampling seeds start at 1000 * N (0: the standard one)",
    )
    parser.add_argument("--evaluator-root", type=Path, required=True)
    parser.add_argument("--sandbox-cli", type=Path, required=True)
    parser.add_argument("--siglip2", type=Path, required=True)
    parser.add_argument("--dinov3", type=Path)
    parser.add_argument("--uni3d-repo", type=Path)
    parser.add_argument("--uni3d-ckpt", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=64)
    # text_to_3d: official prompt_description.txt, or its alternative
    # prompt_instruction.txt ("Create the 3D object ... using Python Blender code").
    # image_to_3d: dims = the proportion probe (DIMS_PROBE_TEXT).
    parser.add_argument(
        "--prompt-type",
        choices=("description", "instruction", "dims"),
        default="description",
    )
    parser.add_argument(
        "--chat-template-kwargs", help='JSON, e.g. {"enable_thinking": false}'
    )
    args = parser.parse_args()
    validation = args.validation_manifest is not None
    if args.oracle and not validation:
        parser.error("--oracle needs --validation-manifest")
    if args.prompt_type == "dims" and (args.task != "image_to_3d" or args.oracle):
        parser.error("--prompt-type dims probes image_to_3d generation only")
    official_inputs = (args.benchmark_root, args.reference_root, args.uni3d_repo)
    if not validation and None in (*official_inputs, args.uni3d_ckpt):
        parser.error("the official test needs its benchmark, references and Uni3D")
    args.chat_kwargs = json.loads(args.chat_template_kwargs or "null")
    args.output_dir.mkdir(parents=True)
    # Only metrics, responses and one results.tar are uploaded; the rest
    # (reference copies, HF cache, shards, the results tree) stays scratch.
    args.scratch = args.output_dir.parent / (args.output_dir.name + "_scratch")
    args.scratch.mkdir()
    inputs = official(args.evaluator_root)
    if validation:
        targets = validation_inputs(
            args.validation_manifest,
            args.validation_data_root,
            args.validation_targets,
            args.scratch / "validation",
        )
        args.benchmark_root = args.scratch / "validation/benchmark"
        args.reference_root = args.scratch / "validation/references"
    data = args.scratch / "data"
    scorable, missing, off_sandbox = data_root(
        args.benchmark_root, args.reference_root, data, require_glb=not validation
    )
    cases = sorted(d.name for d in args.benchmark_root.iterdir() if d.is_dir())
    # Image-to-3D needs the reference views as input; text-to-3D runs every case.
    cases = scorable if args.task == "image_to_3d" else cases
    if args.prompt_type == "dims":
        items = requests(
            args.task,
            cases,
            data,
            args.benchmark_root,
            args.evaluator_root,
            inputs,
            "dims",
        )
        items = [{**item, "prefix": DIMS_PREFIX} for item in items]
        texts = generate(
            args.model, items, DIMS_SAMPLING, args.gpus, args.scratch, args.chat_kwargs
        )
        (args.output_dir / "responses.json").write_text(
            json.dumps({case: DIMS_PREFIX + text for case, text in zip(cases, texts)})
        )
        summary = {
            "task": args.task,
            "label": args.label,
            "probe": "dims",
            "probe_text": DIMS_PROBE_TEXT,
            "prefix": DIMS_PREFIX,
            "sampling": DIMS_SAMPLING,
            "chat_template_kwargs": args.chat_kwargs,
            "engine": engine_options(),
            "cases": len(cases),
        }
        (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: summary[k] for k in ("task", "probe", "cases")}))
        return 0
    if args.oracle:
        programs, responses = {case: targets[case] for case in cases}, {}
    else:
        programs, responses = generate_programs(
            args,
            requests(
                args.task,
                cases,
                data,
                args.benchmark_root,
                args.evaluator_root,
                inputs,
                args.prompt_type,
            ),
            inputs,
        )
    results = args.scratch / "results"
    tools = blender_sandbox.load_tools(args.evaluator_root)
    sandbox = types.SimpleNamespace(output_dir=results / args.label, cli=args.sandbox_cli)
    unparsed = sorted(set(cases) - set(programs))
    for case in unparsed:  # no program after every resample: official MISSING
        (sandbox.output_dir / case).mkdir(parents=True)
    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(
            pool.map(
                lambda case: run_one(sandbox, tools, case, programs[case]), sorted(programs)
            )
        )
    mark_timeouts(rows, sandbox.output_dir)
    (args.output_dir / "responses.json").write_text(json.dumps(responses))
    try:
        # Primary: cases whose reference runs in sandbox; all: every scorable case.
        metrics = score(
            args,
            args.label,
            results,
            data,
            (
                {"all": scorable}
                if validation
                else {
                    "sandbox_feasible": [c for c in scorable if c not in off_sandbox],
                    "all": scorable,
                }
            ),
            shape=not validation,
        )
    finally:
        # Kept even when a scorer fails, so rescoring needs no re-execution.
        with tarfile.open(args.output_dir / "results.tar", "w") as archive:
            archive.add(results / args.label, arcname=args.label)
            for log in sorted(args.scratch.glob("*.log")):
                archive.add(log, arcname="logs/" + log.name)
    summary = {
        "task": args.task,
        "label": args.label,
        "sampling": SAMPLINGS[args.sampling][0],
        "parse_retries": SAMPLINGS[args.sampling][1],
        "sampling_preset": args.sampling,
        **({"seed_base": args.seed_base} if args.seed_base else {}),
        "prompt_type": args.prompt_type,
        "validation_targets": args.validation_targets if validation else None,
        "oracle": args.oracle,
        "chat_template_kwargs": args.chat_kwargs,
        "engine": engine_options(),
        "cases": len(cases),
        "unparsed_after_retries": unparsed,
        "reference_missing": missing,
        "scored_similarity_cases": len(scorable),
        "execution": rows,
        "reference_off_sandbox": off_sandbox,
        "metrics": metrics,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
    check_infra(rows)
    print(
        json.dumps(
            {k: summary[k] for k in ("task", "cases", "scored_similarity_cases")}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
