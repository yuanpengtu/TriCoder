"""2D candidate pool for the structure-term SNR test: not an evaluation.

Eight samples per RL problem from SFT-orig at the main run's rollout settings, each scored
twice:
- as the RL reward scores it (tricoder.rewards.reward.compute_score):
  the prompt's language, its last fenced program, rendered by the shared render
  worker (this core's default, as in RL), DINOv2 against the problem image,
  0.1 format + 0.9 visual;
- by the benchmark's official metric, the problem's reference as ground truth:
  ChemDraw Tanimoto of the program's SMILES literal; ChartMimic's traced
  low-level F1s and Design2Code's visual score in their own sandbox workers.
ChartMimic and ChemDraw candidates also run once more in a capture worker,
the shared render worker with structure_terms' capture around the program
(captured figure data or drawn SMILES in its report), and sample 0 of the
first REPEATS problems runs it twice for the training lane's reproducibility check;
each chart problem's reference program runs there once too (with sample 0);
Design2Code's visible text and ChemDraw's reference SMILES are static. Programs (generations.jsonl), renders
and captures are uploaded with the scores, so the SNR test runs offline. A
program can overwrite its own capture report (it owns /job); fine for a
calibration pool, not for a reward.

Data (data pipeline, 2026-10-26): DATA/{chemdraw,chart2code,web2html}.parquet,
256 decontaminated RL-corpus rows each with the RL shards' columns (problem,
answer: the fenced reference, images), and DATA/images.tar (images/<path>).
The job runner picks the task from the benchmark (pool2dchemdraw, pool2dchart,
pool2dweb) through VINCICODER_POOL2D.
"""

from __future__ import annotations

import collections
import hashlib
import io
import math
import os
import statistics
import tarfile
from pathlib import Path

import tricoder.eval.chartmimic as chartmimic
import tricoder.eval.chemdraw as chemdraw
import tricoder.eval.design2code as design2code
from tricoder.rewards.reward import (
    _validate_image,
    cal_format_reward,
    DinoV2Scorer,
    extract_code,
    extract_code_names,
)
from tricoder.data.rlpool import kendall

TASK = os.environ.get("VINCICODER_POOL2D", "chemdraw")
# task: (parquet, reference fence, official per-candidate metrics)
TASKS = {
    "chemdraw": ("chemdraw.parquet", "python", ("tanimoto",)),
    "chart": (
        "chart2code.parquet",
        "python",
        ("low_level", "text", "layout", "chart_type", "color"),
    ),
    "web": (
        "web2html.parquet",
        "html",
        ("overall", "block", "text", "position", "color", "clip"),
    ),
}
PARQUET, FENCE, OFFICIAL = TASKS[TASK]
NAME = "pool2d" + TASK
DATA = "pool2d"
SAMPLES = 8
# the main run's rollout: temperature 0.7, untruncated,
# configs/grpo_virl_8b.yaml's 10,240 response tokens; one seed per sample.
SAMPLING = {"max_tokens": 10240, "temperature": 0.7, "top_p": 1.0, "top_k": -1}
# configs/grpo_virl_8b.yaml data.min_pixels / data.max_pixels.
MIN_PIXELS, MAX_PIXELS = 262144, 4194304
DINO = "models/dinov2-large"
# The official programs run in the benchmark's worker; the reward render in the
# core's default (shared render) worker.
OFFICIAL_MODULES = {"chart": chartmimic, "web": design2code}
WORKERS = (
    {"official": OFFICIAL_MODULES[TASK].WORKER} if TASK in OFFICIAL_MODULES else {}
)
# structure_terms' capture per task; prepare() adds the "capture" worker.
CAPTURES = {"chart": "capture_figures", "chemdraw": "capture_molecules"}
REPEATS = 100
RUN = '        runpy.run_path("program.py", run_name="__main__")\n'
SCORE_IN_PROCESSES = True  # DINOv2 runs first, in prescore()
STATE: dict = {}


def prepare(root: Path) -> None:
    marker = root / DATA / "images.tar.unpacked"
    if not marker.exists():
        with tarfile.open(root / DATA / "images.tar") as source:
            source.extractall(root / DATA, filter="data")
        marker.touch()
    if not (root / DINO / "model.safetensors").is_file():
        raise FileNotFoundError("RL reward DINOv2 weights missing")
    if TASK in OFFICIAL_MODULES:  # their scorer checks; Design2Code loads CLIP
        OFFICIAL_MODULES[TASK].prepare(root)
    if TASK in CAPTURES:
        WORKERS["capture"] = capture_worker(root / DATA / "capture_worker.py")
    STATE["root"] = root


def capture_worker(path: Path) -> Path:
    """structure_terms.py, then the shared render worker with the capture
    around its program run: the same code rewrites and limits as the reward
    render, plus result.json {"captured": ...} (also after a failure)."""
    import tricoder.rewards.structure_terms as terms

    worker = (Path(__file__).resolve().parents[1] / "sandbox" / "render_worker.py").read_text()
    if worker.count(RUN) != 1:
        raise ValueError("the render worker's program run moved")
    capture = (
        "        import json\n\n"
        f"        with {CAPTURES[TASK]}() as captured:\n"
        "            try:\n"
        "        " + RUN + "            finally:\n"
        '                Path("result.json").write_text(\n'
        '                    json.dumps({"captured": captured})\n'
        "                )\n"
    )
    path.write_text(
        Path(terms.__file__).read_text() + "\n" + worker.replace(RUN, capture)
    )
    return path


def reference_of(answer: str) -> str:
    _, blocks = extract_code(FENCE, answer)
    if len(blocks) != 1:
        raise ValueError(f"a {TASK} answer needs exactly one ```{FENCE} block")
    return blocks[0]


def cases(root: Path) -> list[dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(root / DATA / PARQUET, columns=["problem", "answer", "images"])
    cases = []
    for index, row in enumerate(rows.to_pylist()):
        if row["problem"].count("<image>") != 1 or len(row["images"]) != 1:
            raise ValueError(f"{TASK} row {index} needs one image")
        reference = reference_of(row["answer"])
        for sample in range(SAMPLES):
            cases.append(
                {
                    "id": f"{index}#{sample}",
                    "problem_id": index,
                    "sample": sample,
                    "problem": row["problem"].strip(),
                    "reference": reference,
                    "image_path": str(root / DATA / "images" / row["images"][0]),
                }
            )
    return cases


def model_png(path: str) -> bytes:
    """The picture the RL rollout feeds the model: EasyR1's process_image
    (third_party/VinciCoder/verl/utils/dataset.py) at the RL bounds, as PNG."""
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        for bound, applies in (
            (MAX_PIXELS, lambda pixels: pixels > MAX_PIXELS),
            (MIN_PIXELS, lambda pixels: pixels < MIN_PIXELS),
        ):
            if applies(image.width * image.height):
                factor = math.sqrt(bound / (image.width * image.height))
                image = image.resize(
                    (int(image.width * factor), int(image.height * factor))
                )
        if image.mode != "RGB":
            image = image.convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def prompt(case: dict) -> dict:
    """EasyR1's: the trimmed problem (format prompt vision.jinja) with its
    picture in place of <image>, one seed per sample."""
    before, _, after = case["problem"].partition("<image>")
    parts = [
        ("text", before),
        ("image", model_png(case["image_path"])),
        ("text", after),
    ]
    seed = int(hashlib.sha256(f"{NAME}:{case['id']}".encode()).hexdigest()[:8], 16)
    return {"parts": [part for part in parts if part[1]], "seed": seed}


def reward_codes(case: dict, completion: str) -> tuple[str, list[str]]:
    """compute_score's 2D route: the prompt's first language, its fenced blocks."""
    language = extract_code_names(case["problem"])[0]
    language = "latex" if language == "tikz" else language
    return language, extract_code(language, completion)[1]


def chartmimic_reference(code: str, name: str) -> str:
    """The reference ending in the savefig ChartMimic's ground truths end in: its
    text evaluator logs what the PDF backend draws, and the corpus answers end in
    plt.show() (all 256, 12 then plt.clf()), which logged no text, so every
    candidate scored Text 0 (pool of 2026-10-27)."""
    if "plt.savefig(" in code:
        return code
    end = code.rfind("plt.show()")
    code = code[:end] if end != -1 else code
    return code.rstrip() + f'\nplt.savefig("{name}.pdf", bbox_inches="tight")\n'


def official_case(case: dict) -> dict:
    if TASK == "chart":
        # ChartMimic's color recall differs for box plots, which it recognizes
        # by the ground truth's file name (box_*.py).
        box = "boxplot(" in case["reference"]
        name = f"{'box' if box else 'chart'}_{case['problem_id']}_{case['sample']}"
        return {
            "id": name,
            "split": "600",
            "index": case["problem_id"],
            "code": chartmimic_reference(case["reference"], name),
        }
    if "rick" not in STATE:
        STATE["rick"] = (STATE["root"] / design2code.RICK).read_bytes()
    return {
        "id": case["id"],
        "html": case["reference"],
        "rick": STATE["rick"],
        "clip": str(STATE["root"] / design2code.CLIP),
    }


def repeated(case: dict) -> bool:
    return case["sample"] == 0 and case["problem_id"] < REPEATS


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    """The reward render first ("none" when it has no program), the official
    programs under the "official:" worker label, then the capture runs."""
    language, codes = reward_codes(case, completion)
    jobs = [(language, codes[-1]) if codes else ("none", "")]
    if TASK in OFFICIAL_MODULES:
        jobs += [
            ("official:" + kind, payload)
            for kind, payload in OFFICIAL_MODULES[TASK].programs(
                official_case(case), completion
            )
        ]
    if TASK in CAPTURES:
        capture = ("capture:" + language, codes[-1]) if codes else ("none", "")
        jobs += [capture] * (2 if repeated(case) else 1)
    if TASK == "chart" and case["sample"] == 0:
        jobs.append(("capture:python", case["reference"]))
    return jobs


def prescore(cases: list[dict], completions: list[str], outcomes: list) -> list:
    """The reward's visual term on the GPU, in input order: compute_score's
    image checks, then DINOv2 against the problem image (0 when unrendered)."""
    from PIL import Image

    if "scorer" not in STATE:
        STATE["scorer"] = DinoV2Scorer(model_path=STATE["root"] / DINO, device="cuda:0")
    scored = []
    for case, outcome in zip(cases, outcomes):
        image, visual = outcome[0][0], 0.0
        with Image.open(case["image_path"]) as source:
            source.load()
            reference = source.convert("RGB")
        try:
            _validate_image(reference)
            _validate_image(image)
        except Exception:
            image = None
        if image is not None:
            visual = float(STATE["scorer"]([reference], [image])[0])
        scored.append({**case, "visual": visual})
    return scored


def score(case: dict, completion: str, results: list) -> dict:
    _, codes = reward_codes(case, completion)
    row = {
        "problem_id": case["problem_id"],
        "sample": case["sample"],
        "format": cal_format_reward(codes),
        "executed": float(case["visual"] != 0),
        "visual": case["visual"],
    }
    row["overall"] = 0.1 * row["format"] + 0.9 * row["visual"]
    if TASK == "chemdraw":
        predicted = chemdraw.smiles_of(completion)
        similarity = chemdraw.tanimoto(predicted, chemdraw.smiles_of(case["reference"]))
        official = {
            "smiles": predicted,
            "smiles_valid": similarity is not None,
            "tanimoto": similarity or 0.0,
        }
    else:
        # A reference that fails in sandbox drops its samples instead of the run
        # (the benchmark's own references are verified; RL-corpus ones are not).
        try:
            if TASK == "web" and results[-1][0] is None:
                raise RuntimeError("Design2Code reference got no screenshot")
            official = OFFICIAL_MODULES[TASK].score(
                official_case(case), completion, results[1:3]
            )
            official.pop("metrics", None)
        except RuntimeError as error:
            official = {"reference_failed": str(error)[:300]}
    row["official"] = official
    if TASK in CAPTURES:
        first = 3 if TASK in OFFICIAL_MODULES else 1
        captures = [(report or {}).get("captured") for _, report in results[first:]]
        runs = 2 if repeated(case) else 1
        row["captured"] = captures[:runs]
        if captures[runs:]:
            row["captured_reference"] = captures[runs]
    return row


def mean(values) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def aggregate(rows: list[dict]) -> dict:
    """Per-problem spread, and how the reward ranks a problem's samples
    against the official metrics: Goodman-Kruskal gamma over untied pairs of
    all samples, averaged over problems. Not the pre-registered
    statistic (Kendall tau-b over executed samples, median over problems)."""
    scored = [row for row in rows if "reference_failed" not in row["official"]]
    problems = collections.defaultdict(list)
    for row in scored:
        problems[row["problem_id"]].append(row)
    gammas = {(term, key): [] for term in ("visual", "overall") for key in OFFICIAL}
    for group in problems.values():
        for term, key in gammas:
            gamma = kendall(
                [r[term] for r in group], [r["official"][key] for r in group]
            )
            if gamma is not None:
                gammas[term, key].append(gamma)
    primary = OFFICIAL[0]
    return {
        "problems": len(problems),
        "samples": len(rows),
        "reference_failed": len(rows) - len(scored),
        "format_rate": mean(r["format"] for r in rows),
        "exec_rate": mean(r["executed"] for r in rows),
        "mean_overall": mean(r["overall"] for r in rows),
        "official_means": {
            key: mean(r["official"][key] for r in scored) for key in OFFICIAL
        },
        "problems_official_spread": sum(
            len({r["official"][primary] for r in group}) > 1
            for group in problems.values()
        ),
        "reward_gamma": {
            f"{term}_vs_{key}": {"problems": len(values), "gamma": mean(values)}
            for (term, key), values in gammas.items()
        },
    }
