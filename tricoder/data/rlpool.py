"""RL problem pools, R, TikZ and Python (training lane): not an evaluation.

Eight samples per problem from an RL start at the ViRL rollout settings,
rendered and scored as the RL reward scores them (tricoder/rewards/grpo_reward.py
FigCodeBenchRouted): FigCodeBench's worker and per-language archive, DINOv2 visual
similarity to the problem's reference render, 0.1 format + 0.9 visual. The job
runner picks the pool from the benchmark (rlpoolr, rlpooltikz, rlpoolpython)
through VINCICODER_RLPOOL. Its rows serve two uses:
- the pass@8 difficulty filter (as AesCode's): keep problems whose samples
  leave learning signal;
- the R reward calibration: within a problem, does the reward rank samples as
  FigCodeBench's official image metrics do (PSNR, SSIM, CIEDE2000, LPIPS)?
  Those metrics run offline on the uploaded renders (official_metrics): in the
  job they took the scorer's CPU (LPIPS pins torch to one thread) and two runs
  hit the 6 h limit (2026-10-17).

Data (the data pipeline's RL sets) lives in DATA/: problems.jsonl (problem: the
FigCodeBench USER prompt with code_type R or LaTeX and one <image>; answer;
images) and images.tar.
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import os
import statistics
import tarfile
import time
from itertools import combinations
from pathlib import Path

import tricoder.eval.figcodebench as figcodebench
from tricoder.rewards.reward import DinoV2Scorer, extract_code, R_FENCE

POOL = os.environ.get("VINCICODER_RLPOOL", "r")
# pool: (data directory, FigCodeBench worker mode, the RL reward's code blocks)
POOLS = {
    "r": ("rlpool_r", "R", R_FENCE.findall),
    "tikz": ("rlpool_tikz", "latex", lambda text: extract_code("latex", text)[1]),
    "python": ("rlpool_python", "python", lambda text: extract_code("python", text)[1]),
}
DATA, MODE, BLOCKS = POOLS[POOL]
NAME = "rlpool" + POOL
WORKER = figcodebench.WORKER
LANGUAGES = ("R", "latex", "python")
SANDBOX_RUNTIMES = {key: figcodebench.SANDBOX_RUNTIMES[key] for key in LANGUAGES}
SANDBOX_TIMEOUTS = {key: figcodebench.SANDBOX_TIMEOUTS[key] for key in LANGUAGES}
SANDBOX_BATCH = {key: figcodebench.SANDBOX_BATCH[key] for key in LANGUAGES}
SAMPLES = 8
# configs/grpo_virl_8b.yaml rollout: temperature 1, top-p 1, 10,240
# response tokens; each sample carries its own seed (prompt()).
SAMPLING = {"max_tokens": 10240, "temperature": 1.0, "top_p": 1.0}
DINO = "models/dinov2-large"
OFFICIAL = ("psnr", "ssim", "ciede2000", "lpips")
HIGHER_IS_BETTER = {"psnr": True, "ssim": True, "ciede2000": False, "lpips": False}
STATE: dict = {}


def prepare(root: Path) -> None:
    """FigCodeBench's code and LPIPS (calibration metrics), then the problems."""
    figcodebench.prepare(root)
    marker = root / DATA / "images.tar.unpacked"
    if not marker.exists():
        with tarfile.open(root / DATA / "images.tar") as source:
            source.extractall(root / DATA, filter="data")
        marker.touch()
    if not (root / DINO / "model.safetensors").is_file():
        raise FileNotFoundError("RL reward DINOv2 weights missing")
    STATE["root"] = root


def cases(root: Path) -> list[dict]:
    lines = (root / DATA / "problems.jsonl").read_text().splitlines()
    problems = [json.loads(line) for line in lines]
    return [
        {
            "id": f"{problem['id']}#{sample}",
            "problem_id": index,
            "sample": sample,
            "problem": problem["problem"].strip(),
            "image_path": str(root / DATA / problem["images"][0]),
        }
        for index, problem in enumerate(problems)
        for sample in range(SAMPLES)
    ]


def prompt(case: dict) -> dict:
    """EasyR1's: the trimmed problem with its <image> in place."""
    before, _, after = case["problem"].partition("<image>")
    image = figcodebench.input_png(Path(case["image_path"]))  # PNG bytes, as FCB sends
    parts = [("text", before), ("image", image), ("text", after)]
    # One seed per sample, stable across runs and engines (the eval core decodes
    # identical prompts identically otherwise).
    seed = int(hashlib.sha256(case["id"].encode()).hexdigest()[:8], 16)
    return {"parts": [part for part in parts if part[1]], "seed": seed}


def code_of(completion: str) -> str | None:
    """The RL reward's: the last ```r (or ```latex) block, else no program."""
    blocks = BLOCKS(completion)
    return blocks[-1] if blocks else None


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    code = code_of(completion)
    return [(MODE, json.dumps({"mode": MODE, "code": code}))] if code else []


def scorer():
    if "scorer" not in STATE:
        import torch

        if not torch.cuda.is_available():  # DINOv2 on 2400 px renders needs a GPU
            raise RuntimeError("RL pool scoring requires a visible CUDA device")
        STATE["scorer"] = DinoV2Scorer(model_path=STATE["root"] / DINO, device="cuda:0")
        STATE["started"], STATE["scored"] = time.monotonic(), 0
    return STATE["scorer"]


def official_metrics(reference_path: str, image) -> dict:
    """FigCodeBench's image metrics at its 1024 scoring size."""
    from skimage.color import rgb2lab

    metrics = figcodebench.official("image-oriented/image_metrics.py")
    reference = metrics.load_rgb(reference_path, figcodebench.SIZE)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    candidate = metrics.load_rgb(io.BytesIO(buffer.getvalue()), figcodebench.SIZE)
    values = metrics.calculate_metrics(
        reference, rgb2lab(reference), candidate, figcodebench.lpips_calculator()
    )
    return dict(zip(OFFICIAL, (float(value) for value in values)))


def score(case: dict, completion: str, results: list) -> dict:
    from PIL import Image

    row = {
        "problem_id": case["problem_id"],
        "sample": case["sample"],
        "format": float(code_of(completion) is not None),
        "executed": 0.0,
        "visual": 0.0,
    }
    image = results[0][0] if results else None
    if image is not None:
        with Image.open(case["image_path"]) as source:
            reference = source.convert("RGB")
        row["executed"] = 1.0
        row["visual"] = float(scorer()([reference], [image])[0])
        STATE["scored"] += 1
        if STATE["scored"] % 200 == 1:
            elapsed = time.monotonic() - STATE["started"]
            print(
                json.dumps(
                    {"rlpool_scored": STATE["scored"], "seconds": round(elapsed)}
                ),
                flush=True,
            )
    row["overall"] = 0.1 * row["format"] + 0.9 * row["visual"]
    return row


def kendall(a: list[float], b: list[float]) -> float | None:
    concordant = discordant = 0
    for i, j in combinations(range(len(a)), 2):
        sign = (a[i] - a[j]) * (b[i] - b[j])
        concordant += sign > 0
        discordant += sign < 0
    total = concordant + discordant
    return (concordant - discordant) / total if total else None


def aggregate(rows: list[dict]) -> dict:
    """Per-problem learning signal, and the within-problem calibration."""
    problems = collections.defaultdict(list)
    for row in rows:
        problems[row["problem_id"]].append(row)
    means = [
        statistics.fmean(r["overall"] for r in group) for group in problems.values()
    ]
    spreads = [
        max(r["overall"] for r in group) - min(r["overall"] for r in group)
        for group in problems.values()
    ]
    signal = sum(spread >= 0.05 for spread in spreads)
    taus = collections.defaultdict(list)
    for group in problems.values():
        rendered = [r for r in group if r["executed"] and "ssim" in r]
        if len(rendered) < 3:
            continue
        for metric in OFFICIAL:
            sign = 1 if HIGHER_IS_BETTER[metric] else -1
            tau = kendall(
                [r["visual"] for r in rendered], [sign * r[metric] for r in rendered]
            )
            if tau is not None:
                taus[metric].append(tau)
        # How the official metrics agree with one another, for reference.
        tau = kendall([r["ssim"] for r in rendered], [-r["lpips"] for r in rendered])
        if tau is not None:
            taus["ssim_vs_lpips"].append(tau)
    return {
        "problems": len(problems),
        "samples": len(rows),
        "format_rate": statistics.fmean(r["format"] for r in rows) if rows else 0.0,
        "exec_rate": statistics.fmean(r["executed"] for r in rows) if rows else 0.0,
        "mean_overall": statistics.fmean(means) if means else 0.0,
        "problems_no_render": sum(
            not any(r["executed"] for r in group) for group in problems.values()
        ),
        "problems_spread_ge_0.05": signal,
        "calibration_mean_kendall": {
            metric: {"problems": len(values), "tau": statistics.fmean(values)}
            for metric, values in taus.items()
        },
    }
