# Portions adapted from FigCodeBench (github.com/zijianchen98/FigCodeBench, rev 89f78161),
# Copyright (c) 2026 Zijian Chen, MIT License. See THIRD_PARTY_LICENSES.md.
"""FigCodeBench (arXiv 2610.10066): reproduce a scientific figure as code.

Data: hf://datasets/CCZZJJ/FigCodeBench@96844b8b, 6,192 image/code/auxinfo
triples (base plus two variant collections, whose sizes differ), and the
official code github.com/zijianchen98/FigCodeBench@89f78161, both mirrored
under figcodebench_20261013. Matlab is skipped: no MATLAB licence.

Prompt: the paper's App. code-generation template (system and user turn, the
figure first). {width} and {height} are the reference image's size in pixels, as the
paper's released generations show (GPT-5.4: "2400x1800 -> 4:3", width = 2400/300;
pixels / 100, used first, turned R answers into ggsave() calls); (a)-(c) come
from the item's _auxinfo.txt (its extra lines split into packages and data loading). Inputs
above 12 MP are scaled down to 12 MP for every model, so image tokens plus
the 16k-token output fit the context. Programs run only in sandbox, as
figure_generation/ runs them (tricoder/eval/figcodebench_worker.py).

Each render is scored with the official metrics/image-oriented functions
(1024x1024 as the paper's tables, AlexNet LPIPS; aggregates as
MetricAccumulator, *_weighted counting failures as 0 dB / SSIM 0 / Delta-E 100
/ LPIPS 1). Code metrics come from the official metrics/code-oriented
functions afterwards (figcodebench_code_metrics.py).
Tiers: configs/figcodebench_difficulty_20261013.json, the paper's heuristic
reimplemented (the dataset ships no tier labels).
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import struct
import sys
import tarfile
import types
from pathlib import Path

NAME = "figcodebench"
WORKER = Path(__file__).with_name("figcodebench_worker.py")
SAMPLING = {"max_tokens": 16384, "temperature": 0.0}
RUNTIMES = "store://tricoder/"
# One sandbox archive per language: Python packages; TeX Live 2026 XeLaTeX with
# the package and font files the reference and the paper's released programs
# open (3,454/3,477 references compile, as with the full distribution); R 4.6.0
# with the reference programs' CRAN packages, Liberation Sans for Helvetica and
# at Arial's macOS path (the references ran on macOS). A sandbox VM unpacks the
# archive into a 1 GB tmpfs of its 2 GB RAM, so the R archive (511 MB unpacked)
# leaves out ImageMagick (R magick, for ggfx: 3 references) and V8. R since
# 2026-10-14 adds what generated programs load and the official script would
# fetch online: Google Fonts for font_add_google(), scatterplot3d, plot3D,
# misc3d, gridGraphics, pracma, R.utils and Tcl 8.6.13's script library (tcltk);
# since 2026-10-15, fontconfig rules mapping sans/serif/mono, Helvetica, Arial
# and Times to Liberation fonts (before, all drew in one monospace font).
SANDBOX_RUNTIMES = {
    "python": (
        RUNTIMES + "sandbox_runtime_x86_figcodebench_python_20261013T1825/runtime.tar.gz",
        "349b63b95db08650771f12546aa8913c23c15f2b112f0a0e0d6fa40ad200e2b0",
    ),
    "latex": (
        RUNTIMES + "sandbox_runtime_x86_figcodebench_latex_20261013T2205/runtime.tar.gz",
        "5f0066e1acf2fb1d755af7c90a94f8ac2f9f0973285bdda2078d682c60382119",
    ),
    "R": (
        RUNTIMES + "sandbox_runtime_x86_figcodebench_r_20261015T0315/runtime.tar.gz",
        "13445d6c3df3c5f709cea866029f165ebf56bff332fd969a4befb2dd66574903",
    ),
}
# figure_generation/: 60 s per Python or R program, 120 s per LaTeX compile
# (then page 1 is rasterized).
SANDBOX_TIMEOUTS = {"python": 60, "latex": 150, "R": 60}
# Programs per sandbox request: the TeX and R archives are downloaded and unpacked
# once per request; each program still runs alone in its own unit.
SANDBOX_BATCH = {"python": 1, "latex": 4, "R": 4}
# code_type as each item's auxinfo [Language Type] names it.
ALL_LANGUAGES = {
    "python": ("Python", ".py"),
    "R": ("R", ".R"),
    "latex": ("LaTeX", ".tex"),
}
# One language per evaluation job (set by the eval worker); Matlab: no licence.
LANGUAGES = {
    name: ALL_LANGUAGES[name]
    for name in os.environ.get("VINCICODER_FIGCODEBENCH_LANGUAGES", "python").split(",")
}
DATA = "FigCodeBench/figcodebench-96844b8b3f67c45fb32370b372bf876b2d1dad96.tar"
CODE = "FigCodeBench/FigCodeBench-89f781612bf4eb9a504e6fc77cd2ed43170d38a2.tar.gz"
TIERS = (
    Path(__file__).resolve().parents[2]
    / "configs/figcodebench_difficulty_20261013.json"
)
LPIPS = "models/lpips"  # torch hub dir with torchvision's AlexNet, as UniSVG
MAX_INPUT_PIXELS = 12 * 2**20
# image_metrics.py --size: the paper's tables use 1024 (its released R outputs
# score exactly as its Table at 1024; the script defaults to 256).
SIZE = 1024
SCORE_IN_PROCESSES = True  # 1024x1024 SSIM/CIEDE2000/LPIPS per figure, on CPU
SYSTEM = (
    "You are an expert developer who specializes in writing {code_type} code "
    "based on a given figure."
)
USER = (
    "I found a very nice figure in a paper, but there is no corresponding source "
    "code available. I need your help to generate the corresponding {code_type} "
    "code that can precisely reproduce the figure based on the image I provide.\n\n"
    "Requirement:\n"
    "1. Ensure figsize=(width: {width}, height: {height}) to match the original "
    "image size.\n"
    "2. Here is some auxiliary information to help you:\n"
    "(a) The additional package dependencies include {packages}.\n"
    "(b) The dataset used in generating figure includes {datasets}.\n"
    "(c) The random seed used in generating this figure is {seed}.\n\n"
    "Now, return only the code, without any additional explanations."
)
SECTION = re.compile(r"^\[([^\]\n]+)\]\s*$", re.M)
DATASET = re.compile(
    r"(?i)load_dataset|\bdata\(|read_csv|read\.csv|readtable|\bload\(|data loading|dataset"
)
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
# MMOS with one self-hosted judge (tricoder/eval/judge.py) in place of the
# paper's three-model jury: the official metrics/MLLM-judge prompts, message
# order and response validation; failed executions score 0.
JUDGE_SAMPLING = {"max_tokens": 4096, "temperature": 0.0}
JUDGE_LONG_SIDE = 2048  # an API judge's "high" detail input (OpenAI: <= 2048 px)
JUDGE_MAX_ASPECT = 100  # Qwen3-VL's processor rejects aspect ratios over 200
STATE: dict = {}


def official(relative: str):
    """A module of the official metrics/ code, imported from the mirror."""
    path = STATE["root"] / "FigCodeBench/FigCodeBench/metrics" / relative
    name = "figcodebench_" + path.stem
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # its dataclasses look themselves up there
        spec.loader.exec_module(module)
    return sys.modules[name]


def prepare(root: Path) -> None:
    """Unpack the mirrored data and official code; fail before generation unless
    the scorer and its offline LPIPS backbone exist."""
    for package in ("lpips", "skimage"):  # imported per scoring process
        if importlib.util.find_spec(package) is None:
            raise ModuleNotFoundError(f"FigCodeBench scorer needs {package}")

    for archive in (DATA, CODE):
        marker = root / (archive + ".unpacked")
        if not marker.exists():
            with tarfile.open(root / archive) as source:
                source.extractall(root / "FigCodeBench", filter="data")
            marker.touch()
    if not (root / LPIPS / "checkpoints/alexnet-owt-7be5be79.pth").is_file():
        raise FileNotFoundError("FigCodeBench LPIPS AlexNet backbone missing")
    STATE["root"] = root


def auxinfo(text: str) -> dict:
    parts = SECTION.split(text)
    sections = {k.strip(): v.strip() for k, v in zip(parts[1::2], parts[2::2])}
    lines = [
        line.strip()
        for line in sections.get("Extra Auxiliary Information", "").splitlines()
        if line.strip() not in ("", "Not applicable", "Not found")
    ]
    datasets = [line for line in lines if DATASET.search(line)]
    packages = [line for line in lines if line not in datasets]
    return {
        "packages": ", ".join(packages) or "Not applicable",
        "datasets": ", ".join(datasets) or "Not applicable",
        "seed": sections.get("Random Seed") or "Not found",
    }


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        return struct.unpack(">II", stream.read(24)[16:24])


def cases(root: Path) -> list[dict]:
    STATE["root"] = root
    tiers = json.loads(TIERS.read_text())["items"]
    data = root / "FigCodeBench/FigCodeBench-data"
    out = []
    for language, (_, suffix) in LANGUAGES.items():
        for source in ("exemplary", "user_generated"):
            for variant in ("base", "variant1", "variant2"):
                images = data / language / source / f"image_{variant}"
                for image in sorted(images.rglob("*.png")):
                    rel = image.relative_to(images)
                    code_dir = data / language / source / f"code_{variant}" / rel.parent
                    code = code_dir / (rel.stem + suffix)
                    aux = code_dir / (rel.stem + "_auxinfo.txt")
                    if not (code.is_file() and aux.is_file()):
                        continue
                    item = f"{language}/{source}/{variant}/{rel.with_suffix('').as_posix()}"
                    out.append(
                        {
                            "id": item,
                            "language": language,
                            "source": source,
                            "variant": variant,
                            "category": (
                                rel.parts[0] if len(rel.parts) > 1 else "Conceptual"
                            ),
                            # dev sets (figcodebenchdev) carry no tier labels
                            "tier": tiers[item]["tier"]
                            if item in tiers
                            else "untiered",
                            "image_path": image,
                            "code_path": code,
                            "aux": aux.read_text(encoding="utf-8", errors="replace"),
                        }
                    )
    return out


def input_png(path: Path) -> bytes:
    """The figure as sent: unchanged, or scaled to MAX_INPUT_PIXELS."""
    width, height = png_size(path)
    if width * height <= MAX_INPUT_PIXELS:
        return path.read_bytes()
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # released figures go up to 146 MP
    scale = (MAX_INPUT_PIXELS / (width * height)) ** 0.5
    with Image.open(path) as image:
        small = image.resize(
            (int(width * scale), int(height * scale)), Image.Resampling.LANCZOS
        )
    buffer = io.BytesIO()
    small.save(buffer, format="PNG")
    return buffer.getvalue()


def prompt(case: dict) -> dict:
    code_type = LANGUAGES[case["language"]][0]
    width, height = png_size(case["image_path"])
    text = USER.format(
        code_type=code_type,
        width=width,
        height=height,
        **auxinfo(case["aux"]),
    )
    return {
        "system": SYSTEM.format(code_type=code_type),
        "parts": [("image", input_png(case["image_path"])), ("text", text)],
    }


def code_of(completion: str) -> str:
    """The first fenced block, else the text without an opening/closing fence
    (what the official read_code strips from saved files)."""
    blocks = FENCE.findall(completion)
    if blocks:
        return blocks[0]
    text = re.sub(r"\A\s*```[^\n]*\n", "", completion)
    return re.sub(r"\n\s*```\s*\Z", "\n", text)


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    request = {"mode": case["language"], "code": code_of(completion)}
    return [(case["language"], json.dumps(request))]


def lpips_calculator():
    """One AlexNet LPIPS per scoring process, on one CPU thread."""
    if STATE.get("pid") != os.getpid():
        import torch

        torch.set_num_threads(1)
        torch.hub.set_dir(str(STATE["root"] / LPIPS))
        metrics = official("image-oriented/image_metrics.py")
        STATE["lpips"] = metrics.make_lpips_calculator()
        STATE["pid"] = os.getpid()
    return STATE["lpips"]


def score(case: dict, completion: str, results: list) -> dict:
    image, report = results[0]
    row = {
        key: case[key]
        for key in ("id", "language", "source", "variant", "category", "tier")
    }
    row.update(executed=image is not None, code=code_of(completion))
    if image is None:  # the renderer hands back the worker's parsed report
        error = report.get("error") if isinstance(report, dict) else None
        row["error"] = str(error if error is not None else report)[-1500:]
        return row
    metrics = official("image-oriented/image_metrics.py")
    from skimage.color import rgb2lab

    reference = metrics.load_rgb(case["image_path"], SIZE)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    candidate = metrics.load_rgb(io.BytesIO(buffer.getvalue()), SIZE)
    values = metrics.calculate_metrics(
        reference, rgb2lab(reference), candidate, lpips_calculator()
    )
    row.update(zip(("psnr", "ssim", "ciede2000", "lpips"), values))
    return row


def official_judge():
    """metrics/MLLM-judge/evaluate_single_mllm_judge.py; its API client and
    progress bar are not used here, so they need not be installed."""
    for name, attribute in (("openai", "OpenAI"), ("tqdm", "tqdm")):
        if importlib.util.find_spec(name) is None and name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            setattr(sys.modules[name], attribute, None)
    return official("MLLM-judge/evaluate_single_mllm_judge.py")


def judge_system() -> str:
    return official_judge().SYSTEM_PROMPT


def judge_image(png: bytes) -> bytes:
    """At most JUDGE_LONG_SIDE; a degenerate strip (a 2048x1 render) padded
    with white to JUDGE_MAX_ASPECT, as the judge's processor rejects more."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(png)) as image:
        width, height = image.size
        scale = min(1.0, JUDGE_LONG_SIDE / max(width, height))
        if scale == 1 and max(width, height) <= JUDGE_MAX_ASPECT * min(width, height):
            return png
        image = image.convert("RGB").resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.LANCZOS,
        )
    side = -(-max(image.size) // JUDGE_MAX_ASPECT)
    if min(image.size) < side:
        canvas = Image.new(
            "RGB", (max(image.width, side), max(image.height, side)), "white"
        )
        canvas.paste(image, (0, 0))
        image = canvas
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def judge_parts(reference_png: bytes, generated_png: bytes) -> list:
    """evaluate_chart_images: reference, then generated figure, then the rubric."""
    return [
        ("text", "Image 1: Reference Image (Ground Truth)"),
        ("image", judge_image(reference_png)),
        ("text", "Image 2: AI-Generated Image"),
        ("image", judge_image(generated_png)),
        ("text", official_judge().USER_PROMPT),
    ]


def judge_score(response: str) -> int | None:
    """final_total_score of a valid response (validate_result), else None."""
    judge = official_judge()
    try:
        result = judge.validate_result(
            json.loads(judge.extract_json_from_response(response))
        )
    except (ValueError, KeyError, TypeError):
        return None
    return result["final_total_score"]


def blank(image) -> bool:
    return False  # the official judge scores every rendered figure


def group_keys(row: dict) -> list[str]:
    language, category, tier = row["language"], row["category"], row["tier"]
    return [
        "all",
        language,
        f"{language}/{category}",
        f"{language}/{tier}",
        f"{language}/{category}/{tier}",
        f"{language}/{row['variant']}",
        f"{language}/{row['source']}",
    ]


def aggregate(rows: list[dict]) -> dict:
    accumulator = official("image-oriented/image_metrics.py").MetricAccumulator
    groups: dict[str, object] = {}
    for row in rows:
        for key in group_keys(row):
            group = groups.setdefault(key, accumulator())
            group.expected += 1
            if row["executed"]:
                group.add((row["psnr"], row["ssim"], row["ciede2000"], row["lpips"]))
    names = ("psnr", "ssim", "ciede2000", "lpips")
    return {
        "rows": len(rows),
        "languages": sorted(LANGUAGES),
        "groups": {
            key: {
                "n": group.expected,
                "exec_rate": group.success_rate,
                **{f"{n}_weighted": getattr(group, f"{n}_weighted") for n in names},
                **{f"{n}_raw": getattr(group, f"{n}_raw") for n in names},
            }
            for key, group in sorted(groups.items())
        },
    }
