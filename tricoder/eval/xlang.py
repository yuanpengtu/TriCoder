"""Held-out same-image cross-language dev eval (stage 1 of the cross-language
plan, 2026-10-28): does a figure drawn right in one
language help the others?

Each held-out source figure (the data pipeline's bundle, withheld from every
training arm and deduplicated against FigCodeBench) is drawn in Python, R and
TikZ with FigCodeBench's prompt and no auxiliary information, decoded greedily
and rendered by the FigCodeBench worker in sandbox, so these numbers sit beside the
arms' FigCodeBench evals. Match: FigCodeBench's official pixel metrics and the
RL reward's DINOv2 against the source figure (0 when unrendered). Agreement:
DINOv2 between two languages' renders of the same figure, over pairs where
both rendered and, separately, where both renders also match the source
(match >= MATCH); scores.jsonl keeps every value, so any other gate can be
recomputed. Diagnostic only, never a training signal.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import statistics
import tarfile
from pathlib import Path

import tricoder.eval.figcodebench as fcb
from tricoder.rewards.reward import _validate_image, DinoV2Scorer

NAME = "xlang"
SAMPLING = fcb.SAMPLING
WORKER = fcb.WORKER
SANDBOX_RUNTIMES = fcb.SANDBOX_RUNTIMES
SANDBOX_TIMEOUTS = fcb.SANDBOX_TIMEOUTS
SANDBOX_BATCH = fcb.SANDBOX_BATCH
# The view, set by the eval worker. "source": the matplotlib source figures,
# each asked in all three languages in one job, for agreement. "native": each
# figure's own teacher-program render (the data pipeline's heldout_v1_native, same
# image_id), asked only in that program's language, R or TikZ.
VIEW = os.environ.get("VINCICODER_XLANG_VIEW", "source")
NATIVE = {"r": "R", "tikz": "latex"}  # manifest teacher_language -> language
LANGUAGES = {
    name: spec
    for name, spec in fcb.ALL_LANGUAGES.items()
    if VIEW == "source" or name in NATIVE.values()
}
# manifest.json ([{image_id, png, chart_type}]) and images.tar
DATA = {"source": "xlang", "native": "xlangnative"}[VIEW]
DINO = "models/dinov2-large"
MATCH = 0.8  # provisional source-match gate for agreement
SCORE_IN_PROCESSES = True  # DINOv2 runs first, in prescore()
STATE: dict = {}
# The language a program is written in, by its telltale lines (first match):
# a chart drawn in matplotlib's style is often answered in Python whatever the
# prompt asks for, so "language_ok" splits that off from drawing quality.
CODE_LANGUAGE = (
    ("latex", re.compile(r"\\(documentclass|usepackage|begin\{(tikzpicture|axis)\})")),
    ("python", re.compile(r"^\s*(import \w|from [\w.]+ import )|\bplt\.", re.M)),
    ("R", re.compile(r"^\s*library\(|<-|\bggplot\(", re.M)),
)


def prepare(root: Path) -> None:
    """Unpack the held-out figures and FigCodeBench's official metrics code;
    fail before generation unless both scorers' weights exist."""
    for archive in (root / DATA / "images.tar", root / fcb.CODE):
        marker = Path(f"{archive}.unpacked")
        if not marker.exists():
            destination = root / (
                DATA if archive.name == "images.tar" else "FigCodeBench"
            )
            with tarfile.open(archive) as source:
                source.extractall(destination, filter="data")
            marker.touch()
    if not (root / DINO / "model.safetensors").is_file():
        raise FileNotFoundError("RL reward DINOv2 weights missing")
    if not (root / fcb.LPIPS / "checkpoints/alexnet-owt-7be5be79.pth").is_file():
        raise FileNotFoundError("FigCodeBench LPIPS AlexNet backbone missing")
    STATE["root"] = fcb.STATE["root"] = root


def cases(root: Path) -> list[dict]:
    figures = json.loads((root / DATA / "manifest.json").read_text())
    return [
        {
            "id": f"{figure['image_id']}/{language}",
            "image_id": figure["image_id"],
            "language": language,
            "source": NAME,
            "variant": "base",
            "category": figure.get("chart_type") or "unknown",
            "tier": "-",
            "image_path": root / DATA / figure["png"],
        }
        for figure in figures
        for language in LANGUAGES
        if VIEW == "source" or NATIVE[figure["teacher_language"]] == language
    ]


def prompt(case: dict) -> dict:
    """FigCodeBench's template; no figure here ships auxiliary information."""
    code_type = LANGUAGES[case["language"]][0]
    width, height = fcb.png_size(case["image_path"])
    text = fcb.USER.format(
        code_type=code_type, width=width, height=height, **fcb.auxinfo("")
    )
    return {
        "system": fcb.SYSTEM.format(code_type=code_type),
        "parts": [("image", fcb.input_png(case["image_path"])), ("text", text)],
    }


programs = fcb.programs


def prescore(cases: list[dict], completions: list[str], outcomes: list) -> list:
    """DINOv2 match to the source and agreement between languages, in input
    order (the scorer needs the GPU, so it runs here, not in score())."""
    from PIL import Image

    if "scorer" not in STATE:
        STATE["scorer"] = DinoV2Scorer(model_path=STATE["root"] / DINO, device="cuda:0")
    similarity = STATE["scorer"]
    renders = []
    for outcome in outcomes:
        image = outcome[0][0]
        try:
            _validate_image(image)
        except Exception:
            image = None
        renders.append(image)
    scored, sizes = [], []
    for case, image in zip(cases, renders):
        with Image.open(case["image_path"]) as source:
            reference = source.convert("RGB")
        sizes.append(reference.size)
        match = float(similarity([reference], [image])[0]) if image is not None else 0.0
        scored.append({**case, "match": match, "rendered": image is not None})
    by_figure: dict[str, dict[str, int]] = {}
    for index, case in enumerate(scored):
        by_figure.setdefault(case["image_id"], {})[case["language"]] = index
    for indices in by_figure.values():
        for a, b in itertools.combinations(sorted(indices), 2):
            i, j = indices[a], indices[b]
            if renders[i] is None or renders[j] is None:
                continue
            # The scorer resizes its second image to the first: both renders
            # are compared at the source figure's size, as the match is.
            anchor = (
                renders[i].convert("RGB").resize(sizes[i], Image.Resampling.BICUBIC)
            )
            agree = float(similarity([anchor], [renders[j]])[0])
            scored[i].setdefault("agree", {})[b] = agree
            scored[j].setdefault("agree", {})[a] = agree
    return scored


def code_language(code: str) -> str | None:
    return next((name for name, pattern in CODE_LANGUAGE if pattern.search(code)), None)


def score(case: dict, completion: str, results: list) -> dict:
    row = fcb.score(case, completion, results)
    return {
        **row,
        "image_id": case["image_id"],
        "match": case["match"],
        "agree": case.get("agree", {}),
        "language_ok": code_language(row["code"]) == case["language"],
    }


def aggregate(rows: list[dict]) -> dict:
    def by_language(key: str, keep=lambda row: True) -> dict:
        means = {}
        for language in LANGUAGES:
            values = [r[key] for r in rows if r["language"] == language and keep(r)]
            if values:
                means[language] = statistics.fmean(values)
        return means

    by_figure: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_figure.setdefault(row["image_id"], {})[row["language"]] = row
    agreement = {}
    for a, b in itertools.combinations(sorted(LANGUAGES), 2):
        pairs = [
            (f[a], f[b]["match"] >= MATCH and f[a]["match"] >= MATCH)
            for f in by_figure.values()
            if a in f and b in f and b in f[a]["agree"]
        ]
        values = [row["agree"][b] for row, _ in pairs]
        gated = [row["agree"][b] for row, both in pairs if both]
        agreement[f"{a}~{b}"] = {
            "both_rendered": len(values),
            "agree": statistics.fmean(values) if values else None,
            "both_match": len(gated),
            "agree_matched": statistics.fmean(gated) if gated else None,
        }
    return {
        **fcb.aggregate(rows),
        "languages": sorted(LANGUAGES),
        "figures": len(by_figure),
        "match_gate": MATCH,
        "match": by_language("match"),
        "language_ok": by_language("language_ok"),
        "match_given_language": by_language("match", lambda r: r["language_ok"]),
        "agreement": agreement,
    }
