"""UniSVG ISVGEN (image to SVG, 1,000 test rows), scored by the official evaluation.py.

The scorer is not redistributed: set TRICODER_UNISVG_EVALUATOR to a checkout of
github.com/Ryanlijinke/unisvg.github.io at 9117dc28. That script runs its whole
pipeline at import, so only its `evaluate_images` (:35-68) and `fix_svg`
(:114-138) definitions are executed, with the models below as their globals.

Data: lili24/UniSVG@0f702efb. infer.py:42-48 sends one user turn: the reference
PNG, then the row's q_text verbatim (its literal "<image>" included).
evaluation.py:291-301 takes the first <svg>...</svg>, else repairs a truncated
one (fix_svg), else a blank SVG; :106 renders it with cairosvg at 336x336 on
white, which is the shared sandbox worker's svg path (pixel-identical to the
official url= call). evaluate_images compares it with the provided PNG (:286),
not a ground-truth render: skimage SSIM, LPIPS-alex on CPU and the cosine of
CLIP ViT-L/14-336 image embeddings (PSNR is computed and dropped).
:483-487 Score = 0.2 SSIM + 0.2 (1 - LPIPS) + 0.6 CLIP = 0.4 Low-L + 0.6 High-L.

Failures: evaluation.py skips a failed render (:314-315; any other exception
or the 60 s alarm, :398-405), so the primary metrics average rendered rows
only. A ValueError inside the metrics scores SSIM 0, LPIPS 1, CLIP 0
(:325-327). The `strict_` metrics keep failed renders in the denominator at
those values instead.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path

NAME = "unisvg"
# infer.py:66 caps generation at 8192 new tokens; its beam search is not used.
SAMPLING = {"max_tokens": 8192, "temperature": 0.0}
TEST = "UniSVG/test.json"
PNGS = "UniSVG/png.zip"  # members png/<image_path>: the official input_folder
# openai/clip-vit-large-patch14-336 at ce19dc912ca5cd21c8a653c79e251e808ccabcd1.
CLIP = "models/clip-vit-large-patch14-336"
CLIP_FILES = (
    "config.json",
    "merges.txt",
    "preprocessor_config.json",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
# A torch hub directory: lpips ships its linear layers, torchvision's AlexNet
# backbone (download.pytorch.org/models/alexnet-owt-7be5be79.pth) is staged.
LPIPS = "models/lpips"
ALEXNET = "checkpoints/alexnet-owt-7be5be79.pth"
BLANK = '<svg xmlns="http://www.w3.org/2000/svg" width="336" height="336"></svg>'
SVG = re.compile(r"<svg[^>]*>(.*?)</svg>", re.DOTALL)
PARTIAL = re.compile(r"<svg[^>]*>.*", re.DOTALL)
EVALUATOR = "TRICODER_UNISVG_EVALUATOR"
EVALUATOR_REV = "9117dc28aa83123c6f50fc98aacabdd8772fc912"
EVALUATOR_SHA256 = "e9225b03c8f39373dcc859cdff6ee4ed1601a317b5b68fb87c305cd31df0bd2c"
UPSTREAM = ("evaluate_images", "fix_svg")
STATE: dict = {}


def cases(root: Path) -> list[dict]:
    rows = json.loads((root / TEST).read_bytes())
    with zipfile.ZipFile(root / PNGS) as archive:
        return [
            {
                "id": row["image_path"],
                "text": row["q_text"],
                "image": archive.read("png/" + row["image_path"]),
            }
            for row in rows
            if row["type"] == "ISVGEN"
        ]


def prompt(case: dict) -> dict:
    return {"system": None, "text": case["text"], "image": case["image"]}


def upstream() -> dict:
    """The official evaluate_images and fix_svg, executed from the user's checkout."""
    if "upstream" not in STATE:
        checkout = os.environ.get(EVALUATOR, "")
        path = Path(checkout) / "evaluation.py"
        if not checkout or not path.is_file():
            raise FileNotFoundError(
                f"{EVALUATOR} must point to a checkout of "
                f"https://github.com/Ryanlijinke/unisvg.github.io at {EVALUATOR_REV} "
                f"(no evaluation.py at {path})"
            )
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != EVALUATOR_SHA256:
            raise RuntimeError(f"{path} differs from unisvg.github.io@{EVALUATOR_REV}")
        tree = ast.parse(data.decode("utf-8"), str(path))
        found = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in UPSTREAM
        ]
        namespace = {"re": re}
        exec(compile(ast.Module(found, type_ignores=[]), str(path), "exec"), namespace)
        STATE["upstream"] = namespace
    return STATE["upstream"]


def svg_of(completion: str) -> str:
    match = SVG.search(completion)
    if match:
        return match.group(0)
    match = PARTIAL.search(completion)
    return upstream()["fix_svg"](match.group(0)) if match else BLANK


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    return [("svg", svg_of(completion))]


def prepare(root: Path) -> None:
    """Fail before generation unless the scorer and its offline models exist."""
    import lpips  # noqa: F401
    import skimage.metrics  # noqa: F401
    import transformers  # noqa: F401

    for path in [root / CLIP / name for name in CLIP_FILES] + [root / LPIPS / ALEXNET]:
        if not path.is_file():
            raise FileNotFoundError(f"UniSVG metric model file missing: {path}")
    upstream()
    STATE["root"] = root


def models() -> dict:
    """Loaded at a process's first score, after generation: LPIPS on CPU
    (evaluation.py:23), CLIP float32 on CUDA when present (:26-29). CUDA only in
    the evaluation process itself: a (forked) scorer pool worker uses one CPU
    thread, never CUDA."""
    if STATE.get("pid") != os.getpid():  # inherited models are never reused
        import multiprocessing

        import lpips
        import numpy as np
        import torch
        from PIL import Image
        from skimage.metrics import structural_similarity
        from transformers import CLIPModel, CLIPProcessor

        clip = str(STATE["root"] / CLIP)
        torch.hub.set_dir(str(STATE["root"] / LPIPS))
        worker = multiprocessing.parent_process() is not None
        if worker:
            torch.set_num_threads(1)
        cuda = not worker and torch.cuda.is_available()
        STATE["device"] = "cuda" if cuda else "cpu"
        STATE["lpips"] = lpips.LPIPS(net="alex")
        STATE["clip"] = CLIPModel.from_pretrained(clip).to(STATE["device"])
        STATE["processor"] = CLIPProcessor.from_pretrained(clip, use_fast=False)
        STATE["pid"] = os.getpid()
        upstream().update(  # evaluation.py:4-9, 23-29: the globals evaluate_images reads
            Image=Image,
            np=np,
            ssim=structural_similarity,
            lpips=lpips,
            torch=torch,
            device=STATE["device"],
            lpips_model=STATE["lpips"],
            clip_model=STATE["clip"],
            clip_processor=STATE["processor"],
        )
    return STATE


def similarity(reference: bytes, generated) -> tuple[float, float, float]:
    """(SSIM, LPIPS, CLIP) from the official evaluate_images (PNG bytes, PIL image)."""
    models()
    rendered = io.BytesIO()
    generated.save(rendered, format="PNG")  # lossless: the RGB render it reopens
    rendered.seek(0)
    ssim, _, distance, clip = upstream()["evaluate_images"](io.BytesIO(reference), rendered)
    return float(ssim), float(distance), float(clip)


def score(case: dict, completion: str, results: list) -> dict:
    image, _ = results[0]
    row = {"id": case["id"], "rendered": image is not None}
    row.update(ssim=None, lpips=None, clip=None)
    if image is not None:
        models()  # a load error stops the run, never a 0/1/0 score
        try:
            row["ssim"], row["lpips"], row["clip"] = similarity(case["image"], image)
        except ValueError:  # evaluation.py:325-327
            row["ssim"], row["lpips"], row["clip"] = 0.0, 1.0, 0.0
    return row


def summary(rows: list[dict], count: int) -> dict:
    """Percent means over `count` rows; rows not in `rows` add SSIM 0, LPIPS 1, CLIP 0."""
    if not count:
        keys = ("ssim", "lpips", "clip", "low_level", "high_level", "score")
        return dict.fromkeys(keys, 0.0)
    ssim = sum(row["ssim"] for row in rows) / count
    lpips = (sum(row["lpips"] for row in rows) + count - len(rows)) / count
    clip = sum(row["clip"] for row in rows) / count
    values = {
        "ssim": ssim,
        "lpips": lpips,
        "clip": clip,
        "low_level": (ssim + 1 - lpips) / 2,
        "high_level": clip,
        "score": ssim * 0.2 + (1 - lpips) * 0.2 + clip * 0.6,
    }
    return {key: 100 * value for key, value in values.items()}


def aggregate(rows: list[dict]) -> dict:
    rendered = [row for row in rows if row["rendered"]]
    strict = summary(rendered, len(rows))
    return {
        "rows": len(rows),
        "rendered": len(rendered),
        "render_rate": 100 * len(rendered) / len(rows) if rows else 0.0,
        **summary(rendered, len(rendered)),  # official: failed renders skipped
        **{"strict_" + key: value for key, value in strict.items()},
    }
