"""FigCodeBench difficulty tiers, reimplemented from the paper (arXiv 2610.10066,
Sec. "Difficulty Tiers"): the released dataset carries no tier labels.

D_image averages five figure features (Canny edge density, Sobel orientation
entropy over 18 bins at edge pixels, 8x8x8 CIELAB colour entropy of the
foreground, log(1 + foreground components), foreground occupancy) after the
longer side is resized to 1024 and alpha composited on white; the background
colour is the median CIELAB value of the border, foreground = Delta-E > 5,
then a 3x3 closing and components under 20 px dropped. D_code averages
log(1 + effective tokens), 0.7 log(1 + AST nodes) + 0.3 AST depth and
log(1 + plotting-API calls) (the official metrics/ api_calls) after comments,
blank lines, imports/package loading and long numeric data lines are removed.
Unspecified by the paper and chosen here: Canny thresholds 100/200, CIE76
Delta-E for the mask, each feature min-max scaled over all instances before
the averages are mapped to [0, 100], R's AST from bracket nesting (the
official R parser helper is not released). D = 0.5 D_image + 0.5 D_code;
below the 33rd percentile is Easy, above the 67th Hard, over all instances.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SUFFIX = {"python": ".py", "R": ".R", "latex": ".tex", "Matlab": ".m"}
LOADING = re.compile(
    r"^\s*(import |from \S+ import |library\(|require\(|suppressPackageStartupMessages|"
    r"\\usepackage|\\usetikzlibrary|\\documentclass|\\usepgfplotslibrary|pkg load|addpath)"
)
COMMENT = {"python": "#", "R": "#", "latex": "%", "Matlab": "%"}


def official(repo: Path):
    spec = importlib.util.spec_from_file_location(
        "fcb_official_code_metrics",
        repo / "metrics/code-oriented/compute_code_oriented_metrics.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


def image_features(path: str) -> list[float]:
    import cv2
    from PIL import Image
    from skimage.color import rgb2lab

    with Image.open(path) as image:
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image).convert("RGB")
        scale = 1024 / max(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        rgb = np.asarray(image.resize(size, Image.Resampling.BICUBIC))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200) > 0
    valid = gray.size
    edge_density = edges.sum() / valid
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    angles = (np.degrees(np.arctan2(gy[edges], gx[edges])) % 180.0) // 10.0
    orientation = entropy(np.bincount(angles.astype(int), minlength=18), 18)
    lab = rgb2lab(rgb)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    distance = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    mask = cv2.morphologyEx(
        (distance > 5).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[1:, cv2.CC_STAT_AREA] >= 20
    foreground = np.isin(labels, np.flatnonzero(keep) + 1)
    bins = np.clip(
        ((lab[foreground] - [0, -128, -128]) / [100, 256, 256] * 8).astype(int), 0, 7
    )
    colour = entropy(np.bincount(bins @ [64, 8, 1], minlength=512), 512)
    return [
        float(edge_density),
        orientation,
        colour,
        math.log1p(int(keep.sum())),
        float(foreground.sum() / valid),
    ]


def entropy(counts: np.ndarray, bins: int) -> float:
    total = counts.sum()
    if not total:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log(p)).sum() / math.log(bins))


def effective_code(code: str, language: str) -> str:
    lines = []
    for line in code.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith(COMMENT[language])
            or LOADING.match(line)
        ):
            continue
        if len(re.findall(r"-?\d+(?:\.\d+)?", stripped)) > 20:  # literal data rows
            continue
        lines.append(line)
    return "\n".join(lines)


def ast_shape(code: str, language: str, metrics) -> tuple[int, int]:
    """(node count, maximum depth) from the language parser."""
    if language == "python":
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            return len(code.split()), 1
        nodes, depth, stack = 0, 0, [(tree, 1)]
        while stack:
            node, level = stack.pop()
            nodes, depth = nodes + 1, max(depth, level)
            stack.extend((child, level + 1) for child in ast.iter_child_nodes(node))
        return nodes, depth
    if language == "Matlab":
        tree = metrics.Parser(metrics.MATLAB_LANGUAGE).parse(code.encode())
        nodes, depth, stack = 0, 0, [(tree.root_node, 1)]
        while stack:
            node, level = stack.pop()
            nodes, depth = nodes + 1, max(depth, level)
            stack.extend((child, level + 1) for child in node.children)
        return nodes, depth
    if language == "latex":
        features, _ = metrics.latex_ast_features(code)
        nodes = sum(v for k, v in features.items() if k.startswith("N:"))
        return nodes, max_nesting(code, "{", "}")
    tokens = metrics.code_tokens(code, "x.R")  # R: bracket nesting
    return len(tokens), max_nesting(code, "({[", ")}]")


def max_nesting(code: str, opening: str, closing: str) -> int:
    depth = best = 0
    for char in code:
        if char in opening:
            depth += 1
            best = max(best, depth)
        elif char in closing:
            depth = max(0, depth - 1)
    return best + 1


def features(task):
    repo, item = task
    metrics = official(Path(repo))
    language = item["language"]
    code = effective_code(
        Path(item["code_path"]).read_text(encoding="utf-8", errors="replace"), language
    )
    tokens = metrics.code_tokens(code, "x" + SUFFIX[language])
    nodes, depth = ast_shape(code, language, metrics)
    api = sum(metrics.api_calls(language, code).values())
    code_features = [
        math.log1p(len(tokens)),
        0.7 * math.log1p(nodes) + 0.3 * depth,
        math.log1p(api),
    ]
    return item["id"], image_features(item["image_path"]), code_features


def items(root: Path) -> list[dict]:
    out = []
    for language, suffix in SUFFIX.items():
        for source in ("exemplary", "user_generated"):
            for variant in ("base", "variant1", "variant2"):
                images = root / language / source / f"image_{variant}"
                for image in sorted(images.rglob("*.png")):
                    rel = image.relative_to(images)
                    code = (
                        root
                        / language
                        / source
                        / f"code_{variant}"
                        / rel.with_suffix(suffix)
                    )
                    if code.is_file():
                        out.append(
                            {
                                "id": f"{language}/{source}/{variant}/{rel.with_suffix('').as_posix()}",
                                "language": language,
                                "image_path": str(image),
                                "code_path": str(code),
                            }
                        )
    return out


def scaled(rows: np.ndarray) -> np.ndarray:
    low, high = rows.min(axis=0), rows.max(axis=0)
    return (rows - low) / np.where(high > low, high - low, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    listing = items(args.data_root)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(
            pool.map(features, [(str(args.repo), x) for x in listing], chunksize=16)
        )
    ids = [r[0] for r in results]
    d_image = 100 * scaled(np.array([r[1] for r in results])).mean(axis=1)
    d_code = 100 * scaled(np.array([r[2] for r in results])).mean(axis=1)
    overall = 0.5 * d_image + 0.5 * d_code
    easy, hard = np.percentile(overall, [33, 67])
    tiers = np.where(
        overall < easy, "Easy", np.where(overall <= hard, "Medium", "Hard")
    )
    table = {
        "method": __doc__.split("\n\n")[0].strip(),
        "thresholds": {"easy_below": float(easy), "hard_above": float(hard)},
        "items": {
            i: {
                "tier": str(t),
                "score": round(float(o), 3),
                "image": round(float(a), 3),
                "code": round(float(b), 3),
            }
            for i, t, o, a, b in zip(ids, tiers, overall, d_image, d_code)
        },
    }
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True))
    print(
        len(ids),
        table["thresholds"],
        {t: int((tiers == t).sum()) for t in ("Easy", "Medium", "Hard")},
    )


if __name__ == "__main__":
    main()
