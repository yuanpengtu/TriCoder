"""3D route of the RL reward.

A Blender program earns visual reward only if it renders in the pinned sandbox
Blender runtime (blender_sandbox, export skipped). The visual score is the ViRL
reward's DINOv2 similarity (DinoV2Scorer) between each of the four reference
views and the matching rendered view, averaged; SigLIP-2 and DINOv3 stay
evaluation-only. The program is read the way 3DCodeBench reads answers (the
official strip_code_fence); an answer that still does not parse, e.g. one cut
off at the token limit, earns nothing. Weights follow the 2D ViRL reward:
0.1 format (a parseable program) + 0.9 visual.

Offline calibration on the 212 validation targets (up to 12 candidates per
target from the six arms): within a target this reward ranks candidates like
DINOv3 (Kendall tau 0.58) and SigLIP-2 (0.47), as closely as those two agree
with each other (0.51).

The main run adds a geometry term where the instance has reference surface samples: the
official GLB export of the program is sampled like the official Chamfer and
scored by F-score at GEOMETRY_TAU, taking GEOMETRY_WEIGHT of the visual weight.
"""

from __future__ import annotations

import ast
import io
import json
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from tricoder.sandbox import blender as blender_sandbox

VIEWS = blender_sandbox.VIEWS
FORMAT_WEIGHT = 0.1
# Geometry term: F-score at
# GEOMETRY_TAU between surface samples of the exported GLB and of the reference,
# sampled and normalized as the official Chamfer does (8,192 points, centroid at
# the origin, farthest point at radius 1, best of 4 yaws about Z).
GEOMETRY_POINTS = 8192
GEOMETRY_TAU = 0.05
# Share of the 0.9 visual weight. On the SNR test's
# 2,923 outputs it maximizes the mean within-instance Kendall tau with the three
# official metrics (Chamfer, Uni3D, DINOv3); vs DINOv2 alone: Chamfer +0.18 /
# +0.20 (text / image), Uni3D level, DINOv3 -0.04 / -0.09.
GEOMETRY_WEIGHT = 0.15
# Text-to-3D part-geometry ablation: the config
# picked on the text dev set. Part-balanced
# F-score at PART_TAU: precision over the whole generated cloud, recall the
# sqrt-area-weighted mean over the reference's parts (connected components, the
# 64 largest plus the rest pooled, at least 256 samples each). Both clouds have
# PART_POINTS samples in the mesh frame (area-weighted centroid at the origin,
# farthest vertex at radius 1); best of the 4 yaws. It takes PART_WEIGHT of the
# visual weight on text rows that have a part reference.
PART_POINTS = 16384
PART_TAU = 0.02
PART_WEIGHT = 0.2
# Image-to-3D silhouette ablation: mean IoU of the four
# views' silhouettes (alpha > 0) against the reference views, in the reference
# cameras. On synthetic proportion edits it falls ~5x more than the main reward for squash 0.9 /
# stretch 1.1 (0.146 / 0.141 vs 0.015 / 0.016); it takes SILHOUETTE_WEIGHT of the
# visual weight on image rows.
SILHOUETTE_WEIGHT = 0.5
# swd geometry ablation: sliced Wasserstein-1 between
# the geometry term's two clouds (GEOMETRY_POINTS each, unit sphere) over
# SWD_DIRECTIONS, best of the 4 yaws, scored exp(-SWD / SWD_KAPPA). KAPPA is the
# median SWD of the dev text and slice outputs; SWD_WEIGHT of the visual weight
# on 3D rows with a geometry reference gives it the main visual score's
# within-case spread on dev (c = 0.405, weight c / (1 + c)).
SWD_KAPPA = 0.0794
SWD_WEIGHT = 0.288
_SWD_RAYS = np.random.default_rng(7).normal(size=(128, 3))
SWD_DIRECTIONS = _SWD_RAYS / np.linalg.norm(_SWD_RAYS, axis=1, keepdims=True)
_COMPONENTS = {
    5120: "i1",
    5121: "u1",
    5122: "<i2",
    5123: "<u2",
    5125: "<u4",
    5126: "<f4",
}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def program_of(response: str, strip: Callable[[str], str]) -> str | None:
    """The official fence/prose stripping; None unless the result parses."""
    try:  # strip parses too
        program = strip(response)
        ast.parse(program)
    # Deeply nested answers overflow CPython's parser ("Parser stack overflowed",
    # a MemoryError); research 6d83d53b died on one at step 92.
    except (SyntaxError, MemoryError, RecursionError):
        return None
    return program if program.strip() else None


def score(
    response: str,
    references: Mapping[str, Image.Image],
    *,
    strip: Callable[[str], str],
    render: Callable[[str], Mapping[str, Image.Image] | None],
    scorer: Callable[[Sequence[Image.Image], Sequence[Image.Image]], Sequence[float]],
    geometry: np.ndarray | None = None,
    device: str = "cpu",
    parts: tuple | None = None,
    silhouette: Sequence[np.ndarray] | None = None,
    swd_term: bool = False,
) -> dict[str, float]:
    """{overall, format, visual, executed} for one answer. Given the reference's
    surface samples (`geometry`; the render must then export), also fscore,
    which takes GEOMETRY_WEIGHT of the visual weight; no readable GLB scores 0.
    Given a part reference (`parts`; the render must then return mesh_points),
    also part, which takes PART_WEIGHT of that visual score. Given the reference
    views' silhouettes (`silhouette`), also silhouette, which takes
    SILHOUETTE_WEIGHT of it. With `swd_term` (needs `geometry`), also swd, which
    takes SWD_WEIGHT of the visual-and-geometry score."""
    if set(references) != set(VIEWS):
        raise ValueError("3D reward needs exactly the four reference views")
    program = program_of(response, strip)
    if program is None:
        return {"overall": 0.0, "format": 0.0, "visual": 0.0, "executed": 0.0}
    views = render(program)
    visual = 0.0
    if views is not None:
        similarities = scorer([references[v] for v in VIEWS], [views[v] for v in VIEWS])
        if len(similarities) != len(VIEWS) or not all(
            0 <= s <= 1 for s in similarities
        ):
            raise ValueError("scorer must return one similarity in [0, 1] per view")
        visual = float(sum(similarities) / len(VIEWS))
    result = {"format": 1.0, "visual": visual, "executed": float(views is not None)}
    shape = visual
    if geometry is not None:
        if views is not None and "points" not in views:
            raise ValueError("the geometry term needs renders with the GLB export")
        points = None if views is None else views["points"]
        result["fscore"] = (
            0.0 if points is None else fscore(geometry, points, device=device)
        )
        shape = (1 - GEOMETRY_WEIGHT) * visual + GEOMETRY_WEIGHT * result["fscore"]
    if swd_term:
        if geometry is None:
            raise ValueError("the swd term needs the geometry reference")
        result["swd"] = (
            0.0 if points is None else math.exp(-swd(geometry, points) / SWD_KAPPA)
        )
        shape = (1 - SWD_WEIGHT) * shape + SWD_WEIGHT * result["swd"]
    if parts is not None:
        if views is not None and "mesh_points" not in views:
            raise ValueError("the part term needs renders with mesh_points")
        cloud = None if views is None else views["mesh_points"]
        result["part"] = (
            0.0 if cloud is None else part_fscore(parts, cloud, device=device)
        )
        shape = (1 - PART_WEIGHT) * shape + PART_WEIGHT * result["part"]
    if silhouette is not None:
        if views is not None and "masks" not in views:
            raise ValueError("the silhouette term needs renders with masks")
        result["silhouette"] = (
            0.0 if views is None else silhouette_iou(silhouette, views["masks"])
        )
        shape = (1 - SILHOUETTE_WEIGHT) * shape + SILHOUETTE_WEIGHT * result[
            "silhouette"
        ]
    result["overall"] = FORMAT_WEIGHT + (1 - FORMAT_WEIGHT) * shape
    return result


def silhouette_iou(
    references: Sequence[np.ndarray], masks: Sequence[np.ndarray]
) -> float:
    """Mean IoU of the views' silhouettes (boolean alpha > 0 masks, VIEWS order)."""
    if len(references) != len(VIEWS) or len(masks) != len(VIEWS):
        raise ValueError("silhouettes need exactly the four views")
    total = 0.0
    for a, b in zip(references, masks):
        if a.shape != b.shape or a.all():
            raise ValueError("silhouettes need same-size views with alpha")
        total += float((a & b).sum() / max((a | b).sum(), 1))
    return total / len(VIEWS)


def masks_of(images: Sequence[Image.Image]) -> list[np.ndarray]:
    """Silhouettes (alpha > 0) of RGBA views."""
    return [np.asarray(image.convert("RGBA"))[..., 3] > 0 for image in images]


def sandbox_render(
    cli: Path, tools: dict[str, bytes], export: bool = False, parts: bool = False
) -> Callable[[str], dict | None]:
    """Four rendered views of a program in sandbox, or None unless it rendered OK.
    Infrastructure faults raise after one retry. A render gets 3DCodeBench's own
    240 s (OFFICIAL_RENDER_SECONDS), not our 900 s evaluation budget: a slower
    program fails the official protocol anyway, and in training a hung render held
    a whole GRPO step for up to 40 min (stage-2 run 2026-10-19). With `export`
    (the geometry term) the official GLB export (180 s) runs too, and the views
    come with "points": glb_points of its GLB, sampled in the render's thread;
    with `parts` (export too) also "mesh_points" for the part term."""
    if parts and not export:
        raise ValueError("the part term needs the GLB export")

    def render(program: str) -> dict | None:
        result = blender_sandbox.execute(
            cli,
            program,
            tools,
            export=export,
            budget=blender_sandbox.OFFICIAL_RENDER_SECONDS,
            retry_delays=(8,),
        )
        if result["render"]["log"].get("status") != "OK" or set(result["views"]) != set(
            VIEWS
        ):
            return None
        rgba = [Image.open(io.BytesIO(result["views"][v])) for v in VIEWS]
        views = {v: image.convert("RGB") for v, image in zip(VIEWS, rgba)}
        views["masks"] = masks_of(rgba)  # the silhouette term's
        if export:
            views["points"] = glb_points(result["glb"])
        if parts:
            views["mesh_points"] = mesh_points(result["glb"])
        return views

    return render


def glb_points(glb: bytes | None, seed: int = 1) -> np.ndarray | None:
    """Surface samples of an exported GLB (references use seed 0), or None
    without a readable surface (as the official Chamfer counts a failure)."""
    if not glb:
        return None
    try:
        triangles = glb_triangles(glb)
    except (ValueError, LookupError, TypeError, struct.error):
        return None
    return surface_points(triangles, seed=seed) if len(triangles) else None


def _accessor(gltf: dict, binary: bytes, index: int) -> np.ndarray:
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_COMPONENTS[accessor["componentType"]])
    width = _WIDTHS[accessor["type"]]
    item, count = dtype.itemsize * width, accessor["count"]
    if count == 0:
        return np.zeros((0, width), dtype)
    stride = view.get("byteStride") or item
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    raw = np.frombuffer(binary, np.uint8, (count - 1) * stride + item, start)
    rows = np.lib.stride_tricks.as_strided(raw, (count, item), (stride, 1))
    return np.ascontiguousarray(rows).view(dtype).reshape(count, width)


def _local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.asarray(node.get("scale", (1.0, 1.0, 1.0)))
    matrix[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return matrix


def glb_triangles(data: bytes) -> np.ndarray:
    """World-space triangles (T, 3, 3) of a binary glTF 2.0 file's default
    scene: every TRIANGLES primitive of every mesh node under its node
    transforms, as trimesh.load(force="mesh") concatenates them. Raises
    ValueError (or a lookup error) on files it cannot read."""
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2:
        raise ValueError("not a binary glTF 2.0 file")
    offset, gltf, binary = 12, None, b""
    while offset + 8 <= min(length, len(data)):
        size, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + size]
        if kind == 0x4E4F534A:
            gltf = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + size
    if gltf is None:
        raise ValueError("binary glTF without a JSON chunk")
    triangles = []

    def visit(index: int, parent: np.ndarray) -> None:
        node = gltf["nodes"][index]
        world = parent @ _local_matrix(node)
        mesh = gltf["meshes"][node["mesh"]] if "mesh" in node else {"primitives": []}
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) != 4:  # points and lines have no surface
                continue
            points = _accessor(gltf, binary, primitive["attributes"]["POSITION"])
            points = points.astype(np.float64) @ world[:3, :3].T + world[:3, 3]
            faces = (
                _accessor(gltf, binary, primitive["indices"]).ravel()
                if "indices" in primitive
                else np.arange(len(points))
            )
            triangles.append(points[faces[: len(faces) // 3 * 3].reshape(-1, 3)])
        for child in node.get("children", ()):
            visit(child, world)

    scenes = gltf.get("scenes") or [{"nodes": range(len(gltf.get("nodes", ())))}]
    for root in scenes[gltf.get("scene", 0)].get("nodes", ()):
        visit(root, np.eye(4))
    return np.concatenate(triangles) if triangles else np.zeros((0, 3, 3))


def area_samples(triangles: np.ndarray, count: int, seed: int) -> np.ndarray | None:
    """trimesh.sample.sample_surface's area-weighted draw; None without area."""
    origin = triangles[:, 0]
    edges = triangles[:, 1:] - origin[:, None]
    cumulative = np.cumsum(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1))
    if not len(cumulative) or not math.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
        return None
    random = np.random.default_rng(seed).random
    face = np.searchsorted(cumulative, random(count) * cumulative[-1])
    lengths = random((count, 2, 1))
    lengths[lengths.sum(axis=1).ravel() > 1] -= 1  # reflect into the triangle
    return origin[face] + (edges[face] * np.abs(lengths)).sum(axis=1)


def surface_points(
    triangles: np.ndarray, count: int = GEOMETRY_POINTS, seed: int = 0
) -> np.ndarray | None:
    """area_samples normalized as the official Chamfer normalizes
    (normalize_unit_sphere); None without area."""
    points = area_samples(triangles, count, seed)
    if points is None:
        return None
    points -= points.mean(0)
    radius = np.linalg.norm(points, axis=1).max()
    return points / radius if radius >= 1e-9 else points


def mesh_frame(triangles: np.ndarray) -> tuple[np.ndarray, float]:
    """The part term's frame: area-weighted centroid of the triangles and the
    distance of the farthest vertex from it."""
    area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    center = (area[:, None] * triangles.mean(1)).sum(0) / area.sum()
    radius = np.linalg.norm(triangles.reshape(-1, 3) - center, axis=1).max()
    return center, max(float(radius), 1e-9)


def mesh_points(
    glb: bytes | None, count: int = PART_POINTS, seed: int = 1
) -> np.ndarray | None:
    """The part term's cloud of an exported GLB (area_samples in mesh_frame;
    references use seed 0), or None without a readable surface."""
    if not glb:
        return None
    try:
        triangles = glb_triangles(glb)
    except (ValueError, LookupError, TypeError, struct.error):
        return None
    points = area_samples(triangles, count, seed) if len(triangles) else None
    if points is None:
        return None
    center, radius = mesh_frame(triangles)
    return (points - center) / radius


def part_fscore(reference, generated, tau: float = PART_TAU, device="cpu") -> float:
    """Part-balanced F-score of a mesh_points cloud against a part reference
    (cloud, part points, part offsets into them, part weights), the best of the
    four yaws about Z."""
    import torch

    cloud, points, offsets, weights = reference

    def tensor(value):
        return torch.as_tensor(np.asarray(value, dtype=np.float32), device=device)

    ref, part, gen, weight = (
        tensor(cloud),
        tensor(points),
        tensor(generated),
        tensor(weights),
    )
    bounds = torch.as_tensor(np.asarray(offsets), dtype=torch.long, device=device)
    best = 0.0
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        turned = gen @ tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        to_ref = torch.cat(
            [torch.cdist(x, ref).min(1).values for x in turned.split(2048)]
        )
        hits = (
            torch.cat([torch.cdist(x, turned).min(1).values for x in part.split(2048)])
            < tau
        )
        total = torch.cat(
            [hits.new_zeros(1, dtype=torch.float32), hits.float().cumsum(0)]
        )
        recalls = (total[bounds[1:]] - total[bounds[:-1]]) / (bounds[1:] - bounds[:-1])
        recall = (weight * recalls).sum().item()
        precision = (to_ref < tau).float().mean().item()
        if precision + recall > 0:
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def swd(reference, generated) -> float:
    """Sliced Wasserstein-1 of two clouds of one size over SWD_DIRECTIONS, the
    best of the official four yaws (0/90/180/270 degrees about Z) of the
    generated cloud."""
    ref = np.asarray(reference, dtype=np.float64)
    gen = np.asarray(generated, dtype=np.float64)
    if ref.shape != gen.shape:
        raise ValueError("swd needs two clouds of the same size")
    target = np.sort(ref @ SWD_DIRECTIONS.T, axis=0)
    best = math.inf
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
        turned = gen @ rotation.T
        projected = np.sort(turned @ SWD_DIRECTIONS.T, axis=0)
        best = min(best, float(np.abs(projected - target).mean()))
    return best


def fscore(reference, generated, tau: float = GEOMETRY_TAU, device="cpu") -> float:
    """F-score at tau of two normalized clouds, the best of the official four
    yaws (0/90/180/270 degrees about Z) of the generated cloud."""
    import torch

    ref = torch.as_tensor(np.asarray(reference), dtype=torch.float32, device=device)
    gen = torch.as_tensor(np.asarray(generated), dtype=torch.float32, device=device)
    best = 0.0
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        rotation = torch.tensor(
            [[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32, device=device
        )
        turned = gen @ rotation.T
        to_gen = torch.cat(
            [torch.cdist(x, turned).min(1).values for x in ref.split(2048)]
        )
        to_ref = torch.cat(
            [torch.cdist(x, ref).min(1).values for x in turned.split(2048)]
        )
        recall = (to_gen < tau).float().mean().item()
        precision = (to_ref < tau).float().mean().item()
        if precision + recall > 0:
            best = max(best, 2 * precision * recall / (precision + recall))
    return best
