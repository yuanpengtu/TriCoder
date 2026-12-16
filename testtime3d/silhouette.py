"""Silhouette geometry for the 4 official views (render.py's camera, analytically).

Camera (render.py): the scene is recentred on its bbox centre; extent = max bbox
side; camera at (1.8 e cos t, 1.8 e sin t, 0.6 e) for t = 45/135/225/315 deg,
-Z looking at the origin with Y up; Blender's default 50 mm lens on a 36 mm
sensor, 512 x 512.
"""
from __future__ import annotations

import math

import numpy as np

VIEWS = ("Image_005.png", "Image_015.png", "Image_025.png", "Image_035.png")
ANGLES = [2 * math.pi * f / 40 for f in (5, 15, 25, 35)]
LENS, SENSOR, RES = 50.0, 36.0, 512
ACTIVE = (0, 1, 2, 3)  # views the fit objectives use (view-count ablation)
MASK_THRESH = 6 / 255  # background difference that counts as object
SUB = 20000  # surface points used by the IoU fit


def glb_vertices_blender(path: str) -> np.ndarray:
    """All mesh vertices of a GLB in world space, Blender axes (Z up)."""
    import trimesh

    scene = trimesh.load(path, force="scene")
    pts = []
    for name in scene.graph.nodes_geometry:
        transform, geom = scene.graph[name]
        g = scene.geometry[geom]
        if not hasattr(g, "vertices") or len(g.vertices) == 0:
            continue
        v = np.asarray(g.vertices, float)
        v = v @ transform[:3, :3].T + transform[:3, 3]
        pts.append(v)
    v = np.concatenate(pts)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)  # glTF (x, y, z) -> Blender (x, -z, y)


def camera_frames(extent: float):
    frames = []
    for t in ANGLES:
        pos = np.array([1.8 * extent * math.cos(t), 1.8 * extent * math.sin(t), 0.6 * extent])
        fwd = -pos / np.linalg.norm(pos)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        frames.append((pos, fwd, right, up))
    return frames


def project_extents(v: np.ndarray) -> np.ndarray:
    """(4, 4) pixel bbox [umin, umax, vmin, vmax] of the vertices in each view."""
    lo, hi = v.min(0), v.max(0)
    v = v - (lo + hi) / 2
    extent = float((hi - lo).max()) or 1.0
    f = LENS / (SENSOR / 2)
    out = []
    for pos, fwd, right, up in camera_frames(extent):
        d = v - pos
        z = d @ fwd
        x = (d @ right) / z * f
        y = (d @ up) / z * f
        u = (x + 1) / 2 * RES
        w = (1 - y) / 2 * RES
        out.append([u.min(), u.max(), w.min(), w.max()])
    # The image clips at its borders; compare like with like.
    return np.clip(np.array(out), 0, RES)


def silhouette_mask(png: str, thresh: float | None = None) -> np.ndarray:
    thresh = MASK_THRESH if thresh is None else thresh
    from PIL import Image

    img = np.asarray(Image.open(png).convert("RGB"), dtype=np.float32) / 255
    corners = np.concatenate([img[:4, :4].reshape(-1, 3), img[:4, -4:].reshape(-1, 3),
                              img[-4:, :4].reshape(-1, 3), img[-4:, -4:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    return np.abs(img - bg).max(axis=2) > thresh


def mask_extents(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [xs.min(), xs.max() + 1, ys.min(), ys.max() + 1]


def image_extents(image_dir) -> np.ndarray | None:
    out = []
    for v in VIEWS:
        e = mask_extents(silhouette_mask(str(image_dir / v)))
        if e is None:
            return None
        out.append(e)
    return np.array(out, float)


def fit_scales(v: np.ndarray, target: np.ndarray, iters: int = 200, axes=(0, 1, 2)):
    """Per-axis scales s (x, y, z) so the scaled vertices' 4-view pixel extents
    match target (widths and heights, log-ratio least squares). Returns s, residual."""
    from scipy.optimize import minimize

    tw = target[:, 1] - target[:, 0]
    th = target[:, 3] - target[:, 2]
    sub = v[np.random.default_rng(0).choice(len(v), min(len(v), 20000), replace=False)]

    free = list(axes)

    def full(x):
        logs = np.zeros(3)
        logs[free] = x
        return logs

    def loss(x):
        e = project_extents(sub * np.exp(full(x)))
        w, h = e[:, 1] - e[:, 0], e[:, 3] - e[:, 2]
        k = list(ACTIVE)
        return float(np.sum(np.log(w[k] / tw[k]) ** 2 + np.log(h[k] / th[k]) ** 2))

    if len(free) == 1:
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(lambda t: loss(np.array([t])), bounds=(-2.5, 2.5), method="bounded")
        return np.exp(full(np.array([r.x]))), r.fun
    res = minimize(loss, np.zeros(len(free)), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": iters * 3})
    return np.exp(full(res.x)), res.fun


# --- v2: silhouette-IoU fit on splatted surface points (render-free) ---

GRID = 128


def surface_points(path: str, n: int = 60000, seed: int = 0) -> np.ndarray:
    """Surface samples of a GLB in world space, Blender axes."""
    import trimesh

    scene = trimesh.load(path, force="scene")
    mesh = scene.dump(concatenate=True) if hasattr(scene, "dump") else scene
    if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
        return glb_vertices_blender(path)
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    pts = np.asarray(pts, float)
    return np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], axis=1)


def splat_masks(v: np.ndarray, grid: int | None = None) -> np.ndarray:
    """(4, grid, grid) boolean silhouettes of points v under the 4 official cameras."""
    grid = grid or GRID
    lo, hi = v.min(0), v.max(0)
    v = v - (lo + hi) / 2
    extent = float((hi - lo).max()) or 1.0
    f = LENS / (SENSOR / 2)
    out = np.zeros((4, grid, grid), bool)
    for k, (pos, fwd, right, up) in enumerate(camera_frames(extent)):
        d = v - pos
        z = d @ fwd
        x = (d @ right) / z * f
        y = (d @ up) / z * f
        u = np.clip(((x + 1) / 2 * grid).astype(int), 0, grid - 1)
        w = np.clip(((1 - y) / 2 * grid).astype(int), 0, grid - 1)
        out[k, w, u] = True
    # close pinholes between splats
    from scipy.ndimage import binary_closing, binary_fill_holes
    for k in range(4):
        out[k] = binary_fill_holes(binary_closing(out[k], iterations=2))
    return out


def image_masks(image_dir, grid: int | None = None) -> np.ndarray | None:
    grid = grid or GRID
    from PIL import Image

    out = []
    for v in VIEWS:
        m = silhouette_mask(str(image_dir / v))
        if not m.any():
            return None
        im = Image.fromarray(m.astype(np.uint8) * 255).resize((grid, grid), Image.BILINEAR)
        out.append(np.asarray(im) > 127)
    return np.stack(out)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[list(ACTIVE)], b[list(ACTIVE)]
    inter = np.logical_and(a, b).sum((1, 2))
    union = np.logical_or(a, b).sum((1, 2))
    return float(np.mean(inter / np.maximum(union, 1)))


def fit_scales_iou(pts: np.ndarray, target_masks: np.ndarray, init=None, bound: float = 3.0, sub: int | None = None):
    """Per-axis scales maximising the mean 4-view silhouette IoU (log-scale Nelder-Mead,
    each scale bounded to [1/bound, bound]). Returns s, IoU before, IoU after."""
    from scipy.optimize import minimize

    sub = sub or SUB
    p = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), sub), replace=False)]
    lb = math.log(bound)

    def loss(x):
        x = np.clip(x, -lb, lb)
        return 1 - iou(splat_masks(p * np.exp(x)), target_masks)

    x0 = np.zeros(3) if init is None else np.clip(np.log(init), -lb, lb)
    before = 1 - loss(np.zeros(3))
    simplex = np.vstack([x0] + [x0 + 0.15 * np.eye(3)[i] for i in range(3)])
    best = minimize(loss, x0, method="Nelder-Mead",
                    options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-4, "maxiter": 300})
    x = np.clip(best.x, -lb, lb)
    return np.exp(x), before, 1 - loss(x)
