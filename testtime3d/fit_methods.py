"""Candidate silhouette-fit methods. Each maps (base GLB, input-view dir) to the
target proportions for the tail, or None (leave the program as is)."""
from __future__ import annotations

import math

import numpy as np

import testtime3d.silhouette as S
from testtime3d.tail import proportions


def _props(ext, s):
    return list(proportions(np.maximum(np.asarray(ext) * s, 1e-6)))


def fit(method: str, glb: str, image_dir):
    if "@" in method:  # e.g. v2@01: the same fit using only views 0 and 1
        base, views = method.split("@")
        S.ACTIVE = tuple(int(c) for c in views)
        try:
            return fit(base, glb, image_dir)
        finally:
            S.ACTIVE = (0, 1, 2, 3)
    knobs = {"g": "GRID", "t": "MASK_THRESH", "n": "SUB"}  # e.g. v2%g64, v2%t12, v2%n5000 (sensitivity)
    if "%" in method:
        base, spec = method.split("%")
        name = knobs[spec[0]]
        old = getattr(S, name)
        setattr(S, name, float(spec[1:]) / 255 if spec[0] == "t" else int(spec[1:]))
        try:
            return fit(base, glb, image_dir)
        finally:
            setattr(S, name, old)
    v = S.glb_vertices_blender(glb)
    ext = v.max(0) - v.min(0)
    target_ext = S.image_extents(image_dir)
    if target_ext is None:
        return None, {}
    s1, r1 = S.fit_scales(v, target_ext)
    info = {"s_v1": s1.tolist(), "resid_v1": r1}
    if method == "v1xyz":
        return _props(ext, s1), info
    if method == "v1z":
        sz, _ = S.fit_scales(v, target_ext, axes=(2,))
        return _props(ext, sz), info
    masks = S.image_masks(image_dir)
    if masks is None:
        return None, info
    pts = S.surface_points(glb)
    iou_base = S.iou(S.splat_masks(pts), masks)
    iou_v1 = S.iou(S.splat_masks(pts * s1), masks)
    info.update(iou_base=iou_base, iou_v1=iou_v1)
    if method == "v2":
        s2, _, a = S.fit_scales_iou(pts, masks, init=s1)
        info.update(s=s2.tolist(), iou=a)
        return _props(ext, s2), info
    if method == "v2yaw":  # also try turning the object by 90/180/270 degrees about the vertical axis
        best = None
        for k in range(4):
            t = math.radians(90 * k)
            R = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
            vk, pk = v @ R.T, pts @ R.T
            sk, _ = S.fit_scales(vk, target_ext)
            s2, _, a = S.fit_scales_iou(pk, masks, init=sk)
            if best is None or a > best[0] + 1e-4:  # ties keep the smaller turn
                best = (a, k, s2, vk.max(0) - vk.min(0))
        a, k, s2, extk = best
        info.update(s=s2.tolist(), iou=a, yaw=90 * k)
        return _props(extk, s2) + ([90 * k] if k else []), info
    if method == "v2keep":  # v2, but keep the program as is when its own silhouettes match better
        s2, _, a = S.fit_scales_iou(pts, masks, init=s1)
        info.update(s=s2.tolist(), iou=a)
        return (_props(ext, s2) if a > iou_base else None), info
    if method.startswith("v2reg"):
        lam = float(method[5:] or 0.05)
        s2 = _fit_reg(pts, masks, s1, lam)
        info.update(s=s2.tolist(), iou=S.iou(S.splat_masks(pts * s2), masks))
        return _props(ext, s2), info
    if method == "v2gate":
        s2, _, a = S.fit_scales_iou(pts, masks, init=s1)
        ok = a - iou_v1 >= 0.02 and np.all((s2 / s1 >= 0.5) & (s2 / s1 <= 2.0))
        info.update(s=s2.tolist(), iou=a, gate=bool(ok))
        return _props(ext, s2 if ok else s1), info
    if method == "v1keep":  # v1, but only when it improves the silhouette IoU
        return (_props(ext, s1) if iou_v1 > iou_base else None), info
    raise ValueError(method)


def _fit_reg(pts, masks, s1, lam, bound=3.0, sub=20000):
    from scipy.optimize import minimize

    p = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), sub), replace=False)]
    lb = math.log(bound)
    x1 = np.clip(np.log(s1), -lb, lb)

    def loss(x):
        x = np.clip(x, -lb, lb)
        return 1 - S.iou(S.splat_masks(p * np.exp(x)), masks) + lam * float(np.sum((x - x1) ** 2))

    simplex = np.vstack([x1] + [x1 + 0.15 * np.eye(3)[i] for i in range(3)])
    r = minimize(loss, x1, method="Nelder-Mead",
                 options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-4, "maxiter": 300})
    return np.exp(np.clip(r.x, -lb, lb))
