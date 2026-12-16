"""DeformFit: a smooth silhouette-fitted deformation as a third program tail (after SilFit and PartFit).
Along the height z (normalised to [0, 1] over the object's box), piecewise-linear profiles with knots at
z = 0, 0.5, 1 give x/y scales about the box axis and x/y offsets (12 parameters):
    x' = cx + sx(z) (x - cx) + ox(z) e,   y' = cy + sy(z) (y - cy) + oy(z) e,   z' = z,
with e the largest extent; log-scales within +-0.5, offsets within +-0.15 e. Nelder-Mead on the 4-view
silhouette IoU (as in SilFit stage 2). Only the input views are used.
fit_deform(glb, image_dir) -> (spec, info); with_deform_tail(program, spec) -> program.
"""
from __future__ import annotations

import numpy as np

import testtime3d.silhouette as S

LO = np.array([-0.5] * 6 + [-0.15] * 6)
HI = -LO
KNOTS = np.array([0.0, 0.5, 1.0])

TAIL_DEFORM = '''

# Smooth shape correction read from the reference views: along the height (0 = bottom, 1 = top of the
# object's box) the x/y scales SX, SY about the box axis and the x/y offsets OX, OY are piecewise linear
# with knots at 0, 0.5, 1.
LO, HI, SX, SY, OX, OY = {lo}, {hi}, {sx}, {sy}, {ox}, {oy}


def deform(LO, HI, SX, SY, OX, OY):
    import numpy as np
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    lo, hi = np.array(LO), np.array(HI)
    c, e, k = 0.5 * (lo + hi), float((hi - lo).max()), np.array([0.0, 0.5, 1.0])
    for o in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        o.modifiers.clear()
        o.data = me
        n = len(me.vertices)
        if not n:
            continue
        co = np.empty(3 * n)
        me.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world)
        w = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        z = np.clip((w[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-9), 0, 1)
        w[:, 0] = c[0] + np.interp(z, k, SX) * (w[:, 0] - c[0]) + np.interp(z, k, OX) * e
        w[:, 1] = c[1] + np.interp(z, k, SY) * (w[:, 1] - c[1]) + np.interp(z, k, OY) * e
        me.vertices.foreach_set("co", ((w - mw[:3, 3]) @ np.linalg.inv(mw[:3, :3]).T).ravel())
        me.update()


deform(LO, HI, SX, SY, OX, OY)
'''


def apply(p, x, lo, hi):
    e = float((hi - lo).max())
    c = 0.5 * (lo + hi)
    z = np.clip((p[:, 2] - lo[2]) / max(hi[2] - lo[2], 1e-9), 0, 1)
    q = p.copy()
    q[:, 0] = c[0] + np.exp(np.interp(z, KNOTS, x[0:3])) * (p[:, 0] - c[0]) + np.interp(z, KNOTS, x[6:9]) * e
    q[:, 1] = c[1] + np.exp(np.interp(z, KNOTS, x[3:6])) * (p[:, 1] - c[1]) + np.interp(z, KNOTS, x[9:12]) * e
    return q


def fit_deform(glb: str, image_dir, min_gain: float = 1e-3):
    import trimesh
    from scipy.optimize import minimize
    m = trimesh.load(glb, force="mesh")
    masks = S.image_masks(image_dir)
    if masks is None:
        return None, {}
    v = np.asarray(m.vertices, float)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    lo, hi = v.min(0), v.max(0)  # the vertex box, as the tail measures it
    pts, _ = trimesh.sample.sample_surface(m, S.SUB, seed=0)
    pts = np.asarray(pts, float)
    pts = np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], 1)
    iou0 = S.iou(S.splat_masks(pts), masks)

    def loss(x):
        return 1 - S.iou(S.splat_masks(apply(pts, np.clip(x, LO, HI), lo, hi)), masks)

    x0 = np.zeros(12)
    simplex = np.vstack([x0] + [x0 + np.r_[[0.15] * 6, [0.05] * 6] * np.eye(12)[j] for j in range(12)])
    r = minimize(loss, x0, method="Nelder-Mead",
                 options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-4, "maxiter": 600})
    x = np.clip(r.x, LO, HI)
    info = {"iou_in": iou0, "iou": 1 - r.fun, "x": x.round(4).tolist()}
    if 1 - r.fun <= iou0 + min_gain:
        return None, info
    spec = {"lo": lo.round(6).tolist(), "hi": hi.round(6).tolist(), "sx": np.exp(x[0:3]).round(5).tolist(),
            "sy": np.exp(x[3:6]).round(5).tolist(), "ox": x[6:9].round(5).tolist(), "oy": x[9:12].round(5).tolist()}
    return spec, info


def with_deform_tail(program: str, spec) -> str:
    return program.rstrip("\n") + "\n" + TAIL_DEFORM.format(**spec)
