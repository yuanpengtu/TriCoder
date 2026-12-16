"""PartFit: part-level silhouette fit on top of the global (v2yaw) fit, as an executable program tail.

Parts are connected pieces of the exported mesh. Starting from the executed v2yaw program, each large part
gets a translation and per-axis scales about its own box centre that maximise the 4-view silhouette IoU
with the other parts fixed (coordinate descent, largest part first, two sweeps). The result is written as a
second tail: at run time every connected piece of every mesh is moved with the part whose (fitted) box
contains it. Only the input views are used.

fit_parts(glb, image_dir) -> (parts, info); with_part_tail(program, parts) -> program.
"""
from __future__ import annotations

import numpy as np

import testtime3d.silhouette as S

LO = np.array([-.3] * 3 + [-.7] * 3)  # translation (units of the overall extent), log-scale bounds
HI = -LO

TAIL_PARTS = '''

# Part placement read from the reference views: each listed part (world-space box lo, hi) is scaled by S
# about its box centre C and then moved by T.
PARTS = {parts}


def fit_parts(PARTS):
    import numpy as np
    from mathutils import Matrix
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    eps = 1e-3 * float(np.ptp(np.array([p[0] for p in PARTS] + [p[1] for p in PARTS]), axis=0).max())
    los = np.array([p[0] for p in PARTS]) - eps
    his = np.array([p[1] for p in PARTS]) + eps
    vol = np.prod(his - los, axis=1)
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
        ev = np.empty(2 * len(me.edges), dtype=np.int64)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        lab = np.arange(n)
        while True:  # connected pieces: min-label propagation with pointer jumping
            m = np.minimum(lab[ev[:, 0]], lab[ev[:, 1]])
            new = lab.copy()
            np.minimum.at(new, ev[:, 0], m)
            np.minimum.at(new, ev[:, 1], m)
            new = new[new]
            if np.array_equal(new, lab):
                break
            lab = new
        for piece in np.unique(lab):
            idx = np.nonzero(lab == piece)[0]
            plo, phi = w[idx].min(0), w[idx].max(0)
            inside = np.all((los <= plo) & (phi <= his), axis=1)
            if not inside.any():
                continue
            k = np.flatnonzero(inside)[np.argmin(vol[inside])]
            c, t, s = (np.array(x) for x in PARTS[k][2:])
            w[idx] = c + (w[idx] - c) * s + t
        loc = (w - mw[:3, 3]) @ np.linalg.inv(mw[:3, :3]).T
        me.vertices.foreach_set("co", loc.ravel())
        me.update()


fit_parts(PARTS)
'''

TAIL_BOXES = '''

# Part placement read from the reference views: every vertex inside a listed box (world-space lo, hi; the
# smallest box wins) is scaled by S about that box's centre C and then moved by T.
PARTS = {parts}


def fit_parts(PARTS):
    import numpy as np
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    los, his = np.array([p[0] for p in PARTS]), np.array([p[1] for p in PARTS])
    eps = 1e-3 * float((his.max(0) - los.min(0)).max())
    los, his = los - eps, his + eps
    order = np.argsort(np.prod(his - los, axis=1))  # smallest box first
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
        lab = np.full(n, -1)
        for k in order[::-1]:  # later (smaller) boxes overwrite
            lab[np.all((w >= los[k]) & (w <= his[k]), axis=1)] = k
        out = w.copy()
        for k in range(len(PARTS)):
            c, t, s = (np.array(x) for x in PARTS[k][2:])
            out[lab == k] = c + (w[lab == k] - c) * s + t
        me.vertices.foreach_set("co", ((out - mw[:3, 3]) @ np.linalg.inv(mw[:3, :3]).T).ravel())
        me.update()


fit_parts(PARTS)
'''


def box_labels(p, boxes, eps):
    """Smallest containing box per point (the run-time rule of TAIL_BOXES); -1 if none."""
    lo = np.array([b[0] for b in boxes]) - eps
    hi = np.array([b[1] for b in boxes]) + eps
    lab = np.full(len(p), -1)
    for k in np.argsort(np.prod(hi - lo, axis=1))[::-1]:
        lab[np.all((p >= lo[k]) & (p <= hi[k]), axis=1)] = k
    return lab


def components(v, f, max_parts=8, min_share=0.02, merge=True):
    """Face labels: the largest connected pieces (by area) get 0..P-1, the rest -1 (kept fixed)."""
    import trimesh
    from trimesh.graph import connected_component_labels
    m = trimesh.Trimesh(v, f, process=merge)
    lab = connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    area = np.bincount(lab, weights=m.area_faces)
    keep = [c for c in np.argsort(-area)[:max_parts] if area[c] >= min_share * area.sum()]
    out = np.full(len(m.faces), -1)
    for i, c in enumerate(keep):
        out[lab == c] = i
    return m, out, len(keep)


def _apply(p, c, x, E):
    return c + (p - c) * np.exp(x[3:]) + x[:3] * E


def fit_parts(glb: str, image_dir, sweeps: int = 2, min_gain: float = 1e-3, max_parts: int = 8, use_boxes: bool = False):
    """boxes=False: parts = merged connected pieces, moved whole at run time (TAIL_PARTS).
    use_boxes=True: parts = unmerged pieces of the exported mesh (split at sharp edges too); every point is
    assigned to the smallest part box containing it, at fit time and at run time (TAIL_BOXES)."""
    import trimesh
    tm = trimesh.load(glb, force="mesh")
    v = np.asarray(tm.vertices, float)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)  # Blender axes, world space
    masks = S.image_masks(image_dir)
    if masks is None:
        return None, {}
    m, lab, P = components(v, np.asarray(tm.faces), max_parts, merge=not use_boxes)
    pts, fid = trimesh.sample.sample_surface(m, S.SUB, seed=0)
    pts, plab = np.asarray(pts, float), lab[fid]
    iou0 = S.iou(S.splat_masks(pts), masks)
    info = {"parts": P, "iou_in": iou0}
    if P < 2:
        return None, info
    from scipy.optimize import minimize
    E = float((v.max(0) - v.min(0)).max())
    fv = np.asarray(m.faces)
    boxes = []
    for i in range(P):
        vi = m.vertices[np.unique(fv[lab == i])]
        boxes.append((vi.min(0), vi.max(0)))
    C = [0.5 * (lo + hi) for lo, hi in boxes]
    if use_boxes:
        plab = box_labels(pts, boxes, 1e-3 * E)
    X = np.zeros((P, 6))
    cur, best = pts.copy(), iou0
    for _ in range(sweeps):
        for i in range(P):
            sel = plab == i
            base = pts[sel]

            def loss(x):
                q = cur.copy()
                q[sel] = _apply(base, C[i], np.clip(x, LO, HI), E)
                return 1 - S.iou(S.splat_masks(q), masks)

            simplex = np.vstack([X[i]] + [X[i] + np.r_[[0.05] * 3, [0.15] * 3] * np.eye(6)[j] for j in range(6)])
            r = minimize(loss, X[i], method="Nelder-Mead",
                         options={"initial_simplex": simplex, "xatol": 1e-3, "fatol": 1e-4, "maxiter": 200})
            if 1 - r.fun > best + min_gain:
                X[i] = np.clip(r.x, LO, HI)
                cur[sel] = _apply(base, C[i], X[i], E)
                best = 1 - r.fun
    info.update(iou=best, X=X.round(4).tolist())
    if best <= iou0 + min_gain:
        return None, info
    parts = [(boxes[i][0].round(5).tolist(), boxes[i][1].round(5).tolist(), C[i].round(5).tolist(),
              (X[i][:3] * E).round(5).tolist(), np.exp(X[i][3:]).round(5).tolist())
             for i in range(P) if use_boxes or np.any(np.abs(X[i]) > 1e-6)]  # boxes: all take part in assignment
    return parts, info


def with_part_tail(program: str, parts, use_boxes: bool = False) -> str:
    return program.rstrip("\n") + "\n" + (TAIL_BOXES if use_boxes else TAIL_PARTS).format(parts=repr(parts))
