"""The proportion tail appended to a 3D target program.

The program ends by stating the object's overall proportions (W, D, H along
Blender X, Y, Z; the largest is 1.0) and scaling the scene to them about its
bottom centre, so the numbers the model writes are the numbers that run.
"""

TAIL_V1 = '''

# Overall proportions read from the reference views: W, D, H along X, Y, Z
# (largest = 1.0). The object is scaled to them about its bottom centre.
W, D, H = {w}, {d}, {h}


def fit_proportions(W, D, H):
    import numpy as np
    from mathutils import Matrix, Vector
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for inst in dg.object_instances:
        if inst.object.type != "MESH" or not len(inst.object.data.vertices):
            continue
        co = np.empty(3 * len(inst.object.data.vertices))
        inst.object.data.vertices.foreach_get("co", co)
        m = np.array(inst.matrix_world)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
    ext = np.maximum(hi - lo, 1e-9)
    target = np.array((W, D, H)) / max(W, D, H) * ext.max()
    pivot = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))
    M = (Matrix.Translation(pivot) @ Matrix.Diagonal((*(target / ext), 1.0))
         @ Matrix.Translation(-pivot))
    for o in bpy.context.scene.objects:
        if o.parent is None:
            o.matrix_world = M @ o.matrix_world


fit_proportions(W, D, H)
'''


TAIL_YAW = '''

# Overall orientation and proportions read from the reference views: the object is first turned by YAW
# degrees about the vertical axis through its centre, then scaled about its bottom centre to W, D, H
# along X, Y, Z (largest = 1.0).
W, D, H, YAW = {w}, {d}, {h}, {yaw}


def fit_proportions(W, D, H, YAW=0):
    import math
    import numpy as np
    from mathutils import Matrix, Vector

    def bbox():
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for inst in dg.object_instances:
            ob = inst.object
            if ob.type != "MESH" or not len(ob.data.vertices):
                continue
            co = np.empty(3 * len(ob.data.vertices))
            ob.data.vertices.foreach_get("co", co)
            m = np.array(inst.matrix_world)
            co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
            lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
        return lo, hi

    def apply(M):
        for o in bpy.context.scene.objects:
            if o.parent is None:
                o.matrix_world = M @ o.matrix_world

    if YAW:
        lo, hi = bbox()
        c = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0))
        apply(Matrix.Translation(c) @ Matrix.Rotation(math.radians(YAW), 4, "Z") @ Matrix.Translation(-c))
    lo, hi = bbox()
    ext = np.maximum(hi - lo, 1e-9)
    target = np.array((W, D, H)) / max(W, D, H) * ext.max()
    pivot = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))
    apply(Matrix.Translation(pivot) @ Matrix.Diagonal((*(target / ext), 1.0)) @ Matrix.Translation(-pivot))


fit_proportions(W, D, H, YAW)
'''


def fmt(x: float) -> str:
    return f"{x:.3f}"


def proportions(ext):
    """Extents (x, y, z) -> (W, D, H) with the largest = 1.0, as printed."""
    m = max(ext)
    return tuple(float(fmt(e / m)) for e in ext)


def make_tail(w: float, d: float, h: float, template: str = TAIL_V1, yaw: int = 0) -> str:
    if template is TAIL_V1 and yaw:
        template = TAIL_YAW
    return template.format(w=fmt(w), d=fmt(d), h=fmt(h), yaw=int(yaw))


def with_tail(program: str, w: float, d: float, h: float, extra=TAIL_V1) -> str:
    """extra: a tail template, or a yaw in degrees (targets from the yaw-aware fit are (w, d, h, yaw))."""
    template, yaw = (TAIL_V1, extra) if isinstance(extra, (int, float)) else (extra, 0)
    body = program.rstrip("\n")
    if "import bpy" not in body:
        body = "import bpy\n" + body
    return body + "\n" + make_tail(w, d, h, template, yaw)
