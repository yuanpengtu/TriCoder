"""Blender-side: run a program as the official renderer does, write its world bbox.

blender --background --factory-startup -noaudio --python measure_bl.py -- PROGRAM OUT_JSON
The bbox covers every evaluated mesh instance (geometry-node instances
included), the same set fit_proportions scales.
"""
import json
import runpy
import sys
import time
import traceback

import bpy
import numpy as np

program, out = sys.argv[sys.argv.index("--") + 1:][:2]
t0 = time.time()
result = {"status": "OK"}
try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    runpy.run_path(program, run_name="__main__")
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    n_inst = n_vert = 0
    for inst in dg.object_instances:
        if inst.object.type != "MESH" or not len(inst.object.data.vertices):
            continue
        n_inst += 1
        v = inst.object.data.vertices
        co = np.empty(3 * len(v))
        v.foreach_get("co", co)
        m = np.array(inst.matrix_world)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        n_vert += len(v)
        lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
    if not n_inst:
        result["status"] = "ERR_NO_MESH"
    else:
        result.update(lo=lo.tolist(), hi=hi.tolist(), ext=(hi - lo).tolist())
    result.update(
        n_instances=n_inst,
        n_vertices=n_vert,
        n_mesh_objects=sum(o.type == "MESH" for o in bpy.context.scene.objects),
        n_roots=sum(o.parent is None for o in bpy.context.scene.objects),
    )
except Exception:
    result = {"status": "ERR_EXEC", "error": traceback.format_exc()[-2000:]}
result["seconds"] = round(time.time() - t0, 2)
with open(out, "w") as f:
    json.dump(result, f)
