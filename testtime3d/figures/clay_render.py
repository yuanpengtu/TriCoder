"""Blender (background) batch renderer for appendix galleries: imports each GLB, re-centres it on its bounding box like
the official renderer, places the benchmark camera (r = 1.8e, h = 0.6e, 50 mm) at the requested azimuth frame, and
renders a Workbench clay image with a transparent background.
  blender -b --factory-startup --python clay_render.py -- jobs.json
jobs.json: [{"glb": ..., "out": ..., "frame": 15, "color": [r, g, b]}, ...]"""
import json, math, os, sys
import bpy
from mathutils import Vector

jobs = json.load(open(sys.argv[sys.argv.index("--") + 1]))
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = sc.render.resolution_y = 400
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sh = sc.display.shading
sh.light = "STUDIO"
sh.color_type = "SINGLE"
sh.show_cavity = True
sh.cavity_type = "WORLD"
sh.show_shadows = True
sh.shadow_intensity = 0.35
sc.display.render_aa = "16"
sc.view_settings.view_transform = "Standard"
for j in jobs:
    if os.path.exists(j["out"]):
        continue
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for col in (bpy.data.meshes, bpy.data.cameras, bpy.data.materials):
        for it in list(col):
            col.remove(it)
    try:
        bpy.ops.import_scene.gltf(filepath=j["glb"])
    except Exception as e:  # noqa: BLE001
        print("FAIL", j["glb"], e)
        continue
    bpy.context.view_layer.update()
    meshes = [o for o in sc.objects if o.type == "MESH"]
    if not meshes:
        continue
    cs = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    xs, ys, zs = zip(*[(v.x, v.y, v.z) for v in cs])
    ctr = Vector(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (min(zs) + max(zs)) / 2))
    e = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) or 1.0
    for o in sc.objects:
        if o.parent is None:
            o.location = o.location - ctr
    sh.single_color = j.get("color", (0.72, 0.74, 0.78))
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    sc.camera = cam
    cam.data.lens = 50
    cam.data.clip_end = e * 25
    a = 2 * math.pi * j.get("frame", 15) / 40
    cam.location = (1.8 * e * math.cos(a), 1.8 * e * math.sin(a), 0.6 * e)
    cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = j["out"]
    bpy.ops.render.render(write_still=True)
