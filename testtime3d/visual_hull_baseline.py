"""No-VLM baseline: the visual hull of the four input silhouettes, carved with the benchmark's analytic camera
model, scored with the official cd_yawmin against the reference. If this matches the fitted programs, the
official Chamfer thresholds mostly reward silhouette reconstruction.

The renderer recentres the object on its bounding box and puts the camera at 1.8e / 0.6e (e = largest side),
so in units of e the cameras are fixed; we carve a voxel grid in [-0.6, 0.6]^3 (object box centred at 0, largest
side 1), keep voxels whose projection falls inside all four masks, then re-centre / re-scale the hull to its own
box and carve once more (one fixed-point step), mesh it with marching cubes and score it.
python visual_hull_baseline.py --split test --out ../runs/visual_hull_test.jsonl [--res 128]
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
sys.path.insert(0, str(EVALUATOR / "metrics"))
import shape_chamfer as sc  # noqa: E402
import testtime3d.silhouette as S  # noqa: E402
import testtime3d.simulate_dev as SD  # noqa: E402

MASK_RES = 256
SAVE = None  # directory for the hull GLBs (--save)


def carve(masks, res, center, scale):
    """Voxel centres (Blender axes, object units) inside all four silhouettes, for an object whose box centre is
    `center` and largest side `scale` (cameras placed for e = scale around the box centre)."""
    g = (np.arange(res) + 0.5) / res * 1.2 - 0.6
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    p = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1) * scale + center
    v = p - center
    f = S.LENS / (S.SENSOR / 2)
    keep = np.ones(len(p), bool)
    for k, (pos, fwd, right, up) in enumerate(S.camera_frames(scale)):
        d = v - pos
        z = d @ fwd
        u = (((d @ right) / z * f) + 1) / 2 * MASK_RES
        w = (1 - (d @ up) / z * f) / 2 * MASK_RES
        ui, wi = u.astype(int), w.astype(int)
        inside = (ui >= 0) & (ui < MASK_RES) & (wi >= 0) & (wi < MASK_RES)
        ok = np.zeros(len(p), bool)
        ok[inside] = masks[k][wi[inside], ui[inside]]
        keep &= ok
    return p, keep.reshape(res, res, res)


def run(job):
    case, split, res, save = job
    global SAVE
    SAVE = Path(save) if save else None
    try:
        SD.SPLIT = split
        import trimesh
        from skimage import measure
        masks = S.image_masks(SD.images(case), grid=MASK_RES)
        center, scale = np.zeros(3), 1.0
        for _ in range(2):  # fixed point: the hull's own box defines the camera frame
            p, occ = carve(masks, res, center, scale)
            pts = p[occ.ravel()]
            if len(pts) < 10:
                return {"case": case, "cd": None}
            lo, hi = pts.min(0), pts.max(0)
            center, scale = (lo + hi) / 2, float((hi - lo).max())
        p, occ = carve(masks, res, center, scale)
        vol = np.pad(occ.astype(np.float32), 1)
        verts, faces, _, _ = measure.marching_cubes(vol, 0.5)
        step = 1.2 * scale / res
        verts = (verts - 1) * step - 0.6 * scale + center + step / 2
        m = trimesh.Trimesh(np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], 1), faces, process=False)  # glTF axes
        if SAVE:
            out = SAVE / case / "glb"
            out.mkdir(parents=True, exist_ok=True)
            m.export(str(out / "program.glb"))
        rng = np.random.default_rng(int(hashlib.sha256(case.encode()).hexdigest()[:8], 16))
        r = sc.load_mesh_points(str(SD.ref_glb(case)), 8192, rng)
        g, _ = trimesh.sample.sample_surface(m, 8192, seed=int(rng.integers(0, 2**31 - 1)))
        _, cd, _, _ = sc.chamfer_with_yaw(sc.normalize_unit_sphere(r), sc.normalize_unit_sphere(np.asarray(g, float)))
        return {"case": case, "cd": float(cd)}
    except Exception as e:  # noqa: BLE001
        return {"case": case, "cd": None, "error": repr(e)[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    SD.SPLIT = a.split
    if a.split == "test":
        cases = [c.split("/", 1)[1] for c in json.loads((ROOT / "runs/k8_cases.json").read_text()) if c.startswith("test/")]
    else:
        run0 = next(r for r in (ROOT / "runs/sim_dev").iterdir() if r.is_dir() and r.name.startswith("eval_"))
        cases = sorted(c.name for c in run0.iterdir() if c.is_dir())
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(run, [(c, a.split, a.res, a.save) for c in cases], chunksize=2))
    a.out.write_text("".join(json.dumps(r) + "\n" for r in res))
    cds = [r["cd"] for r in res]
    for t in (0.01, 0.05):
        print(f"visual hull CD<={t}: {100 * np.mean([c is not None and c <= t for c in cds]):.1f}%  (n={len(cds)}, failed {sum(c is None for c in cds)})")


if __name__ == "__main__":
    main()
