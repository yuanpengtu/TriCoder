"""Official 3D<->3D Uni3D similarity (shape_uni3d.py's own functions) on CPU or GPU.

Input: a JSONL of {"key", "gen", "ref"} GLB pairs. Output: JSONL of
{"key", "uni3d"} (cos(uni3d(ref), uni3d(gen)); null when a GLB fails to load).
Point sampling is seeded per key (sha256), reference embeddings are cached.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402

os.environ.setdefault("UNI3D_REPO", str(ASSETS / "uni3d_repo/uni3d_repo"))
sys.path.insert(0, str(EVALUATOR / "metrics"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import shape_uni3d as U  # noqa: E402

U.hf_hub_download = lambda *a, **k: str(ASSETS / "uni3d/model.pt")


def embed(model, glb, key, device):
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    try:
        xyz, rgb = U.sample_xyz_rgb(glb, 8192, rng)
    except Exception:
        return None
    if xyz is None:
        return None
    xyz = U.normalize_points(xyz)
    with torch.no_grad():
        return U.encode_pcd(model, (xyz, rgb), device, torch.float32)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    done = set()
    if args.out.exists():
        done = {json.loads(l)["key"] for l in args.out.read_text().splitlines() if l.strip()}
    pairs = [json.loads(l) for l in args.pairs.read_text().splitlines() if l.strip()]
    pairs = [x for x in pairs if x["key"] not in done]
    device = torch.device(args.device)
    model = U.load_uni3d_giant(device, dtype=torch.float32)
    ref_cache = {}
    t0 = time.time()
    with args.out.open("a") as out:
        for i, x in enumerate(pairs):
            if x["ref"] not in ref_cache:
                ref_cache[x["ref"]] = embed(model, x["ref"], "ref:" + x["ref"], device)
            r = ref_cache[x["ref"]]
            g = embed(model, x["gen"], x["key"], device)
            sim = None
            if r is not None and g is not None:
                sim = float((r * g).sum())
            out.write(json.dumps({"key": x["key"], "uni3d": sim}) + "\n")
            out.flush()
            if i % 20 == 0:
                print(f"{i}/{len(pairs)} {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
