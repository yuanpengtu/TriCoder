"""Official renders (sandbox settings) of the raw test programs of the K=8 SFT-clean generations (runs/k8_score/base, base_s1..7),
for the frozen test evaluation's DINO select@8.  python render_k8_test.py [--workers 8]"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
from testtime3d.dino_select import render  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=8)
a = p.parse_args()
arms = ["base"] + [f"base_s{i}" for i in range(1, 8)]
jobs = [d / "raw" for arm in arms for d in sorted((ROOT / "runs/k8_score" / arm).glob("test__*"))
        if (d / "raw/glb/program.glb").is_file()]
print(len(jobs), "test samples to render", flush=True)
with ThreadPoolExecutor(a.workers) as pool:
    for i, _ in enumerate(pool.map(render, jobs)):
        if i % 50 == 49:
            print(f"{i + 1}/{len(jobs)}", flush=True)
print("render done", flush=True)
