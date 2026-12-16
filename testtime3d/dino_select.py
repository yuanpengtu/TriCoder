"""DINO render-similarity selector (the paper's select@8 baseline: DINOv3 ViT-L/16, the weights the official
eval mirrors; --encoder dinov2 for DINOv2-large).  Each executable sample's own program is rendered with the official
render.py / sandbox settings (Cycles, 64 samples, 512 px); score = official best-assignment aggregate (Hungarian 1-to-1
matching of the 4x4 cosine matrix between rendered and input views, pooler_output, L2-normalised).
  python dino_select.py render --runs devk          # renders into runs/sim_dev/<run>/<case>/base/renders
  python dino_select.py embed --runs devk [--encoder dinov3] --out ../runs/dino_devk.json
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
from testtime3d.run_case import blender, read_json, TOOLS  # noqa: E402
import testtime3d.simulate_dev as SD  # noqa: E402

SIM = ROOT / "runs/sim_dev"
VIEWS = ["Image_005.png", "Image_015.png", "Image_025.png", "Image_035.png"]
MODELS = {"dinov3": ASSETS / "dinov3", "dinov2": ASSETS / "dinov2-large/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"}


def samples(runs):
    for run in sorted(SIM.iterdir()):
        if run.is_dir() and any(s in run.name for s in runs.split(",")):
            for c in sorted(x for x in run.iterdir() if x.is_dir()):
                if (c / "base/glb/program.glb").is_file():
                    yield run.name, c.name, c / "base"


def render(job):
    d = job
    if all((d / "renders" / v).is_file() for v in VIEWS) or (d / "renders/render_log.json").is_file():
        return
    (d / "renders").mkdir(exist_ok=True)
    blender(d.resolve(), TOOLS / "render.py", ["--blender-render", "--script", str((d / "program.py").resolve()),
            "--output-dir", str((d / "renders").resolve()), "--samples", "64", "--resolution", "512", "--engine", "CYCLES"],
            900, 4)


def embed(items, out, model_dir):
    """items: iterable of (key, case, sample_dir); inputs come from SD.images(case) (set SD.SPLIT first)."""
    import numpy as np
    import torch
    from PIL import Image
    from scipy.optimize import linear_sum_assignment
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(str(model_dir))
    model = AutoModel.from_pretrained(str(model_dir)).eval()
    torch.set_num_threads(16)

    def enc(paths):
        with torch.no_grad():
            f = model(**proc(images=[Image.open(p).convert("RGB") for p in paths], return_tensors="pt")).pooler_output
        return (f / f.norm(dim=-1, keepdim=True)).numpy()

    ref = {}
    res = read_json(out, {})
    for key, case, d in items:
        if key in res or not all((d / "renders" / v).is_file() for v in VIEWS):
            continue
        if case not in ref:
            ref[case] = enc([SD.images(case) / v for v in VIEWS])
        sim = enc([d / "renders" / v for v in VIEWS]) @ ref[case].T
        r, c = linear_sum_assignment(-sim)
        res[key] = {"best": float(sim[r, c].mean()), "paired": float(np.diag(sim).mean())}
        if len(res) % 100 == 0:
            out.write_text(json.dumps(res))
            print(len(res), flush=True)
    out.write_text(json.dumps(res))
    print("embedded", len(res))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("render", "embed"))
    p.add_argument("--runs", default="devk")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", type=Path, default=ROOT / "runs/dino_devk.json")
    p.add_argument("--encoder", default="dinov3", choices=("dinov3", "dinov2"))
    a = p.parse_args()
    SD.SPLIT = "dev"
    if a.cmd == "render":
        jobs = [d for _, _, d in samples(a.runs)]
        print(len(jobs), "samples to render", flush=True)
        with ThreadPoolExecutor(a.workers) as pool:
            for i, _ in enumerate(pool.map(render, jobs)):
                if i % 50 == 49:
                    print(f"{i + 1}/{len(jobs)}", flush=True)
        print("render done", flush=True)
    else:
        embed(((f"{rn}/{case}", case, d) for rn, case, d in samples(a.runs)), a.out, MODELS[a.encoder])


if __name__ == "__main__":
    main()
