"""Lay out the K=8 dev generations (SFT-clean, temperature 0.7) as dev eval runs, so the
dev pipeline (simulate_dev -> sim_partfit -> pick_best -> sim_deform) scores them unchanged:
dev/out/eval_devk_sftclean_s{N}/x/label/<case>/<case>.py   (x/.extracted marks the run as already unpacked).
python devk_import.py   (expects runs/k8_out/devk_{a,b}/responses_s{N}.json)
"""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402


n = 0
for f in sorted(ROOT.glob("runs/k8_out/devk_*/responses_s*.json")):
    seed = f.stem.split("_s")[-1]
    x = ROOT / f"dev/out/eval_devk_sftclean_s{seed}/x"
    for case, code in json.loads(f.read_text())["programs"].items():
        name = case.split("/", 1)[1]
        d = x / "label" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.py").write_text(code)
        n += 1
    (x / ".extracted").write_text("ok")
    print(f.parent.name, f.name, "->", x.parent.name)
print(n, "programs")
