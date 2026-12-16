"""Reference-free pick among the starting program (v2yaw/base) and PartFit arms, by executed silhouette IoU.
Writes arm v2best (result.json) per case.  python pick_best.py runs/sim_dev part,pbox"""
import json
import shutil
import sys
from pathlib import Path

if len(sys.argv) != 3:
    sys.exit(__doc__)
sim, arms = Path(sys.argv[1]), sys.argv[2].split(",")
F = {a: json.loads((sim / f"fits_{a}.json").read_text()) for a in arms}
n = 0
for run in sorted(r for r in sim.iterdir() if r.is_dir() and r.name.startswith("eval_")):
    for c in sorted(x for x in run.iterdir() if x.is_dir()):
        key = f"{run.name}/{c.name}"
        start = next((k for k in ("v2yaw", "base") if (c / k / "glb/program.glb").is_file()), None)
        if start is None:
            continue
        best = (max(F[a].get(key, {}).get("iou_in", -1) for a in arms), start)
        for a in arms:
            f = F[a].get(key, {})
            r = c / a / "result.json"
            if f.get("iou_exec") is not None and r.exists() and json.loads(r.read_text()).get("cd_yawmin") is not None:
                best = max(best, (f["iou_exec"], a))
        (c / "v2best").mkdir(exist_ok=True)
        shutil.copy(c / best[1] / "result.json", c / "v2best/result.json")
        (c / "v2best/choice.json").write_text(json.dumps({"arm": best[1], "iou": best[0]}))
        n += best[1] in arms
print("part arm chosen in", n)
