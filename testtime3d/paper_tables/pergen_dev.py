"""Per-generator dev breakdown (TriCoder seed 1): program / + global / + parts (frozen levels), and the visual hull.
Failures miss on every metric (Uni3D 0). Writes ../paper/supp_pergen.tex."""
import json
from collections import defaultdict
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
from testtime3d.paths import PAPER, WORK as ROOT  # noqa: E402
TT3D_WORK = ROOT
import numpy as np

ROOT = TT3D_WORK
SIM = ROOT / "runs/sim_dev"
RUN = next(r for r in SIM.iterdir() if "tricoder_seed1" in r.name)
U = {}
for f in list(SIM.glob("uni3d_*.jsonl")) + list((ROOT / "runs/u3").glob("*.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        if r.get("uni3d") is not None:
            U[r["key"]] = r["uni3d"]
VH = {json.loads(l)["case"]: json.loads(l)["cd"] for l in (ROOT / "runs/visual_hull_dev.jsonl").read_text().splitlines()}


def m(cd, u):
    if cd is None:
        return (0, 0, 0, 0.0)
    u = u or 0.0
    return (int(cd <= 0.05 and u >= 0.33), int(cd <= 0.01), int(cd <= 0.05), u)


G = defaultdict(lambda: defaultdict(list))
for c in sorted(x for x in RUN.iterdir() if x.is_dir()):
    fac = c.name.rsplit("_", 1)[0]
    for lv in ("base", "v2yaw", "v2best"):
        f = c / lv / "result.json"
        cd = json.loads(f.read_text()).get("cd_yawmin") if f.exists() else None
        G[fac][lv].append(m(cd, U.get(f"{RUN.name}/{c.name}/{lv}")))
    G[fac]["exec"].append(int((c / "base/result.json").exists() and json.loads((c / "base/result.json").read_text()).get("cd_yawmin") is not None))
    G[fac]["vh"].append(m(VH.get(c.name), U.get(f"visual_hull_dev/{c.name}/vh")))
rows = []
tot = defaultdict(list)
for fac in sorted(G):
    g = G[fac]
    for k, v in g.items():
        tot[k] += v
    rows.append((fac, g))
rows.append(("All (212)", tot))
L = []
for fac, g in rows:
    a = lambda lv, j: 100 * np.mean([x[j] for x in g[lv]])
    n = len(g["exec"])
    name = fac if fac.startswith("All") else f"{fac} ({n})"
    L.append(f"{name} & {100 * np.mean(g['exec']):.0f} & {a('base', 1):.0f} / {a('v2yaw', 1):.0f} / {a('v2best', 1):.0f} & "
             f"{a('base', 0):.0f} / {a('v2best', 0):.0f} & {a('base', 3):.1f} / {a('v2best', 3):.1f} & {a('vh', 1):.0f} & {a('vh', 0):.0f} & {a('vh', 3):.1f} \\\\")
    if fac.startswith("All"):
        L.insert(len(L) - 1, "\\midrule")
out = r"""\begin{table}[t]
\centering
\caption{\textbf{Per-generator results on dev} (\method seed 1, 20 generators absent from training; failures miss, Uni3D 0). Program / $+$global / $+$parts are the frozen fit levels; the visual hull uses no model. Generators sorted by name; problem counts in parentheses.}
\label{tab:supp-pergen}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}l c c c c c c c@{}}
\toprule
 & & \multicolumn{3}{c}{\method: program / fit} & \multicolumn{3}{c}{visual hull} \\
\cmidrule(lr){3-5}\cmidrule(l){6-8}
Generator ($n$) & Exec. & CD$\le$0.01 (prog./glob./parts) & RO (prog./fit) & Uni3D (prog./fit) & CD$\le$0.01 & RO & Uni3D \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
PAPER.mkdir(parents=True, exist_ok=True)
(PAPER / "supp_pergen.tex").write_text(out)
print(out)
