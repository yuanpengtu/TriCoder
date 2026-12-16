"""Pre-registered Rule S (README: fair dev->test protocol): selection among the same K=8 dev samples of SFT-clean (runs eval_devk_sftclean_s*),
compute-matched.  Every selector returns one sample; its program at fit level --arm (the level Rule L froze) is scored.
  pass@1     sample s0                      random    one executable sample (seeded draw)
  dino       argmax DINO best-assignment similarity of the sample's own renders to the inputs (the paper's select@8)
  iou        argmax silhouette IoU of the sample's program at --arm (reference-free)
  oracle     best by the reference (RO, then CD)            *_raw: the same pick, scored without the fit
Primary RO@8 = CD<=0.05 AND Uni3D>=0.33; Uni3D (failures 0).  Problem-level paired bootstrap 95% (10k).
  python rule_s.py --arm v2final pairs        # writes the Uni3D pairs still needed -> runs/u3/devk_pairs.jsonl
  python rule_s.py --arm v2final report
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import ASSETS, EVALUATOR, WORK as ROOT  # noqa: E402
from testtime3d.aniso_final import final_glb  # noqa: E402

SIM = ROOT / "runs/sim_dev"
REF = ROOT / "dev/oracle/qwen3vl8b"


def jl(p, d=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return d


FITS, DEF = jl(SIM / "fits.json", {}), jl(SIM / "fits_deform.json", {})
DINO = jl(ROOT / "runs/dino_devk.json", {})


def level(cd, arm):
    """(result, glb, iou) of a sample's program at a fit level, falling back to the level below when it is absent."""
    key = f"{cd.parent.name}/{cd.name}"
    b = jl(cd / "base/result.json", {})
    if b.get("cd_yawmin") is None:
        return None
    info = FITS.get(key, {}).get("v2yaw", {}).get("info", {})
    out = (b, cd / "base/glb/program.glb", info.get("iou_base", -1))
    if arm == "base":
        return out
    y = jl(cd / "v2yaw/result.json", {})
    if y.get("cd_yawmin") is not None:
        out = (y, cd / "v2yaw/glb/program.glb", info.get("iou", out[2]))
    if arm == "v2yaw":
        return out
    ch = jl(cd / "v2best/choice.json")
    if ch and (cd / ch["arm"] / "glb/program.glb").is_file():
        r = jl(cd / ch["arm"] / "result.json", {})
        if r.get("cd_yawmin") is not None:
            out = (r, cd / ch["arm"] / "glb/program.glb", ch["iou"] if ch["iou"] >= 0 else out[2])
    if arm == "v2best":
        return out
    f = DEF.get(key, {})
    d = jl(cd / "deform/result.json", {})
    if d.get("cd_yawmin") is not None and f.get("iou_exec") is not None and f["iou_exec"] > f.get("iou_in", 1) + 1e-3:
        out = (d, cd / "deform/glb/program.glb", f["iou_exec"])
    return out


def ukey(cd, arm):
    return f"{cd.parent.name}/{cd.name}/sel_{arm}"


def table(arm):
    runs = sorted(r for r in SIM.iterdir() if r.is_dir() and "eval_devk_sftclean_s" in r.name)
    cases = sorted({c.name for r in runs for c in r.iterdir() if c.is_dir()})
    rows = []
    for case in cases:
        samp = []
        for r in runs:
            cd = r / case
            lv, raw = level(cd, arm), level(cd, "base")
            if lv is None:
                samp.append(None)
                continue
            samp.append(dict(cd=cd, lv=lv, raw=raw, dino=DINO.get(f"{r.name}/{case}", {}).get("best")))
        rows.append((case, samp))
    return runs, rows


def picks(samp, case):
    ok = [s for s in samp if s]
    p = {"pass@1": samp[0]}
    p["random"] = random.Random(case).choice(ok) if ok else None
    dn = [s for s in ok if s["dino"] is not None]
    p["dino"] = max(dn, key=lambda s: s["dino"]) if dn else None
    p["iou"] = max(ok, key=lambda s: s["lv"][2]) if ok else None
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pairs", "report"))
    ap.add_argument("--arm", default="v2final")
    a = ap.parse_args()
    runs, rows = table(a.arm)
    U = {}
    for f in SIM.glob("uni3d_devk*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("uni3d") is not None:
                U[r["key"]] = r["uni3d"]
    if a.cmd == "pairs":
        need = {}
        for case, samp in rows:
            ref = REF / case / "glb" / f"{case}.glb"
            cand = [x for x in samp if x]
            chosen = [x for x in picks(samp, case).values() if x]
            for tag, i in (("raw", "raw"), (a.arm, "lv")):
                # RO needs Uni3D only below CD 0.05; the means need it for the picked samples (incl. the oracle's)
                todo = [x for x in cand if x[i][0]["cd_yawmin"] <= 0.05] + chosen
                if cand:
                    todo.append(min(cand, key=lambda x: x[i][0]["cd_yawmin"]))
                for s in todo:
                    k = ukey(s["cd"], tag)
                    if k not in U:
                        need[k] = {"key": k, "gen": str(s[i][1]), "ref": str(ref)}
        out = ROOT / "runs/u3/devk_pairs.jsonl"
        out.write_text("".join(json.dumps(v) + "\n" for v in need.values()))
        print(len(need), "pairs ->", out)
        return
    M = {}
    for case, samp in rows:
        p = picks(samp, case)

        def score(s, tag):
            if s is None:
                return (0, 0.0, 0, 0)
            res = s["raw"][0] if tag == "raw" else s["lv"][0]
            u = U.get(ukey(s["cd"], "raw" if tag == "raw" else a.arm))
            if u is None:
                raise SystemExit(f"missing Uni3D {ukey(s['cd'], tag)}; run `pairs` and score them")
            c = res["cd_yawmin"]
            return (int(c <= 0.05 and u >= 0.33), u, int(c <= 0.01), int(c <= 0.05))

        cand = [s for s in samp if s]

        def ro(s, tag):
            res = s["raw"][0] if tag == "raw" else s["lv"][0]
            return int(res["cd_yawmin"] <= 0.05 and U[ukey(s["cd"], "raw" if tag == "raw" else a.arm)] >= 0.33) \
                if res["cd_yawmin"] <= 0.05 else 0

        orc = max(cand, key=lambda s: (ro(s, "fit"), -s["lv"][0]["cd_yawmin"])) if cand else None
        orc_raw = max(cand, key=lambda s: (ro(s, "raw"), -s["raw"][0]["cd_yawmin"])) if cand else None
        for name, s in p.items():
            M.setdefault(name, []).append(score(s, "fit"))
            M.setdefault(name + "_raw", []).append(score(s, "raw"))
        M.setdefault("oracle", []).append(score(orc, "fit"))
        M.setdefault("oracle_raw", []).append(score(orc_raw, "raw"))
    M = {k: np.array(v, float) for k, v in M.items()}
    n = len(rows)
    print(f"dev problems {n}, K={len(runs)}, fit level {a.arm}")
    print("selector        RO@8   Uni3D  CD<=.01 CD<=.05")
    for k in ("pass@1_raw", "pass@1", "random_raw", "random", "dino_raw", "dino", "iou_raw", "iou", "oracle_raw", "oracle"):
        v = M[k]
        print(f"{k:13s} {100 * v[:, 0].mean():6.1f} {100 * v[:, 1].mean():6.1f} {100 * v[:, 2].mean():7.1f} {100 * v[:, 3].mean():7.1f}")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, (10000, n))
    for x, y in (("iou", "dino"), ("dino", "dino_raw"), ("dino", "pass@1"), ("iou", "pass@1"), ("dino_raw", "pass@1_raw")):
        for j, name in ((0, "RO"), (1, "Uni3D"), (2, "CD.01")):
            d = M[x][:, j] - M[y][:, j]
            bs = d[idx].mean(1)
            print(f"{x:9s} - {y:11s} d{name:5s} {100 * d.mean():+6.1f} [{100 * np.percentile(bs, 2.5):+.1f},{100 * np.percentile(bs, 97.5):+.1f}]")
    d = M["iou"][:, 0] - M["dino"][:, 0]
    lo = np.percentile(d[idx].mean(1), 2.5)
    print("Rule S ->", "IoU selector on test" if lo > 0 else "DINO selector on test (IoU selector reported as ablation)")


if __name__ == "__main__":
    main()
