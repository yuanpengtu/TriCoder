"""Frozen test evaluation (README: fair dev->test protocol; run once).  Pipeline frozen on dev: global + parts fit (v2best, Rule L) and,
with K samples, DINOv3 render-similarity selection followed by the fit (Rule S).  Paper protocol: 3DCodeBench
image-to-3D test (211), official metrics, RO = CD<=0.05 AND Uni3D>=0.33 (failures miss), Uni3D failures 0,
case-paired bootstrap 95% (10k).
  A  pass@1, the paper's own eval outputs (3 sampling seeds, T 0.7; averaged per case): program vs + fit.
  B  select@8, SFT-clean K=8 generations (same protocol): pass@1 / random / DINOv3 select@8 (paper) /
     DINOv3 select@8 + fit (ours) / IoU select + fit (ablation) / oracle@8.
  python test_eval.py embed            # DINOv3 scores of the K=8 test samples -> runs/dino3_test.json
  python test_eval.py pairs            # Uni3D pairs still needed -> runs/u3/test_pairs.jsonl
  python test_eval.py report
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
import testtime3d.simulate_dev as SD  # noqa: E402

SIM = ROOT / "runs/sim_test"
K8 = ROOT / "runs/k8_score"
REFS = ROOT / "test/references/references"
MODELS = {"SFT-orig": "sft_orig", "SFT-clean": "sft_clean", "TriCoder": "tricoder_seed1"}
K_ARMS = ["base"] + [f"base_s{i}" for i in range(1, 8)]
SPLIT = json.loads((ROOT / "test/split.json").read_text())
CASES = sorted(SPLIT["seen"] + SPLIT["unseen"])
UNSEEN = set(SPLIT["unseen"])


def jl(p, d=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return d


def ok(res):
    return res is not None and res.get("cd_yawmin") is not None


# ---- A: sim_test layout (the paper's eval runs) ------------------------------------------------------------
def sim_levels(cd):
    """{'raw': (res, glb, key), 'fit': ...} for one eval output; fit = v2best (falls back to v2yaw / base)."""
    b = jl(cd / "base/result.json")
    if not ok(b):
        return None
    out = {"raw": (b, cd / "base/glb/program.glb", f"{cd.parent.name}/{cd.name}/base")}
    fit = out["raw"]
    y = jl(cd / "v2yaw/result.json")
    if ok(y):
        fit = (y, cd / "v2yaw/glb/program.glb", f"{cd.parent.name}/{cd.name}/v2yaw")
    ch = jl(cd / "v2best/choice.json")
    if ch and (cd / ch["arm"] / "glb/program.glb").is_file() and ok(jl(cd / ch["arm"] / "result.json")):
        fit = (jl(cd / ch["arm"] / "result.json"), cd / ch["arm"] / "glb/program.glb", f"{cd.parent.name}/{cd.name}/{ch['arm']}")
    out["fit"] = fit
    return out


def part_a():
    rows = {}
    for name, sub in MODELS.items():
        runs = sorted(r for r in SIM.iterdir() if r.is_dir() and sub in r.name and r.name.startswith("eval_"))
        rows[name] = {c: [sim_levels(r / c) if (r / c).is_dir() else None for r in runs] for c in CASES}
    return rows


# ---- B: K=8 layout (K=8 SFT-clean) ------------------------------------------------------------------------------
FI = {a: {k: jl(K8 / a / f"fitinfo_{k}.json", {}) for k in ("v2yaw", "part", "pbox", "part16")} for a in K_ARMS}


def k8_levels(arm, case):
    d = K8 / arm / f"test__{case}"
    r = jl(d / "raw/result.json")
    if not ok(r):
        return None
    vy = FI[arm]["v2yaw"].get(f"test/{case}", FI[arm]["v2yaw"].get(case, {}))
    out = {"raw": (r, d / "raw/glb/program.glb", f"k8/{arm}/{case}/raw")}
    start, iou = out["raw"], vy.get("iou_base", -1)
    y = jl(d / "sil_v2yaw/result.json")
    if ok(y) and (d / "sil_v2yaw/glb/program.glb").is_file():
        start, iou = (y, d / "sil_v2yaw/glb/program.glb", f"k8/{arm}/{case}/sil_v2yaw"), vy.get("iou", iou)
    best = (max([FI[arm][k].get(case, {}).get("iou_in", -1) for k in ("part", "pbox", "part16")] + [iou]), start)
    for k in ("part", "pbox", "part16"):
        f = FI[arm][k].get(case, {})
        rr = jl(d / k / "result.json")
        if f.get("iou_exec") is not None and ok(rr) and (d / k / "glb/program.glb").is_file() and f["iou_exec"] > best[0]:
            best = (f["iou_exec"], (rr, d / k / "glb/program.glb", f"k8/{arm}/{case}/{k}"))
    out["fit"], out["iou"] = best[1], best[0]
    return out


def part_b(dino):
    rows = {}
    for c in CASES:
        samp = []
        for a in K_ARMS:
            lv = k8_levels(a, c)
            if lv:
                lv["dino"] = dino.get(f"k8/{a}/{c}", {}).get("best")
            samp.append(lv)
        rows[c] = samp
    return rows


def picks(samp, case):
    okk = [s for s in samp if s]
    dn = [s for s in okk if s["dino"] is not None]
    return {"pass@1": samp[0], "random": random.Random(case).choice(okk) if okk else None,
            "dino": max(dn, key=lambda s: s["dino"]) if dn else None,
            "iou": max(okk, key=lambda s: s["iou"]) if okk else None}


def load_u3():
    U = {}
    for f in list(SIM.glob("uni3d_*.jsonl")) + list(ROOT.glob("runs/uni3d_test_*.jsonl")) + list(ROOT.glob("runs/u3/uni3d_test_eval_*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("uni3d") is not None:
                U[r["key"]] = r["uni3d"]
    return U


OUT = {"A": {}, "B": {}, "cases": CASES, "unseen": sorted(UNSEEN)}  # report numbers, dumped to runs/test_report.json


def boot_t(d, n=10000):
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)]


def boot(d, n=10000):
    m, lo, hi = boot_t(d, n)
    return f"{m:+.1f} [{lo:+.1f},{hi:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("embed", "pairs", "report"))
    a = ap.parse_args()
    SD.SPLIT = "test"
    dpath = ROOT / "runs/dino3_test.json"
    if a.cmd == "embed":
        from testtime3d.dino_select import MODELS as ENC, embed
        items = [(f"k8/{arm}/{c}", c, K8 / arm / f"test__{c}" / "raw") for arm in K_ARMS for c in CASES
                 if (K8 / arm / f"test__{c}" / "raw/glb/program.glb").is_file()]
        embed(items, dpath, ENC["dinov3"])
        return
    A, B = part_a(), part_b(jl(dpath, {}))
    U = load_u3()
    if a.cmd == "pairs":
        need = {}

        def add(lv, tag, c):
            res, glb, key = lv[tag]
            if key not in U:
                need[key] = {"key": key, "gen": str(glb), "ref": str(REFS / c / "glb" / f"{c}.glb")}
        for rows in A.values():
            for c, lvs in rows.items():
                for lv in lvs:
                    if lv:
                        add(lv, "raw", c)
                        add(lv, "fit", c)
        for c, samp in B.items():
            cand = [s for s in samp if s]
            chosen = [s for s in picks(samp, c).values() if s]
            for tag in ("raw", "fit"):
                todo = [s for s in cand if s[tag][0]["cd_yawmin"] <= 0.05] + chosen
                if cand:
                    todo.append(min(cand, key=lambda s: s[tag][0]["cd_yawmin"]))
                for s in todo:
                    add(s, tag, c)
        out = ROOT / "runs/u3/test_pairs.jsonl"
        out.write_text("".join(json.dumps(v) + "\n" for v in need.values()))
        print(len(need), "pairs ->", out)
        return

    def sc(lv, tag):
        if lv is None:
            return (0, 0.0, 0, 0)
        res, _, key = lv[tag]
        u, c = U[key], res["cd_yawmin"]
        return (int(c <= 0.05 and u >= 0.33), u, int(c <= 0.01), int(c <= 0.05))

    def table(M, order, pairs_, store=None):
        if store is not None:
            store["per_case"] = {k: M[k].tolist() for k in order}
        for sub, mask in (("all", None), ("unseen", np.array([c in UNSEEN for c in CASES]))):
            if store is not None:
                store[sub] = {k: (100 * (M[k] if mask is None else M[k][mask]).mean(0)).tolist() for k in order}
                store[sub]["d"] = {f"{x} - {y}": [boot_t((M[x] - M[y] if mask is None else (M[x] - M[y])[mask])[:, j]) for j in range(4)]
                                   for x, y in pairs_}
            print(f"  [{sub}]  {'':22s} RO     Uni3D  CD<=.01 CD<=.05")
            for k in order:
                v = M[k] if mask is None else M[k][mask]
                print(f"  {k:30s} {100 * v[:, 0].mean():5.1f}  {100 * v[:, 1].mean():5.1f}  {100 * v[:, 2].mean():6.1f}  {100 * v[:, 3].mean():6.1f}")
            for x, y in pairs_:
                dx = M[x] - M[y] if mask is None else (M[x] - M[y])[mask]
                print(f"    {x} - {y}: dRO {boot(dx[:, 0])}  dUni3D {boot(dx[:, 1])}  dCD.01 {boot(dx[:, 2])}  dCD.05 {boot(dx[:, 3])}")

    print("A. pass@1, 3 sampling seeds (paper's eval outputs), 211 test problems")
    for name, rows in A.items():
        M = {t: np.array([np.mean([sc(lv, t) for lv in rows[c]], 0) for c in CASES]) for t in ("raw", "fit")}
        print(f" {name} (seeds {len(next(iter(rows.values())))})")
        OUT["A"][name] = {}
        table(M, ("raw", "fit"), (("fit", "raw"),), OUT["A"][name])
    vh_cd = {json.loads(x)["case"]: json.loads(x)["cd"] for x in (ROOT / "runs/visual_hull_test.jsonl").read_text().splitlines()}
    vh_u = {}
    for f in ROOT.glob("runs/u3/uni3d_vh_[ab].jsonl"):
        for x in f.read_text().splitlines():
            r = json.loads(x)
            vh_u[r["key"].split("/")[1]] = r.get("uni3d") or 0.0
    V = np.array([(int(vh_cd[c] is not None and vh_cd[c] <= 0.05 and vh_u.get(c, 0) >= 0.33), vh_u.get(c, 0.0),
                   int(vh_cd[c] is not None and vh_cd[c] <= 0.01), int(vh_cd[c] is not None and vh_cd[c] <= 0.05)) for c in CASES], float)
    um = np.array([c in UNSEEN for c in CASES])
    OUT["V"] = {"all": (100 * V.mean(0)).tolist(), "unseen": (100 * V[um].mean(0)).tolist(), "per_case": V.tolist()}
    print(f" visual hull (no model): RO {100 * V[:, 0].mean():.1f}  Uni3D {100 * V[:, 1].mean():.1f}  CD<=.01 {100 * V[:, 2].mean():.1f}  CD<=.05 {100 * V[:, 3].mean():.1f}")

    print("\nB. select@8, SFT-clean K=8, 211 test problems")
    M = {}
    for c in CASES:
        samp = B[c]
        p = picks(samp, c)
        cand = [s for s in samp if s]

        def ro(s, tag):
            return sc(s, tag)[0] if s[tag][0]["cd_yawmin"] <= 0.05 else 0
        OUT.setdefault("picks", {})[c] = {nm: (s["raw"][2], s["fit"][2]) if s else None for nm, s in p.items()}
        for nm, s in p.items():
            M.setdefault(nm + " (program)", []).append(sc(s, "raw"))
            M.setdefault(nm + " + fit", []).append(sc(s, "fit"))
        for tag, nm in (("raw", "oracle@8 (program)"), ("fit", "oracle@8 + fit")):
            o = max(cand, key=lambda s: (ro(s, tag), -s[tag][0]["cd_yawmin"])) if cand else None
            M.setdefault(nm, []).append(sc(o, tag))
    M = {k: np.array(v, float) for k, v in M.items()}
    table(M, ("pass@1 (program)", "pass@1 + fit", "random (program)", "random + fit", "dino (program)", "dino + fit",
              "iou (program)", "iou + fit", "oracle@8 (program)", "oracle@8 + fit"),
          (("dino + fit", "dino (program)"), ("dino + fit", "pass@1 (program)"), ("dino (program)", "pass@1 (program)"),
           ("iou + fit", "dino + fit")), OUT["B"])
    VV = {"visual hull": V}
    for nm in ("dino + fit",):
        print(f"    {nm} - visual hull: dRO {boot(M[nm][:, 0] - VV['visual hull'][:, 0])}  dUni3D {boot(M[nm][:, 1] - VV['visual hull'][:, 1])}"
              f"  dCD.01 {boot(M[nm][:, 2] - VV['visual hull'][:, 2])}")
        OUT["B"]["dinofit_minus_vh"] = [boot_t(M[nm][:, j] - V[:, j]) for j in range(4)]
    (ROOT / "runs/test_report.json").write_text(json.dumps(OUT))


if __name__ == "__main__":
    main()
