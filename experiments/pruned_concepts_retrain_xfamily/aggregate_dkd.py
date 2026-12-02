#!/usr/bin/env python
"""d_k estimated on the training split (disjoint pool), the paper's ranking: over-K table for DCBM, LF-CBM
and PCBM on CUB and ImageNet. Robust arm = dkd<K> (dknd<K>, the relative shift, for PCBM on CUB); random = rand<K>;
test-split arm dk<K> / dkn<K> for comparison. Deployed = results/cub/<fam>/deployed.json on CUB and the deployed
heads of the paper on ImageNet (PCBM = model_mmL_seed0).
Writes results/dkd/{over_k_dkd.csv, summary_dkd.md} with the plateau (sizes above the deployed head on corrupted images)."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; RES = HERE / "results"; OUT = RES / "dkd"; OUT.mkdir(parents=True, exist_ok=True)
KS = {("cub", "dcbm"): [128, 256, 384, 512, 640, 768, 896], ("cub", "lfcbm"): [41, 82, 123, 164, 206, 247, 288], ("cub", "pcbm"): [14, 28, 42, 56, 70, 84, 98],
      ("imagenet", "dcbm"): [200, 400, 800, 1200, 1600], ("imagenet", "lfcbm"): [400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000],
      ("imagenet", "pcbm"): [400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000]}
KFULL = {"dcbm": {"cub": 1024, "imagenet": 2048}, "lfcbm": {"cub": 329, "imagenet": 4589}, "pcbm": {"cub": 112, "imagenet": 4589}}
REL = {("cub", "pcbm")}          # relative shift d~_k (dkn / dknd arms)
IMN_DEP = {"dcbm": (0.6977, 0.4513), "lfcbm": (0.7548, 0.5320), "pcbm": (0.7212, 0.4972)}
NAME = {"dcbm": "DCBM", "lfcbm": "LF-CBM", "pcbm": "PCBM"}

def runs(ds, fam):
    """{(arm, seed): (clean, corrupt_sev3)}"""
    out = {}
    if ds == "cub":
        for p in (RES / ds / fam / "runs").glob("*.json"):
            r = json.loads(p.read_text()); out[(r["arm"], int(r["seed"]))] = (r["clean"], r["corrupt_sev3"])
    elif fam == "dcbm":
        for f in ("eval_results.jsonl", "eval_results_vast.jsonl"):
            for l in (REPO / "experiments/imagenet_pruned_bank_deployed_retrain" / f).read_text().splitlines():
                r = json.loads(l); out.setdefault((r["arm"], int(r["seed"])), (r["clean"], r["corrupt_mean"]))
    else:
        sub = {"lfcbm": "lfcbm", "pcbm": "pcbm_mmL"}[fam]
        for p in (REPO / "experiments/imagenet_pruned_concepts_family_retrain/runs" / sub).glob("*.json"):
            r = json.loads(p.read_text()); out[(r["arm"], int(r["seed"]))] = (r["clean"], r["corrupt_sev3"])
    return out

def deployed(ds, fam):
    if ds == "imagenet" and fam in IMN_DEP: return IMN_DEP[fam]
    d = json.loads((RES / ds / fam / "deployed.json").read_text()); return float(d["clean"]), float(d["corrupt_by_sev"]["3"])

def mean_arm(R, arm):
    v = [R[k] for k in R if k[0] == arm]
    return (np.mean([a for a, _ in v]), np.mean([b for _, b in v]), len(v)) if v else (np.nan, np.nan, 0)

rows, md = [], ["# Train-split d_k over K (robust = dkd / dknd arms), aggregate_dkd.py\n"]
for (ds, fam), ks in KS.items():
    R = runs(ds, fam); dc, dk_ = deployed(ds, fam); rob = "dknd" if (ds, fam) in REL else "dkd"; test = "dkn" if (ds, fam) in REL else "dk"
    tab = []
    for K in ks:
        rc, rk, n = mean_arm(R, f"{rob}{K}"); tc, tk, nt = mean_arm(R, f"{test}{K}"); xc, xk, nr = mean_arm(R, f"rand{K}")
        tab.append(dict(dataset=ds, model=NAME[fam], K=K, share=round(K / KFULL[fam][ds], 2), n_seeds=n, clean=rc, corr=rk, d_clean=(rc - dc) * 100, d_corr=(rk - dk_) * 100,
                        rand_clean=xc, rand_corr=xk, rob_minus_rand=(rk - xk) * 100, test_corr=tk, test_minus_rob=(tk - rk) * 100))
    t = pd.DataFrame(tab); have = t[t.n_seeds > 0]
    plat = have.K[have.d_corr > 0].tolist(); kstar = int(have.loc[have["corr"].idxmax(), "K"]) if len(have) else None
    md.append(f"\n## {ds} {NAME[fam]} (K_full {KFULL[fam][ds]}, deployed {dc*100:.2f} / {dk_*100:.2f}, robust arm {rob})\n")
    md.append(t.round(2).to_string(index=False)); md.append(f"\nplateau {plat}  K_min {plat[0] if plat else None}  K* {kstar}  missing sizes {t.K[t.n_seeds == 0].tolist()}\n")
    for r in tab: r.update(plateau=str(plat), kmin=plat[0] if plat else None, kstar=kstar)
    rows += tab
pd.DataFrame(rows).to_csv(OUT / "over_k_dkd.csv", index=False); (OUT / "summary_dkd.md").write_text("\n".join(md)); print("\n".join(md))
