from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(os.path.dirname(os.path.dirname(HERE)), "simulator")
sys.path.insert(0, SIM)
from gtnq import config as config_mod
from gtnq import runlog, stats
from gtnq.runner import seeds_for

ROOT = sys.argv[1]
EVAL = sys.argv[3] if len(sys.argv) > 3 else "eval_ablation"
LOADS = ["0.3", "0.6", "1", "1.5", "2"]
TREAT, CTRL, NOSH = "gtn_treatment", "gtn_control", "gtn_noshape"
YEN, RULE, BWD = "yen_filter", "min_sum_util", "bw_pruned_dijkstra"
S5, S10 = range(5), range(10)

cfg = config_mod.load(os.path.join(SIM, "configs/e4_online.yaml"), [])
seed_index = {s: i for i, s in enumerate(seeds_for(cfg))}


def cells(rows, method, keep):
    out: dict[int, dict[int, float]] = {}
    for r in rows:
        if r["method"] != method or r["topology"] != "usnet":
            continue
        k = seed_index[int(r["seed"])]
        if k not in keep:
            continue
        adm = r.get("admitted")
        adm = r.get("satisfied") if adm is None else adm
        out.setdefault(k, {})[int(r["request_idx"])] = 1.0 if bool(adm) else 0.0
    return out


def blocking(rows, method, keep):
    c = cells(rows, method, keep)
    v = [x for k in c for x in c[k].values()]
    return 1.0 - float(np.mean(v)) if v else float("nan")


def paired(rows, better, worse, keep):

    a, b = cells(rows, better, keep), cells(rows, worse, keep)
    ga, gb = [], []
    for k in sorted(set(a) & set(b)):
        shared = sorted(set(a[k]) & set(b[k]))
        ga.append([a[k][i] for i in shared])
        gb.append([b[k][i] for i in shared])
    iv = stats.paired_difference(ga, gb, resamples=10_000, level=0.95)
    return {"delta": iv.point, "low": iv.low, "high": iv.high,
            "positive": bool(iv.low > 0 and iv.point > 0),
            "negative": bool(iv.high < 0 and iv.point < 0),
            "n_seeds": iv.n_seeds, "n_items": iv.n_items}


def fmt(p):
    return f"{p['delta']:+.4f} [{p['low']:+.4f}, {p['high']:+.4f}] ({p['n_seeds']} seeds, {p['n_items']} items)"


results = {"loads": {}, "reproduction": {}}


print("=== reproduction check (10 eval seeds; must match the causal-control eval) ===")
repro_ok = True
for L in LOADS:
    old_p = os.path.join(ROOT, "eval", f"load_{L}", "requests.parquet")
    new_p = os.path.join(ROOT, EVAL, f"load_{L}", "requests.parquet")
    old = runlog.read(old_p).to_dict("records")
    new = runlog.read(new_p).to_dict("records")
    row = {}
    for m in (YEN, RULE, TREAT):
        o, n = blocking(old, m, S10), blocking(new, m, S10)
        row[m] = {"old": o, "new": n, "match": bool(abs(o - n) < 1e-12)}
        repro_ok &= row[m]["match"]
    results["reproduction"][L] = row
    print(f"load {L}: " + "  ".join(
        f"{m} {v['old']:.4f}->{v['new']:.4f}{'' if v['match'] else ' MISMATCH'}" for m, v in row.items()))
print("reproduction: " + ("OK" if repro_ok else "MISMATCH: report before reading the ablation"))
results["reproduction_ok"] = repro_ok


for L in LOADS:
    rows = runlog.read(os.path.join(ROOT, EVAL, f"load_{L}", "requests.parquet")).to_dict("records")
    res = {"blocking_5": {m: blocking(rows, m, S5) for m in (YEN, RULE, BWD, TREAT, CTRL, NOSH)}}
    res["A_yen_minus_noshape"] = paired(rows, NOSH, YEN, S5)
    res["S_noshape_minus_treatment"] = paired(rows, TREAT, NOSH, S5)
    res["N_control_minus_noshape"] = paired(rows, NOSH, CTRL, S5)
    res["R_rule_minus_noshape"] = paired(rows, NOSH, RULE, S5)
    results["loads"][L] = res
    print(f"\n=== USNET, load {L}, eval seeds 0-4 ===")
    print("blocking: " + "  ".join(f"{m} {v:.4f}" for m, v in res["blocking_5"].items()))
    print(f"  A  B_yen - B_noshape        : {fmt(res['A_yen_minus_noshape'])}")
    print(f"  S  B_noshape - B_treatment  : {fmt(res['S_noshape_minus_treatment'])}")
    print(f"  N  B_control - B_noshape    : {fmt(res['N_control_minus_noshape'])}")
    print(f"  R  B_rule - B_noshape       : {fmt(res['R_rule_minus_noshape'])}")


A = results["loads"]["0.6"]["A_yen_minus_noshape"]
S = results["loads"]["0.6"]["S_noshape_minus_treatment"]
if A["positive"] and not S["positive"]:
    case = 1
    reading = ("The credit fix with burn-in is enough to make the learned choice useful; "
               + ("the pressure reward hurt." if S["negative"] else
                  "the pressure reward adds no detectable gain."))
elif A["positive"] and S["positive"]:
    case, reading = 2, ("Both help: the credit fix alone makes the learned choice useful, "
                        "and the pressure reward adds more.")
elif S["positive"]:
    case, reading = 3, ("The credit fix alone does not make the learned choice useful; the gain "
                        "needs the pressure reward, which carries the rule's own signal.")
else:
    case, reading = 4, ("Inconclusive: report the bundle only; the ablation could not separate the parts.")
results["primary"] = {"load": 0.6, "A": A, "S": S, "case": case, "reading": reading}
print("\n=== PRIMARY (ablation pre-registration) ===")
print(f"A at load 0.6 = {fmt(A)}")
print(f"S at load 0.6 = {fmt(S)}")
print(f"case {case}: {reading}")


print("\n=== validation blocking during training (wax30_val, pooled loads) ===")
results["training"] = {}
for arm in ("noshape",):
    hists = []
    for f in sorted(glob.glob(os.path.join(ROOT, arm, "seed*", "history.json"))):
        h = json.load(open(f))
        h = h.get("history", []) if isinstance(h, dict) else h
        hists.append({int(e["episode"]): float(e["blocking"]) for e in h if "blocking" in e})
    if not hists:
        print(f"{arm}: no histories found")
        continue
    eps = sorted(set.intersection(*[set(h) for h in hists]))
    mean = [float(np.mean([h[e] for h in hists])) for e in eps]
    first_last = [h[eps[-1]] - h[eps[0]] for h in hists]
    slope = float(np.polyfit(eps, mean, 1)[0]) if len(eps) > 2 else float("nan")
    try:
        from scipy.stats import pearsonr, wilcoxon
        p_slope = float(pearsonr(eps, mean).pvalue)
        p_w = float(wilcoxon(first_last).pvalue)
    except Exception:
        p_slope = p_w = float("nan")
    worse = sum(1 for d in first_last if d > 0)
    results["training"][arm] = {"episodes": eps, "mean": mean, "slope_per_episode": slope,
                                "p_slope": p_slope, "first_to_last_mean": float(np.mean(first_last)),
                                "p_wilcoxon": p_w, "seeds_worse": worse, "n_seeds": len(hists)}
    print(f"{arm}: {len(hists)} seeds")
    print("  ep   " + " ".join(f"{e:>6d}" for e in eps))
    print("  mean " + " ".join(f"{m:6.4f}" for m in mean))
    print(f"  OLS slope {slope:.2e}/episode (p = {p_slope:.3f}); first-to-last {np.mean(first_last):+.4f} "
          f"(Wilcoxon p = {p_w:.3f}); {worse} of {len(hists)} seeds got worse")

OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "ablation_results.json")
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)
print(f"\nwrote {OUT}")
