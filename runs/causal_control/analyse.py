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
LOADS = ["0.3", "0.6", "1", "1.5", "2"]
TREAT, CTRL, YEN, RULE, BWD = "gtn_treatment", "gtn_control", "yen_filter", "min_sum_util", "bw_pruned_dijkstra"
CTRL_SEEDS = range(5)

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
    return 1.0 - float(np.mean(v)), len(c), len(v)


def paired(rows, better, worse, keep):

    a, b = cells(rows, better, keep), cells(rows, worse, keep)
    ga, gb = [], []
    for k in sorted(set(a) & set(b)):
        shared = sorted(set(a[k]) & set(b[k]))
        ga.append([a[k][i] for i in shared])
        gb.append([b[k][i] for i in shared])
    iv = stats.paired_difference(ga, gb, resamples=10_000, level=0.95)
    return {"delta": iv.point, "low": iv.low, "high": iv.high,
            "excludes_zero": bool(iv.low > 0 or iv.high < 0),
            "n_seeds": iv.n_seeds, "n_items": iv.n_items}


def fmt(p):
    return f"{p['delta']:+.4f} [{p['low']:+.4f}, {p['high']:+.4f}] ({p['n_seeds']} seeds, {p['n_items']} items)"


results = {"loads": {}}
ALL = range(10)
for L in LOADS:
    path = os.path.join(ROOT, "eval", f"load_{L}", "requests.parquet")
    rows = runlog.read(path).to_dict("records")
    res = {"blocking_10": {}, "blocking_ctrl5": {}}
    for m in (YEN, RULE, BWD, TREAT):
        res["blocking_10"][m] = blocking(rows, m, ALL)[0]
    for m in (YEN, RULE, BWD, TREAT, CTRL):
        res["blocking_ctrl5"][m] = blocking(rows, m, CTRL_SEEDS)[0]
    res["choice_treatment"] = paired(rows, TREAT, YEN, ALL)
    res["treatment_vs_rule"] = paired(rows, TREAT, RULE, ALL)
    res["rule_vs_yen"] = paired(rows, RULE, YEN, ALL)
    res["choice_control_5"] = paired(rows, CTRL, YEN, CTRL_SEEDS)
    res["choice_treatment_5"] = paired(rows, TREAT, YEN, CTRL_SEEDS)
    res["treatment_vs_control_5"] = paired(rows, TREAT, CTRL, CTRL_SEEDS)
    results["loads"][L] = res

    print(f"\n=== USNET, load {L} ===")
    print(f"blocking, 10 eval seeds x 2000: " + "  ".join(
        f"{m} {v:.4f}" for m, v in res["blocking_10"].items()))
    print(f"blocking, eval seeds 0-4      : " + "  ".join(
        f"{m} {v:.4f}" for m, v in res["blocking_ctrl5"].items()))
    print(f"  choice term, treatment  (B_yen - B_T)      : {fmt(res['choice_treatment'])}")
    print(f"  treatment vs rule       (B_rule - B_T)     : {fmt(res['treatment_vs_rule'])}")
    print(f"  rule vs first candidate (B_yen - B_rule)   : {fmt(res['rule_vs_yen'])}")
    print(f"  choice term, control    (B_yen - B_C), 0-4 : {fmt(res['choice_control_5'])}")
    print(f"  choice term, treatment  (B_yen - B_T), 0-4 : {fmt(res['choice_treatment_5'])}")
    print(f"  treatment vs control    (B_C - B_T),   0-4 : {fmt(res['treatment_vs_control_5'])}")


p = results["loads"]["0.6"]["choice_treatment"]
supported = p["delta"] > 0 and p["low"] > 0
results["primary"] = {"load": 0.6, **p, "supported": supported}
print("\n=== PRIMARY (pre-registered) ===")
print(f"C_T at load 0.6 = {fmt(p)}")
print("verdict: " + ("SUPPORTED: the reward changes make the learned choice useful"
                     if supported else
                     "NOT SUPPORTED: the reward changes do not rescue the learned choice"))


print("\n=== validation blocking during training (wax30_val, pooled loads) ===")
results["training"] = {}
for arm in ("treatment", "control"):
    hists = []
    for f in sorted(glob.glob(os.path.join(ROOT, arm, "seed*", "history.json"))):
        h = json.load(open(f))
        h = h.get("history", []) if isinstance(h, dict) else h
        hists.append({int(e["episode"]): float(e["blocking"]) for e in h if "blocking" in e})
    if not hists:
        continue
    eps = sorted(set.intersection(*[set(h) for h in hists]))
    mean = [float(np.mean([h[e] for h in hists])) for e in eps]
    sd = [float(np.std([h[e] for h in hists], ddof=1)) if len(hists) > 1 else 0.0 for e in eps]
    first_last = [h[eps[-1]] - h[eps[0]] for h in hists]
    slope, r = (np.polyfit(eps, mean, 1)[0], float(np.corrcoef(eps, mean)[0, 1])) if len(eps) > 2 else (np.nan, np.nan)
    try:
        from scipy.stats import pearsonr, ttest_1samp, wilcoxon
        p_slope = float(pearsonr(eps, mean).pvalue)
        p_t = float(ttest_1samp(first_last, 0.0).pvalue)
        p_w = float(wilcoxon(first_last).pvalue)
    except Exception:
        p_slope = p_t = p_w = float("nan")
    worse = sum(1 for d in first_last if d > 0)
    results["training"][arm] = {"episodes": eps, "mean": mean, "sd": sd,
                                "slope_per_episode": float(slope), "r": r, "p_slope": p_slope,
                                "first_to_last_mean": float(np.mean(first_last)),
                                "first_to_last_sd": float(np.std(first_last, ddof=1)) if len(first_last) > 1 else 0.0,
                                "p_t": p_t, "p_wilcoxon": p_w,
                                "seeds_worse": worse, "n_seeds": len(hists)}
    print(f"{arm}: {len(hists)} seeds")
    print("  ep   " + " ".join(f"{e:>6d}" for e in eps))
    print("  mean " + " ".join(f"{m:6.4f}" for m in mean))
    print("  sd   " + " ".join(f"{s:6.4f}" for s in sd))
    print(f"  OLS slope {slope:.2e}/episode (r = {r:.2f}, p = {p_slope:.3f}); "
          f"first-to-last {np.mean(first_last):+.4f} +/- {np.std(first_last, ddof=1) if len(first_last) > 1 else 0:.4f} "
          f"(t p = {p_t:.3f}, Wilcoxon p = {p_w:.3f}); {worse} of {len(hists)} seeds got worse")

OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results.json")
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=2)
print(f"\nwrote {OUT}")
