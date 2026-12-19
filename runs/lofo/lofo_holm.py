import csv, os, sys
SIM = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "simulator")
sys.path.insert(0, SIM)
from gtnq import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval")
ARMS = ["gtn_nsfnet", "gtn_wax", "gtn_ba"]
REF, RULE = "yen_filter", "min_sum_util"
TOPOS = ["wax200", "ba200", "cogentco"]

def load(topo):

    per = {}
    with open(os.path.join(ROOT, topo, "requests.csv")) as fh:
        for r in csv.DictReader(fh):
            per.setdefault(r["method"], {}).setdefault(int(r["seed"]), {})[
                int(r["request_idx"])] = int(r["admitted"] == "True")
    out = {}
    for m, seeds in per.items():
        out[m] = {s: [v for _, v in sorted(d.items())] for s, d in seeds.items()}
    return out

def groups(per, m):
    return [per[m][s] for s in sorted(per[m])]

def flat(per, m):
    return [v for s in sorted(per[m]) for v in per[m][s]]

rows, pvals = [], {}
for topo in TOPOS:
    per = load(topo)
    for arm in ARMS:
        for ref, tag in ((REF, "enum"), (RULE, "rule")):
            iv = stats.paired_difference(groups(per, arm), groups(per, ref))
            mc = stats.mcnemar(flat(per, arm), flat(per, ref))
            key = f"{topo}:{arm}:{tag}"
            pvals[key] = mc.p_value
            rows.append((key, topo, arm, tag, iv, mc))

dec = stats.holm(pvals)
print(f"{'comparison':34s} {'diff':>9s}  {'95% CI':>20s}  {'b':>5s} {'c':>5s} "
      f"{'p':>10s} {'p_holm':>10s}  verdict")
for key, topo, arm, tag, iv, mc in rows:
    d = dec[key]
    adj = d["threshold"]
    rej = d["reject"]
    print(f"{key:34s} {iv.point:+9.4f}  [{iv.low:+8.4f},{iv.high:+8.4f}]  "
          f"{mc.b:5d} {mc.c:5d} {mc.p_value:10.3g} "
          f"{adj if not isinstance(adj,float) else format(adj,'10.3g')}  "
          f"{'SIG' if rej else 'ns'}")
print()
print("family size:", len(pvals))
