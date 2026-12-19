import csv
import os
import sys

SIM = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "simulator")
sys.path.insert(0, SIM)
from gtnq import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval")
ARMS = ["gtn_nsfnet", "gtn_wax", "gtn_ba"]
REF, RULE = "yen_filter", "min_sum_util"
TRAINED_ON = {"gtn_nsfnet": "one 14-node reference WAN",
              "gtn_wax": "Waxman 30/60/100",
              "gtn_ba": "Barabasi-Albert 30/60/100"}
IN_FAMILY = {"wax200": "gtn_wax", "ba200": "gtn_ba", "cogentco": None}


def load(topo):
    path = os.path.join(ROOT, topo, "requests.csv")
    if not os.path.exists(path):
        return None
    per = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            per.setdefault(row["method"], {}).setdefault(row["seed"], {})[
                row["request_idx"]] = int(row["admitted"] == "True")
    return per


def groups(per, a, b):

    ga, gb = [], []
    for seed in sorted(set(per[a]) & set(per[b])):
        keys = sorted(set(per[a][seed]) & set(per[b][seed]), key=int)
        ga.append([per[a][seed][k] for k in keys])
        gb.append([per[b][seed][k] for k in keys])
    return ga, gb


def blocking(per, m):
    adm = tot = 0
    for seed, d in per[m].items():
        adm += sum(d.values())
        tot += len(d)
    return 1.0 - adm / tot


def main():
    any_run = False
    for topo in ("wax200", "ba200", "cogentco"):
        per = load(topo)
        if per is None:
            print(f"== {topo}: not run yet")
            continue
        any_run = True
        fam = IN_FAMILY[topo]
        print(f"\n== {topo}    in-family arm: "
              f"{fam if fam else 'none -- real carrier, out-of-family for all'}")
        blk = {m: blocking(per, m) for m in per}
        for m in sorted(blk, key=blk.get):
            tag = ""
            if m in ARMS:
                tag = ("  <- IN-FAMILY" if m == fam else "  <- out-of-family")
            print(f"   {m:<20}{blk[m]:.4f}{tag}")
        print("   " + "-" * 76)
        for arm in ARMS:
            if arm not in per:
                continue
            ga, gb = groups(per, arm, REF)
            iv = stats.paired_difference(ga, gb)
            ra, rb = groups(per, arm, RULE)
            iv2 = stats.paired_difference(ra, rb)
            s1 = "SIG" if (iv.low > 0 or iv.high < 0) else "ns "
            s2 = "SIG" if (iv2.low > 0 or iv2.high < 0) else "ns "
            print(f"   {arm:<11} vs enumerator {iv.point:+.4f} "
                  f"[{iv.low:+.4f},{iv.high:+.4f}] {s1}"
                  f"   vs rule {iv2.point:+.4f} [{iv2.low:+.4f},{iv2.high:+.4f}] {s2}")
        print(f"   (seeds={iv.n_seeds}, paired items per arm={iv.n_items})")
    if any_run:
        print("\ntrained on: " + "; ".join(f"{k} = {v}" for k, v in TRAINED_ON.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
