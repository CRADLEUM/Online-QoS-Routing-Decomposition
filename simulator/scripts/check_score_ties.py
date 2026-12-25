import argparse, csv, gzip, json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
import verify_search_study as V


def one(out, t):
    stem = t["id"].replace("/", "__")
    trace = V.trace_of(V.at(out, t["trace"]))
    with gzip.open(Path(out) / "logs" / (stem + ".csv.gz"), "rt", newline="") as f:
        new = [x["path"] for x in csv.DictReader(f)]
    name = {"first": "yen_filter", "rule_32_8": "min_sum_util"}[t["method"]]
    with gzip.open(V.old_log(t["case"], name, t["unit"]), "rt", newline="") as f:
        old = [x["path"] if x["admitted"] == "True" else "" for x in csv.DictReader(f)]
    assert len(trace) == len(new) == len(old)
    kept = [i for i, r in enumerate(trace) if r["arrival"] >= t["burn"]]
    ans = dict(id=t["id"], case=t["case"], method=t["method"], paths=sum(a != b for a, b in zip(new, old)),
               decisions=sum((a == "") != (b == "") for a, b in zip(new, old)),
               new=sum(new[i] == "" for i in kept) / len(kept), old=sum(old[i] == "" for i in kept) / len(kept), tie=None)
    if not ans["paths"]:
        return ans
    net = V.Net(V.at(out, t["graph"])); free = {l: Fraction(c) for l, c in net.cap.items()}; hold = []
    links = lambda p: [net.edge[int(a), int(b)][2] for a, b in zip(p.split("-"), p.split("-")[1:])]
    for r, a, b in zip(trace, new, old):
        for end, ls, bw in [h for h in hold if h[0] <= r["arrival"]]:
            for l in ls:
                free[l] += bw
        hold = [h for h in hold if h[0] > r["arrival"]]
        if a != b:
            ans["tie"] = bool(a and b) and sum(1 / free[l] for l in links(a)) == sum(1 / free[l] for l in links(b))
            return ans
        if a:
            bw = Fraction(r["bandwidth"])
            for l in links(a):
                free[l] -= bw
            hold.append((r["arrival"] + r["duration"], links(a), bw))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); out = Path(a.out)
    tasks = [t for t in json.loads((out / "plan.json").read_text())["tasks"] if t["study"] == "A" and t["method"] in ("first", "rule_32_8")]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, [str(out)] * len(tasks), tasks))
    differ = [r for r in rows if r["paths"]]
    shift = {}
    for r in rows:
        shift.setdefault((r["case"], r["method"]), []).append(r["new"] - r["old"])
    total = dict(compared=len(rows), first_runs=sum(r["method"] == "first" for r in rows), first_differ=sum(r["method"] == "first" for r in differ),
                 rule_runs=sum(r["method"] == "rule_32_8" for r in rows), rule_differ=sum(r["method"] == "rule_32_8" for r in differ),
                 different_paths=sum(r["paths"] for r in rows), exact_ties=sum(r["tie"] is True for r in differ),
                 decisions_changed_runs=sum(r["decisions"] > 0 for r in rows), decisions_changed=sum(r["decisions"] for r in rows),
                 max_run_shift=max(abs(r["new"] - r["old"]) for r in rows), max_case_shift=max(abs(sum(v) / len(v)) for v in shift.values()))
    (out / "ties.json").write_text(json.dumps(dict(total, runs=differ), indent=1) + "\n")
    print(json.dumps(total, indent=1))
