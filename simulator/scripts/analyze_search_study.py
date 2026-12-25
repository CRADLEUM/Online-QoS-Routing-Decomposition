import argparse, json
from pathlib import Path
import numpy as np

PRIMARY = [("P1", "rule_32_8", "exact_inv"), ("P2", "rule_32_32", "exact_inv"),
           ("P3", "rule_32_32", "two_step"), ("P4", "gtn_treatment", "rule_32_8")]
FAMILIES = ["usnet", "wax100", "ba100", "wax200", "ba200"]
REFERENCES = ["first", "rule_32_8", "rule_32_32", "two_step", "exact_inv"]
CAUSES = ["impossible", "load", "missed"]


def interval(d, rng, draws=20000):
    d = np.asarray(d)
    means = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    return [float(x) for x in np.quantile(means, [.025, .975])]


def signflip(d, rng, flips=1_000_000):
    d = np.asarray(d); obs = abs(d.mean()); hit = 0
    for _ in range(flips // 100_000):
        s = rng.integers(0, 2, (100_000, len(d)), dtype=np.int8) * 2 - 1
        hit += int((np.abs(s @ d) / len(d) >= obs - 1e-12).sum())
    return (hit + 1) / (flips + 1)


def holm(ps):
    order, out, top = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - rank) * ps[i])); out[i] = float(top)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--to", required=True)
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args(); out = Path(a.out)
    tasks = json.loads((out / "plan.json").read_text())["tasks"]
    rows = [json.loads(p.read_text()) for p in sorted((out / "logs").glob("*.json"))]
    if not a.partial:
        check = json.loads((out / "verification.json").read_text())
        assert len(rows) == len(tasks) == check["verified"] and not check["failed"]
        ties = json.loads((out / "ties.json").read_text())
        assert ties["different_paths"] == check["different_paths"] and ties["compared"] == check["compared_with_earlier"]
        assert ties["first_differ"] == 0 and ties["exact_ties"] == ties["rule_differ"]
    have = {(r["study"], r["case"], r["method"], r["unit"]) for r in rows}
    rows += [r for r in json.loads((out / "earlier_causes.json").read_text())
             if (r["study"], r["case"], r["method"], r["unit"]) not in have]
    for r in rows:
        r["group"] = {"A": "saved", "D": "saved", "B": "fresh", "C": "busy"}[r["study"]]
    cell = {}
    for r in rows:
        cell.setdefault((r["group"], r["case"], r["method"]), {})[r["unit"]] = r
    methods, contrasts, rng = [], [], np.random.default_rng(20261222)
    for (group, case, method), units in sorted(cell.items()):
        us = sorted(units); c = [units[u]["counts"] for u in us]
        rec = dict(group=group, case=case, method=method, units=us, blocking=float(np.mean([units[u]["blocking"] for u in us])),
                   per_unit=[units[u]["blocking"] for u in us], requests=sum(x["n"] for x in c))
        for k in CAUSES:
            rec[k] = float(np.mean([x[k] / x["n"] for x in c]))
        rec["avoidable"] = rec["load"] + rec["missed"]
        for k in ("active", "utilization"):
            if k in units[us[0]]:
                rec[k] = float(np.mean([units[u][k] for u in us]))
        methods.append(rec)
        for ref in REFERENCES:
            other = cell.get((group, case, ref))
            if ref == method or not other:
                continue
            both = [u for u in us if u in other]
            if len(both) < 2:
                continue
            d = [units[u]["blocking"] - other[u]["blocking"] for u in both]
            contrasts.append(dict(group=group, case=case, method=method, minus=ref, units=len(both), mean=float(np.mean(d)),
                                  interval=interval(d, rng), above_zero=int(sum(x > 1e-12 for x in d)),
                                  equal=int(sum(abs(x) <= 1e-12 for x in d))))
    primary = []
    for tag, m, ref in PRIMARY:
        for fam in FAMILIES:
            x, y = cell.get(("fresh", fam, m), {}), cell.get(("fresh", fam, ref), {})
            both = sorted(set(x) & set(y))
            if a.partial and len(both) < 2:
                continue
            assert a.partial or len(both) == 30
            d = [x[u]["blocking"] - y[u]["blocking"] for u in both]
            primary.append(dict(tag=tag, case=fam, method=m, minus=ref, units=len(both), mean=float(np.mean(d)),
                                interval=interval(d, rng), p=signflip(d, rng), above_zero=int(sum(v > 1e-12 for v in d))))
    for r, q in zip(primary, holm([r["p"] for r in primary])):
        r["p_holm"] = q; r["supported"] = q < .05 and r["interval"][0] > 0
    Path(a.to).write_text(json.dumps(dict(partial=a.partial, methods=methods, contrasts=contrasts, primary=primary), indent=1) + "\n")
    print(len(rows), "trajectories,", len(contrasts), "contrasts")
    for r in primary:
        print(r["tag"], r["case"], r["units"], f"{r['mean']:+.4f} [{r['interval'][0]:+.4f},{r['interval'][1]:+.4f}] p={r['p_holm']:.2g} {r['above_zero']} {'supported' if r['supported'] else 'NOT supported'}")
