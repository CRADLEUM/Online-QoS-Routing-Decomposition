import csv, json, sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "search_study", HERE / "generated_tables"
SYN, CAR = ["wax200", "ba200", "ba500", "wax500"], ["tatanld", "gtsce", "colt", "uscarrier", "cogentco", "kdl"]
FIXED = ["usnet_load_0.6"] + SYN + CAR
LOADS = ["0.3", "0.6", "1", "1.5", "2"]
FRESH = ["usnet", "wax100", "ba100", "wax200", "ba200"]
TIMED = ["usnet_load_0.6"] + SYN + ["cogentco", "kdl"]
NAME = {"pruned": "Single path", "first": "First feasible", "rule_8_8": "List rule 8/8", "rule_32_8": "List rule 32/8",
        "rule_32_32": "List rule 32/32", "rule_64_8": "List rule 64/8", "rule_64_64": "List rule 64/64",
        "rule_128_128": "List rule 128/128", "plain": "One-pass search", "two_step": "Two-step search",
        "exact_delay": "Exact minimum delay", "exact_inv": "Exact search", "least_loaded": "Least loaded",
        "gtn_control": "Learned (NSFNET, original)", "gtn_treatment": "Learned (NSFNET, revised)",
        "gtn_treatment_nr": "Learned (NSFNET, revised), no reject", "gtn_ba": "Learned (BA, original)",
        "gtn_wax": "Learned (Waxman, original)", "rule_plain": "List rule 32/8, plain generator"}
CASE = {"usnet_load_0.6": "USNET", "wax200": r"\textsc{wax200}", "ba200": r"\textsc{ba200}", "ba500": r"\textsc{ba500}",
        "wax500": r"\textsc{wax500}", "tatanld": "TataNld", "gtsce": "GtsCe", "colt": "Colt", "uscarrier": "UsCarrier",
        "cogentco": "Cogentco", "kdl": "Kdl"}


def fix(x, places):
    return format(Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP), "f")


def signed(x, places=2):
    s = fix(x, places)
    return "0." + "0" * places if float(s) == 0 else "$" + ("+" if float(s) > 0 else "-") + s.lstrip("-") + "$"


cell = defaultdict(dict)
with open(SRC / "runs.csv", newline="") as f:
    for r in csv.DictReader(f):
        n = int(r["requests"])
        rec = {k: 100 * int(r[k]) / n for k in ("impossible", "load", "missed")}
        rec["blocking"] = 100 * (1 - int(r["admitted"]) / n)
        rec["avoidable"] = rec["load"] + rec["missed"]
        for k in ("active", "utilization"):
            rec[k] = float(r[k]) if r[k] else None
        cell[r["group"], r["case"], r["method"]][int(r["unit"])] = rec
study = json.loads((SRC / "search_study.json").read_text())
CI = {(c["group"], c["case"], c["method"], c["minus"]): c for c in study["contrasts"]}


def mean(g, c, m, k="blocking", units=None):
    x = cell[g, c, m]
    us = sorted(x) if units is None else units
    return st.mean(x[u][k] for u in us)


def gap(g, c, m, ref):
    x, y = cell[g, c, m], cell[g, c, ref]
    both = sorted(set(x) & set(y))
    return st.mean(x[u]["blocking"] - y[u]["blocking"] for u in both)


def write(name, rows):
    (OUT / f"search_{name}_rows.tex").write_text("".join(" & ".join(r) + r" \\" + "\n" for r in rows))


def blocks(g, cases, methods):
    return [[NAME[m]] + [fix(mean(g, c, m), 1) if cell.get((g, c, m)) else "" for c in cases] for m in methods]


def main():
    values = {}
    for (g, c, m), x in list(cell.items()):
        values[f"{g}/{c}/{m}"] = fix(mean(g, c, m), 1)
        for k in ("impossible", "load", "missed", "avoidable"):
            values[f"{k[:3]}/{g}/{c}/{m}"] = fix(mean(g, c, m, k), 1)
    for (g, c, m, ref), r in CI.items():
        values[f"gap/{g}/{c}/{m}-{ref}"] = fix(abs(100 * r["mean"]), 2)
        values[f"ci/{g}/{c}/{m}-{ref}"] = f"[{signed(100 * r['interval'][0])[1:-1] if signed(100 * r['interval'][0])[0] == '$' else '0.00'}, " \
                                         f"{signed(100 * r['interval'][1])[1:-1] if signed(100 * r['interval'][1])[0] == '$' else '0.00'}]"
        values[f"wins/{g}/{c}/{m}-{ref}"] = str(r["above_zero"])
        if ref == "first":
            values[f"gainci/{g}/{c}/{m}-{ref}"] = "[" + ", ".join(signed(-100 * r["interval"][i]).strip("$") for i in (1, 0)) + "]"

    def span(key, xs, places):
        values[key + "/min"], values[key + "/max"] = fix(min(xs), places), fix(max(xs), places)
    big = SYN + CAR
    for tag, cases in (("syn", SYN), ("car", CAR), ("big", big), ("fixed", FIXED)):
        for m, ref in (("rule_32_8", "exact_inv"), ("rule_32_32", "exact_inv"), ("rule_128_128", "exact_inv"), ("two_step", "exact_inv"),
                       ("rule_32_8", "two_step"), ("rule_32_32", "two_step"), ("first", "rule_32_8"), ("first", "exact_inv"), ("pruned", "first"),
                       ("plain", "exact_inv"), ("rule_32_8", "rule_64_8"), ("rule_32_8", "rule_32_32"), ("first", "exact_delay"),
                       ("first", "gtn_treatment"), ("first", "gtn_ba"), ("gtn_treatment", "rule_32_8"), ("gtn_ba", "rule_32_8")):
            span(f"span/{tag}/{m}-{ref}", [gap("saved", c, m, ref) for c in cases if cell.get(("saved", c, m)) and cell.get(("saved", c, ref))], 1)
        span(f"impshare/{tag}", [100 * mean("saved", c, "first", "impossible") / mean("saved", c, "first") for c in cases], 0)
        for m in ("rule_32_8", "exact_inv"):
            span(f"cut/{tag}/{m}", [100 * (1 - mean("saved", c, m, "avoidable") / mean("saved", c, "first", "avoidable")) for c in cases], 0)
        span(f"missed/{tag}/first", [mean("saved", c, "first", "missed") for c in cases], 1)
    for tag, g, cases in (("fresh", "fresh", FRESH), ("busy", "busy", CAR)):
        for m, ref in (("rule_32_8", "exact_inv"), ("rule_32_32", "exact_inv"), ("two_step", "exact_inv"), ("rule_32_32", "two_step"), ("rule_32_8", "two_step"),
                       ("gtn_treatment", "rule_32_8"), ("gtn_ba", "rule_32_8"), ("first", "gtn_treatment"), ("first", "gtn_ba")):
            span(f"span/{tag}/{m}-{ref}", [gap(g, c, m, ref) for c in cases], 1)
        span(f"util/{tag}", [100 * mean(g, c, "first", "utilization") for c in cases], 0 if tag == "fresh" else 1)
        span(f"active/{tag}", [mean(g, c, "first", "active") for c in cases], 0)
        span(f"impshare/{tag}", [100 * mean(g, c, "first", "impossible") / mean(g, c, "first") for c in cases], 0)
        for m in ("rule_32_8", "exact_inv"):
            span(f"cut/{tag}/{m}", [100 * (1 - mean(g, c, m, "avoidable") / mean(g, c, "first", "avoidable")) for c in cases], 0)
    span("util/saved/syn", [100 * mean("saved", c, "rule_8_8", "utilization") for c in SYN], 0)
    span("util/saved/car", [100 * mean("saved", c, "rule_8_8", "utilization") for c in CAR], 1)
    span("active/saved/car", [mean("saved", c, "rule_8_8", "active") for c in CAR], 0)
    pooled = lambda m, ref: sum(CI["fresh", c, m, ref]["above_zero"] for c in FRESH)
    for m, ref in (("rule_32_8", "exact_inv"), ("rule_32_32", "exact_inv"), ("rule_32_32", "two_step"), ("rule_32_8", "two_step"), ("gtn_treatment", "rule_32_8")):
        values[f"wins/fresh/all/{m}-{ref}"] = str(pooled(m, ref))
    values["n/freshgraphs"] = str(len(FRESH) * 30)
    ver, old = (json.loads((SRC / n).read_text()) for n in ("verification.json", "earlier_verification.json"))
    count = {k: ver[k] + old[k] for k in ("verified", "requests", "admitted", "causes")}
    for k, v in (count | {"study": ver["verified"], "earlier": old["verified"]}).items():
        values[f"ver/{k}"] = f"{v:,}".replace(",", "{,}")
    tie = json.loads((SRC / "ties.json").read_text())
    values["tie/compared"], values["tie/rule_runs"], values["tie/rule_differ"] = (str(tie[k]) for k in ("compared", "rule_runs", "rule_differ"))
    values["tie/case"], values["tie/decisions"] = fix(100 * tie["max_case_shift"], 2), str(tie["decisions_changed_runs"])
    for p in study["primary"]:
        k = f"{p['tag']}/{p['case']}"
        values[f"p/{k}"] = fix(p["p_holm"], 3) if p["p_holm"] >= .001 else "<0.001"
    values["p/supported"] = str(sum(p["supported"] for p in study["primary"]))
    write("fixed", blocks("saved", FIXED, ["pruned", "first", "rule_32_8", "rule_32_32", "two_step", "exact_delay", "exact_inv"]) +
          [["Impossible requests"] + [fix(mean("saved", c, "first", "impossible"), 1) for c in FIXED]])
    write("budget", [[CASE[c]] + [signed(gap("saved", c, m, "exact_inv")) for m in
                     ("rule_8_8", "rule_32_8", "rule_64_8", "rule_32_32", "rule_64_64", "rule_128_128", "plain", "two_step")] for c in FIXED])
    write("usnet", blocks("saved", ["usnet_load_" + x for x in LOADS],
                          ["pruned", "first", "rule_8_8", "rule_32_8", "rule_32_32", "rule_64_64", "rule_128_128", "plain", "two_step", "exact_delay", "exact_inv",
                           "gtn_control", "gtn_treatment", "gtn_ba", "gtn_wax"]))
    write("learned", [[NAME[m]] + [signed(gap("saved", c, "first", m)) if cell.get(("saved", c, m)) else "" for c in SYN + CAR]
                      for m in ("rule_32_8", "exact_inv", "gtn_control", "gtn_treatment", "gtn_treatment_nr", "gtn_ba", "gtn_wax")])
    write("new", [[NAME[m]] + [fix(mean("fresh", c, m), 1) for c in FRESH] + [fix(mean("busy", c, m), 1) if cell.get(("busy", c, m)) else "" for c in CAR]
                  for m in ("pruned", "first", "rule_32_8", "rule_32_32", "two_step", "exact_delay", "exact_inv", "gtn_treatment", "gtn_ba")] +
          [["Impossible requests"] + [fix(mean("fresh", c, "first", "impossible"), 1) for c in FRESH] + [fix(mean("busy", c, "first", "impossible"), 1) for c in CAR]])
    fam = {"usnet": "USNET", "wax100": r"\textsc{wax100}", "ba100": r"\textsc{ba100}", "wax200": r"\textsc{wax200}", "ba200": r"\textsc{ba200}"}
    write("primary", [[p["tag"], fam[p["case"]], signed(100 * p["mean"]), "$" + values[f"ci/fresh/{p['case']}/{p['method']}-{p['minus']}"] + "$",
                       str(p["above_zero"]), "$" + values[f"p/{p['tag']}/{p['case']}"] + "$" if p["p_holm"] < .001 else values[f"p/{p['tag']}/{p['case']}"],
                       "yes" if p["supported"] else "no"] for p in study["primary"]])
    write("intervals", [[CASE.get(c, "USNET, " + c.split("_")[-1]) if c != "usnet_load_0.6" else "USNET, 0.6"] +
                        [signed(100 * CI["saved", c, m, r]["mean"]) + " $" + values[f"ci/saved/{c}/{m}-{r}"] + "$" for m, r in
                         (("first", "rule_32_8"), ("rule_32_8", "exact_inv"), ("rule_32_32", "exact_inv"), ("rule_32_8", "two_step"))]
                        for c in ["usnet_load_" + x for x in LOADS] + SYN + CAR])
    learned = []
    for c in ["usnet_load_" + x for x in LOADS] + SYN + CAR:
        row = [CASE.get(c, "USNET, " + c.split("_")[-1]) if c != "usnet_load_0.6" else "USNET, 0.6"]
        for m in ("gtn_control", "gtn_treatment", "gtn_treatment_nr", "gtn_ba", "gtn_wax"):
            r = CI.get(("saved", c, m, "first"))
            row.append(signed(-100 * r["mean"]) + f" $[{signed(-100 * r['interval'][1]).strip('$')}, {signed(-100 * r['interval'][0]).strip('$')}]$" if r else "")
        learned.append(row)
    write("learnedci", learned)
    if (SRC / "timing.csv").exists():
        with open(SRC / "timing.csv", newline="") as f:
            t = list(csv.DictReader(f))
        ms = lambda c, m: sorted(float(r[m]) / 1000 for r in t if r["case"] == c)
        q95 = lambda v: v[int(.95 * (len(v) - 1))] + (.95 * (len(v) - 1) % 1) * (v[min(len(v) - 1, int(.95 * (len(v) - 1)) + 1)] - v[int(.95 * (len(v) - 1))])
        ms_ = [m for m in ("pruned", "first", "rule_8_8", "rule_32_8", "rule_32_32", "rule_64_64", "rule_128_128", "plain", "two_step", "exact_delay", "exact_inv",
                           "gtn_treatment", "gtn_ba", "rule_plain")]
        for c in TIMED:
            for m in ms_:
                v = ms(c, m); values[f"ms/{c}/{m}"], values[f"p95/{c}/{m}"] = fix(st.median(v), 2), fix(q95(v), 2)
        for a, b in (("exact_inv", "rule_32_8"), ("rule_32_32", "exact_inv"), ("rule_128_128", "exact_inv"), ("two_step", "exact_inv"), ("two_step", "rule_32_8"),
                     ("gtn_treatment", "exact_inv"), ("gtn_treatment", "rule_32_8"), ("rule_plain", "rule_32_8"), ("rule_plain", "exact_inv")):
            r = [st.median(ms(c, a)) / st.median(ms(c, b)) for c in TIMED]
            span(f"ratio/{a}/{b}", r, 1 if max(r) >= 2 else 2)
        span("ms/exact_inv", [st.median(ms(c, "exact_inv")) for c in TIMED], 1)
        span("p95ratio/exact_inv/rule_32_8", [q95(ms(c, "exact_inv")) / q95(ms(c, "rule_32_8")) for c in TIMED], 1)
        write("time", [[NAME[m]] + [values[f"ms/{c}/{m}"] for c in TIMED] for m in
                       ("pruned", "first", "rule_32_8", "rule_32_32", "rule_128_128", "two_step", "exact_delay", "exact_inv", "gtn_treatment")])
        write("time95", [[NAME[m]] + [values[f"p95/{c}/{m}"] for c in TIMED] for m in ms_])
        write("timeall", [[NAME[m]] + [values[f"ms/{c}/{m}"] for c in TIMED] for m in ms_])
    text = "% Written by analysis/build_search_tables.py. Do not edit.\n\\makeatletter\n"
    text += "".join(f"\\@namedef{{res@{k}}}{{{v}}}\n" for k, v in sorted(values.items()))
    text += "\\newcommand{\\res}[1]{\\@ifundefined{res@#1}{\\PackageError{paper}{Missing value #1}{}}{\\@nameuse{res@#1}}}\n\\makeatother\n"
    (OUT / "search_values.tex").write_text(text)
    print(len(values), "values")


if __name__ == "__main__":
    main()
