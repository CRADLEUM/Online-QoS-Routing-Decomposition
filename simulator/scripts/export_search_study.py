import argparse, csv, json, statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--timing", required=True); ap.add_argument("--to", required=True)
a = ap.parse_args(); out, to = Path(a.out), Path(a.to); to.mkdir(parents=True, exist_ok=True)
rows = [json.loads(p.read_text()) for p in sorted((out / "logs").glob("*.json"))]
have = {(r["case"], r["method"], r["unit"]) for r in rows if r["study"] in "AD"}
rows += [r for r in json.loads((out / "earlier_causes.json").read_text()) if (r["case"], r["method"], r["unit"]) not in have]
group = {"A": "saved", "D": "saved", "B": "fresh", "C": "busy"}
with open(to / "runs.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("group case method unit requests admitted impossible load missed active utilization source".split())
    for r in sorted(rows, key=lambda r: (group[r["study"]], r["case"], r["method"], r["unit"])):
        c = r["counts"]
        w.writerow([group[r["study"]], r["case"], r["method"], r["unit"], c["n"], c["admitted"], c["impossible"], c["load"], c["missed"],
                    f"{r['active']:.4f}" if "active" in r else "", f"{r['utilization']:.6f}" if "active" in r else "",
                    "earlier" if r["id"].startswith("earlier") else r["study"]])
states = []
for p in sorted(Path(a.timing).glob("*__*.json")):
    d = json.loads(p.read_text())
    for r in d["rows"]:
        states.append([d["case"], d["stream"], r["state"]] + [round(st.median(v), 1) for v in r["us"].values()])
        names = list(r["us"])
if states:
    with open(to / "timing.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["case", "stream", "state"] + names); w.writerows(states)
for name in ("verification.json", "earlier_verification.json", "ties.json"):
    if (out / name).exists():
        (to / name).write_text((out / name).read_text())
print(len(rows), "runs,", len(states), "timed states")
