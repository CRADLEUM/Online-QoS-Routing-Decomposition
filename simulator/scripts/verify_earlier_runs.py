import argparse, csv, gzip, hashlib, json, math, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from verify_search_study import OLD, OLDNAME, SIM, SUITE, Net, feasible, need, old_log, trace_of

FULL = {short: name for name, short in OLDNAME.items()}
NOT_USED = {"least_loaded"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows_of(p):
    with gzip.open(p, "rt", newline="") as f:
        return list(csv.DictReader(f))


def replay(net, trace, rows, burn, possible):
    assert len(rows) == len(trace), "log and stream have different lengths"
    net.free, total = dict(net.cap), sum(net.cap.values())
    hold, bad, impossible, taken, share = [], [], set(), 0.0, 0.0
    count = dict(n=0, admitted=0, impossible=0, load=0, missed=0)
    for r, w in zip(trace, rows):
        q, b, i, keep = r["qos"], r["bandwidth"], r["idx"], []
        for end, links, x in hold:
            if end > r["arrival"]:
                keep.append((end, links, x))
                continue
            for l in links:
                net.free[l] += x
                taken, share = taken - x, share - x / net.cap[l]
        hold = keep
        if ([int(w[k]) for k in ("request_idx", "src", "dst")] != [i, r["src"], r["dst"]] or w["qos_class"] != q["name"]
                or [float(w[k]) for k in ("d_max", "b_min", "l_max", "bandwidth", "arrival", "duration")]
                != [q["d_max"], need(r), q["l_max"], b, r["arrival"], r["duration"]]):
            bad.append([i, "request differs from the stream"])
        if (int(w["active_flows_before"]) != len(hold)
                or abs(float(w["capacity_weighted_utilization_before"]) - taken / total) > 1e-9
                or abs(float(w["mean_utilization_before"]) - share / len(net.cap)) > 1e-9):
            bad.append([i, "network state differs"])
        measured, admitted = r["arrival"] >= burn, w["admitted"] == "True"
        if measured != (w["phase"] == "measurement") or admitted != bool(w["path"]):
            bad.append([i, "phase or admission is inconsistent"])
        if measured:
            count["n"] += 1
            count["admitted"] += admitted
        if admitted:
            p = [int(x) for x in w["path"].split("-")]
            e = [net.edge.get(x) for x in zip(p, p[1:])]
            if not e or None in e:
                bad.append([i, "path uses a link that does not exist"])
                break
            if not (p[0] == r["src"] and p[-1] == r["dst"] and len(set(p)) == len(p)
                    and sum(x[0] for x in e) <= q["d_max"] + 1e-6
                    and 1 - math.exp(-sum(x[1] for x in e)) <= q["l_max"] + 1e-8
                    and min(net.free[x[2]] for x in e) >= need(r) - 1e-6):
                bad.append([i, "path breaks a bound"])
            links = [x[2] for x in e]
            for l in links:
                net.free[l] -= b
                taken, share = taken + b, share + b / net.cap[l]
            hold.append((r["arrival"] + r["duration"], links, b))
        elif measured:
            if i not in possible:
                possible[i] = feasible(net, r, net.empty)
            cause = "impossible" if not possible[i] else "missed" if feasible(net, r, net.free) else "load"
            count[cause] += 1
            if cause == "impossible":
                impossible.add(i)
            if (cause == "missed") != (w["oracle_feasible"] == "True"):
                bad.append([i, f"recomputed cause is {cause}"])
    return count, impossible, bad


def stream(out, case, seed, methods):
    out, base = Path(out), OLD / SUITE(case)
    names = dict(graph=f"inputs/{case}/graph.npz", trace=f"inputs/{case}/trace_seed{seed}.json.gz")
    known = json.loads((out / "plan.json").read_text())["input_sha256"]
    for p in names.values():
        assert sha(base / p) == known[(base / p).relative_to(SIM.parent).as_posix()], f"{p} is not the input of the study"
    burn = json.loads((base / "inputs" / case / "case.json").read_text())["case"]["burn_seconds"]
    net, trace, possible, found = Net(base / names["graph"]), trace_of(base / names["trace"]), {}, []
    marked = {int(w["request"]) for w in rows_of(out / "logs" / f"A__{case}__first__{seed}.csv.gz")
              if w["measured"] == "1" and w["outcome"] == "impossible"}
    for m in methods:
        log = old_log(case, FULL[m], seed)
        task = json.loads((log.parent / "manifest.json").read_text())["task"]
        done = json.loads((log.parent / "summary.json").read_text())
        rows = rows_of(log)
        count, impossible, bad = replay(net, trace, rows, burn, possible)
        part = done["buckets"]["measurement"]
        for ok, what in ((sha(log) == done["log_sha256"], "log differs from its checksum"),
                         ([task[k] for k in ("case", "method", "replica", "graph", "trace")]
                          == [case, FULL[m], seed, names["graph"], names["trace"]], "manifest names another run"),
                         ([part["requests"], part["admitted"]] == [count["n"], count["admitted"]], "counts differ from the summary"),
                         (impossible == marked, "impossible requests differ from the run of first"),
                         (not (m.startswith("exact") and count["missed"]), "exact search missed a path")):
            if not ok:
                bad.append([None, what])
        found.append(dict(case=case, method=m, unit=seed, requests=len(rows), admitted=sum(w["admitted"] == "True" for w in rows),
                          causes=count["n"] - count["admitted"], counts=count, bad=bad))
    return found


def wanted(out):
    new = {(t["case"], t["method"], t["unit"]) for t in json.loads((out / "plan.json").read_text())["tasks"] if t["study"] in "AD"}
    runs = {(r["case"], r["method"], r["unit"]): r["counts"] for r in json.loads((out / "earlier_causes.json").read_text())}
    return {k: c for k, c in runs.items() if k not in new and k[1] not in NOT_USED}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", help="comma separated cases, for a trial; writes no report")
    a = ap.parse_args()
    out = Path(a.out)
    logged, jobs = wanted(out), defaultdict(list)
    if a.only:
        logged = {k: c for k, c in logged.items() if k[0] in a.only.split(",")}
    for case, m, seed in logged:
        jobs[case, seed].append(m)
    with ProcessPoolExecutor(a.workers) as ex:
        got = [r for j in [ex.submit(stream, str(out), c, s, ms) for (c, s), ms in sorted(jobs.items())] for r in j.result()]
    for r in got:
        if r["counts"] != logged[r["case"], r["method"], r["unit"]]:
            r["bad"].append([None, "counts differ from earlier_causes.json"])
    head = dict(tasks=len(logged), verified=len(got), requests=sum(r["requests"] for r in got), admitted=sum(r["admitted"] for r in got),
                causes=sum(r["causes"] for r in got), failed=[f"{r['case']}/{r['method']}/{r['unit']}" for r in got if r["bad"]])
    print(json.dumps(head, indent=1))
    if not a.only:
        lines = [f' "{k}": {json.dumps(v)}' for k, v in head.items()] + [' "runs": [\n  ' + ",\n  ".join(map(json.dumps, got)) + "\n ]"]
        (out / "earlier_verification.json").write_text("{\n" + ",\n".join(lines) + "\n}\n")
    sys.exit(bool(head["failed"]) or len(got) != len(logged))
