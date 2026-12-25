import argparse, csv, gzip, hashlib, heapq, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

SIM = Path(__file__).resolve().parents[1]
OLD = SIM.parent / "runs/earlier_runs"
SUITE = lambda c: "legacy_baselines" if c.startswith("usnet") else "scaling" if c in ("wax200", "ba200", "ba500", "wax500") else "carriers"
OLDNAME = {"bw_pruned_dijkstra": "pruned", "yen_filter": "first", "min_sum_util": "rule_32_8", "exact_min_delay": "exact_delay",
           "exact_inverse_bandwidth": "exact_inv", "least_loaded": "least_loaded", "gtn_treatment": "gtn_treatment",
           "gtn_control": "gtn_control", "gtn_ba": "gtn_ba"}
TOL = 1e-9


class Net:
    def __init__(self, path):
        with np.load(path) as d:
            self.n, idx, attr, link = int(d["n"]), d["edge_index"], d["edge_attr"].astype(float), d["link_id"]
        self.free, self.cap, self.adj, self.edge = {}, {}, [[] for _ in range(self.n)], {}
        for u, v, a, l in zip(idx[0].tolist(), idx[1].tolist(), attr.tolist(), link.tolist()):
            cost = -math.log1p(-a[2])
            self.edge[u, v] = (a[0], cost, l)
            self.adj[u].append((v, a[0], cost, l))
            self.cap[l] = a[1]
        self.empty = dict(self.cap)
        self.free = dict(self.cap)


def need(r):
    return max(r["qos"]["b_min"], r["bandwidth"])


def dijkstra(net, t, room, bw, which):
    dist, heap = {t: 0.0}, [(0.0, t)]
    done = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        for v, a, c, l in net.adj[u]:
            if room[l] < bw - TOL or v in done:
                continue
            x = d + (a if which == 0 else c)
            if x < dist.get(v, math.inf):
                dist[v] = x
                heapq.heappush(heap, (x, v))
    return dist


def feasible(net, r, room):
    s, t, bw = r["src"], r["dst"], need(r)
    dmax, cmax = r["qos"]["d_max"] + TOL, -math.log1p(-(r["qos"]["l_max"] + TOL))
    hd = dijkstra(net, t, room, bw, 0)
    if hd.get(s, math.inf) > dmax:
        return False
    hc = dijkstra(net, t, room, bw, 1)
    if hc[s] > cmax:
        return False
    heap, kept = [(hc[s], 0.0, 0.0, s)], {}
    while heap:
        _, c, d, u = heapq.heappop(heap)
        if u == t:
            return True
        if any(d0 <= d and c0 <= c for d0, c0 in kept.get(u, ())):
            continue
        kept.setdefault(u, []).append((d, c))
        for v, a, w, l in net.adj[u]:
            if room[l] < bw - TOL:
                continue
            d2, c2 = d + a, c + w
            if d2 + hd[v] <= dmax and c2 + hc[v] <= cmax:
                heapq.heappush(heap, (c2 + hc[v], c2, d2, v))
    return False


def at(out, p):
    return Path(p) if p.startswith("/") else SIM.parent / p if p.startswith("runs/") else Path(out) / p


def trace_of(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def verify(out, task):
    out = Path(out)
    stem = task["id"].replace("/", "__")
    log, js = out / "logs" / (stem + ".csv.gz"), out / "logs" / (stem + ".json")
    dst = out / "verification" / (stem + ".json")
    if dst.exists() or not js.exists():
        return None
    res = json.loads(js.read_text())
    assert hashlib.sha256(log.read_bytes()).hexdigest() == res["log_sha256"], "log changed"
    net, trace = Net(at(out, task["graph"])), trace_of(at(out, task["trace"]))
    with gzip.open(log, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(trace)
    old = None
    if task["study"] == "A" and task["method"] in ("first", "rule_32_8"):
        name = {"first": "yen_filter", "rule_32_8": "min_sum_util"}[task["method"]]
        with gzip.open(old_log(task["case"], name, task["unit"]), "rt", newline="") as f:
            old = [x["path"] if x["admitted"] == "True" else "" for x in csv.DictReader(f)]
        assert len(old) == len(rows)
    hold, count, bad, causes, diff, blocked = [], dict(n=0, admitted=0, impossible=0, load=0, missed=0), [], 0, 0, 0
    for k, (r, w) in enumerate(zip(trace, rows)):
        assert int(w["request"]) == r["idx"]
        keep = []
        for end, links, b in hold:
            if end <= r["arrival"]:
                for l in links:
                    net.free[l] += b
            else:
                keep.append((end, links, b))
        hold = keep
        measured = r["arrival"] >= task["burn"]
        assert measured == (w["measured"] == "1")
        if old is not None and old[k] != w["path"]:
            diff += 1
        if w["path"]:
            p = [int(x) for x in w["path"].split("-")]
            e = [net.edge[a, b] for a, b in zip(p, p[1:])]
            ok = (p[0] == r["src"] and p[-1] == r["dst"] and len(set(p)) == len(p) and w["outcome"] == "admitted"
                  and sum(x[0] for x in e) <= r["qos"]["d_max"] + 1e-6
                  and 1 - math.exp(-sum(x[1] for x in e)) <= r["qos"]["l_max"] + 1e-8
                  and min(net.free[x[2]] for x in e) >= need(r) - 1e-6)
            if not ok:
                bad.append(r["idx"])
            links = [x[2] for x in e]
            for l in links:
                net.free[l] -= r["bandwidth"]
            hold.append((r["arrival"] + r["duration"], links, r["bandwidth"]))
        elif measured:
            blocked += 1
            if task["study"] == "B" or blocked % 10 == 0:
                cause = ("impossible" if not feasible(net, r, net.empty) else
                         "load" if not feasible(net, r, net.free) else "missed")
                causes += 1
                if cause != w["outcome"]:
                    bad.append(r["idx"])
        if measured:
            count["n"] += 1
            count[w["outcome"]] += 1
    if count != res["counts"]:
        bad.append("counts")
    ans = dict(id=task["id"], requests=len(rows), admitted=sum(1 for w in rows if w["path"]), causes_checked=causes,
               bad=bad, differs_from_earlier=diff if old is not None else None)
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(ans) + "\n")
    return ans


def old_log(case, method, seed):
    return OLD / SUITE(case) / "tasks" / case / method / f"seed{seed}" / "requests.csv.gz"


def earlier(out, case, seed):
    base = OLD / SUITE(case) / "inputs" / case
    burn = json.loads((base / "case.json").read_text())["case"]["burn_seconds"]
    net, trace = Net(base / "graph.npz"), trace_of(base / f"trace_seed{seed}.json.gz")
    possible, found = {}, []
    for name, short in OLDNAME.items():
        p = old_log(case, name, seed)
        if not p.exists():
            continue
        c = dict(n=0, admitted=0, impossible=0, load=0, missed=0)
        with gzip.open(p, "rt", newline="") as f:
            for r, w in zip(trace, csv.DictReader(f)):
                assert int(w["request_idx"]) == r["idx"]
                if r["arrival"] < burn:
                    continue
                c["n"] += 1
                if w["admitted"] == "True":
                    c["admitted"] += 1
                    continue
                if r["idx"] not in possible:
                    possible[r["idx"]] = feasible(net, r, net.empty)
                c["impossible" if not possible[r["idx"]] else "missed" if w["oracle_feasible"] == "True" else "load"] += 1
        found.append(dict(study="A", case=case, method=short, unit=seed, id=f"earlier/{case}/{short}/{seed}", counts=c,
                          blocking=1 - c["admitted"] / c["n"]))
    return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["verify", "earlier"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    tasks = json.loads((out / "plan.json").read_text())["tasks"]
    with ProcessPoolExecutor(a.workers) as ex:
        if a.command == "earlier":
            cases = sorted({t["case"] for t in tasks if t["study"] == "A"})
            jobs = [ex.submit(earlier, str(out), c, s) for c in cases for s in range(10)]
            rows = [r for j in jobs for r in j.result()]
            (out / "earlier_causes.json").write_text(json.dumps(rows) + "\n")
            print(len(rows), "earlier trajectories")
        else:
            for j in [ex.submit(verify, str(out), t) for t in tasks]:
                j.result()
            got = [json.loads(p.read_text()) for p in sorted((out / "verification").glob("*.json"))]
            wrong = [g["id"] for g in got if g["bad"]]
            same = [g for g in got if g["differs_from_earlier"] is not None]
            report = dict(tasks=len(tasks), verified=len(got), requests=sum(g["requests"] for g in got),
                          admitted=sum(g["admitted"] for g in got), causes=sum(g["causes_checked"] for g in got),
                          failed=wrong, compared_with_earlier=len(same),
                          different_paths=sum(g["differs_from_earlier"] for g in same))
            (out / "verification.json").write_text(json.dumps(report, indent=1) + "\n")
            print(json.dumps(report, indent=1))
            sys.exit(bool(wrong) or len(got) != len(tasks))
