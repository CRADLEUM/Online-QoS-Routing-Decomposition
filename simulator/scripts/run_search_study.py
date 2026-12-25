import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse, csv, gzip, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
ROOT = SIM.parent
sys.path.insert(0, str(SIM))
import numpy as np
from gtnq import graph as graphs, oracle
from gtnq.config import load
from gtnq.graph import A_BW_CAP, A_BW_FREE, SparseGraph
from gtnq.qos import QoSClass, Request, classes_from_config, evaluate_path, sample_requests

OLD = ROOT / "runs/earlier_runs"
USNET = [f"usnet_load_{l}" for l in ("0.3", "0.6", "1", "1.5", "2")]
SYN = ["wax200", "ba200", "ba500", "wax500"]
CAR = ["tatanld", "gtsce", "colt", "uscarrier", "cogentco", "kdl"]
SAVED = [("legacy_baselines", c) for c in USNET] + [("scaling", c) for c in SYN] + [("carriers", c) for c in CAR]
FAMILIES = {
    "usnet": {"kind": "named", "name": "usnet"},
    "wax100": {"kind": "waxman", "n": 100, "beta": .1, "name": "wax100"},
    "ba100": {"kind": "barabasi_albert", "n": 100, "m": 2, "name": "ba100"},
    "wax200": {"kind": "waxman", "n": 200, "beta": .05, "name": "wax200"},
    "ba200": {"kind": "barabasi_albert", "n": 200, "m": 2, "name": "ba200"}}
RULES = ["rule_8_8", "rule_32_8", "rule_32_32", "rule_64_8", "rule_64_64", "rule_128_128"]
BASE_SEED = 20261222


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint(arm, seed):
    if arm in ("treatment", "treatment_nr", "control"):
        return ROOT / f"runs/causal_control/{arm.replace('_nr', '')}/seed{seed}/best.pt"
    return ROOT / f"runs/lofo/train{arm}/s{seed}/best.pt"


def make(name, seed):
    from gtnq.solvers.classical import BandwidthPrunedDijkstra
    from gtnq.solvers.exact_online import ExactInverseBandwidth, ExactMinDelay
    from gtnq.solvers.search_baselines import (CandidateGenerator, CandidateRule, FirstFeasible,
                                               InverseBandwidthDijkstra, TwoStepSearch)
    if name.startswith("rule_"):
        _, k, m = name.split("_")
        return CandidateRule(int(k), int(m))
    if name.startswith("gtn_"):
        import torch
        torch.set_num_threads(1)
        from gtnq.agent.policy import GTNAgent
        arm = name[4:]
        agent = GTNAgent(checkpoint=str(checkpoint(arm, seed % 10)), device="cpu", epsilon=0)
        agent._yen = CandidateGenerator(32)
        if arm == "treatment_nr":
            agent.cfg.use_reject = False
            agent.net.cfg.use_reject = False
        return agent
    return {"pruned": BandwidthPrunedDijkstra, "first": FirstFeasible, "plain": InverseBandwidthDijkstra,
            "two_step": TwoStepSearch, "exact_delay": ExactMinDelay, "exact_inv": ExactInverseBandwidth}[name]()


def save_graph(path, g):
    np.savez_compressed(path, n=g.n, edge_index=g.edge_index, edge_attr=g.edge_attr, link_id=g.link_id)


def load_graph(path, name):
    with np.load(path) as d:
        return SparseGraph(int(d["n"]), d["edge_index"], d["edge_attr"].copy(), d["link_id"], name)


def save_trace(path, trace):
    with gzip.open(path, "wt", compresslevel=6) as f:
        json.dump([asdict(r) for r in trace], f, separators=(",", ":"))


def load_trace(path):
    with gzip.open(path, "rt") as f:
        return [Request(**{**d, "qos": QoSClass(**d["qos"])}) for d in json.load(f)]


def prepare(out):
    out = Path(out)
    (out / "inputs").mkdir(parents=True)
    cfg = load(SIM / "configs/e4_online.yaml").to_dict()["data"]
    classes = classes_from_config(cfg["classes"])
    tasks, inputs = [], {}

    def add(study, case, methods, unit, graph, trace, burn):
        for m in methods:
            if m == "gtn_control" and unit > 4:
                continue
            tasks.append(dict(study=study, case=case, method=m, unit=unit, graph=str(graph), trace=str(trace),
                              burn=burn, id=f"{study}/{case}/{m}/{unit}"))
        for p in (graph, trace):
            q = p if Path(p).is_absolute() else out / p
            inputs[str(p).replace(str(ROOT) + "/", "")] = digest(q)

    for suite, case in SAVED:
        base = OLD / suite / "inputs" / case
        burn = json.loads((base / "case.json").read_text())["case"]["burn_seconds"]
        arms = (["gtn_ba", "gtn_wax"] if suite == "legacy_baselines" else
                ["gtn_control", "gtn_wax"] if suite == "scaling" else ["gtn_treatment_nr"])
        for s in range(10):
            g, t = base / "graph.npz", base / f"trace_seed{s}.json.gz"
            add("A", case, ["first"] + RULES + ["plain", "two_step"], s, g, t, burn)
            add("D", case, arms, s, g, t, burn)
    for f, (fam, spec) in enumerate(FAMILIES.items()):
        for i in range(30):
            g = graphs.build(spec, np.random.default_rng([BASE_SEED, 1, f, i]), cfg["link"])
            rate = .6 * g.num_links / 43
            trace = sample_requests(g, classes, int(rate * 1800 * 1.3) + 200, np.random.default_rng([BASE_SEED, 2, f, i]),
                                    bandwidth_range=tuple(cfg["bandwidth_range"]), poisson_load=rate,
                                    mean_duration=cfg["mean_duration"])
            assert trace[-1].arrival > 1800
            trace = [r for r in trace if r.arrival < 1800]
            gp, tp = Path("inputs") / f"B_{fam}_{i}.npz", Path("inputs") / f"B_{fam}_{i}.json.gz"
            save_graph(out / gp, g); save_trace(out / tp, trace)
            add("B", fam, ["pruned", "first", "rule_32_8", "rule_32_32", "two_step", "exact_delay", "exact_inv",
                           "gtn_treatment", "gtn_ba"], i, gp, tp, 600)
    for c, case in enumerate(CAR):
        base = OLD / "carriers/inputs" / case
        info = json.loads((base / "case.json").read_text())["case"]
        g = load_graph(base / "graph.npz", case); g.reset_reservations()
        rate = 8 * info["load"]
        for s in range(10):
            trace = sample_requests(g, classes, int(rate * 600 * 1.5) + 2300, np.random.default_rng([BASE_SEED, 3, c, s]),
                                    bandwidth_range=tuple(cfg["bandwidth_range"]), poisson_load=rate,
                                    mean_duration=cfg["mean_duration"])
            post = [i for i, r in enumerate(trace) if r.arrival >= 600]
            assert len(post) >= 2000
            tp = Path("inputs") / f"C_{case}_{s}.json.gz"
            save_trace(out / tp, trace[:post[1999] + 1])
            add("C", case, ["first", "rule_32_8", "rule_32_32", "two_step", "exact_inv", "gtn_treatment", "gtn_ba"],
                s, base / "graph.npz", tp, 600)
    code = {str(p.relative_to(ROOT)): digest(p) for p in sorted((SIM / "gtnq").rglob("*.py")) + [Path(__file__)]}
    plan = dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                protocol_sha256=digest(ROOT / "runs/search_study/PROTOCOL.md"),
                source_sha256=code, input_sha256=inputs, tasks=tasks)
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(len(tasks), "tasks")


def run_task(out, task):
    out = Path(out)
    log = out / "logs" / (task["id"].replace("/", "__") + ".csv.gz")
    summary = log.with_suffix("").with_suffix(".json")
    if summary.exists():
        return json.loads(summary.read_text())
    log.parent.mkdir(exist_ok=True)
    started = time.monotonic()
    path_of = lambda p: Path(p) if Path(p).is_absolute() else out / p
    g = load_graph(path_of(task["graph"]), task["case"]); g.reset_reservations()
    empty = g.copy(); empty_adj = empty.adjacency()
    trace = load_trace(path_of(task["trace"]))
    solver = make(task["method"], task["unit"])
    if hasattr(solver, "reset"):
        solver.reset(g)
    count = dict(n=0, admitted=0, impossible=0, load=0, missed=0)
    active_sum = util_sum = 0.0
    hold = []
    tmp = log.with_suffix(".partial")
    with gzip.open(tmp, "wt", newline="", compresslevel=6) as f:
        w = csv.writer(f)
        w.writerow(["request", "measured", "outcome", "path"])
        for r in trace:
            keep = []
            for item in hold:
                if item[0] <= r.arrival:
                    g.release(item[1], item[2])
                else:
                    keep.append(item)
            hold = keep
            measured = r.arrival >= task["burn"]
            if measured:
                active_sum += len(hold)
                cap = g.edge_attr[:, A_BW_CAP]
                util_sum += float((cap - g.edge_attr[:, A_BW_FREE]).sum() / cap.sum())
            adj = g.adjacency()
            d = solver.route(g, r, adj)
            if d.path is not None:
                ev = evaluate_path(g, d.path, r)
                assert ev.satisfied
                g.reserve(ev.rows, r.bandwidth)
                hold.append((r.arrival + r.duration, ev.rows, r.bandwidth))
                outcome = "admitted"
            elif not measured:
                outcome = "blocked"
            elif not oracle.solve_request(empty, r, adj=empty_adj).feasible:
                outcome = "impossible"
            elif not oracle.solve_request(g, r, adj=adj).feasible:
                outcome = "load"
            else:
                outcome = "missed"
                assert not task["method"].startswith("exact") and task["method"] != "two_step"
            if measured:
                count["n"] += 1
                count[outcome] += 1
            w.writerow([r.idx, int(measured), outcome, "-".join(map(str, d.path)) if d.path is not None else ""])
    tmp.replace(log)
    n = count["n"]
    res = dict({k: task[k] for k in ("study", "case", "method", "unit", "id")}, counts=count, blocking=1 - count["admitted"] / n,
               active=active_sum / n, utilization=util_sum / n, links=g.num_links, nodes=g.n,
               seconds=time.monotonic() - started, log_sha256=digest(log))
    summary.write_text(json.dumps(res) + "\n")
    return res


def execute(out, workers, learned, studies):
    out = Path(out)
    plan = json.loads((out / "plan.json").read_text())
    assert digest(ROOT / "runs/search_study/PROTOCOL.md") == plan["protocol_sha256"], "Protocol changed"
    for rel, want in plan["source_sha256"].items():
        assert digest(ROOT / rel) == want, f"Code changed: {rel}"
    tasks = [t for t in plan["tasks"] if t["method"].startswith("gtn_") == learned and t["study"] in studies]
    size = lambda t: -("kdl" in t["case"]) * 3 - ("500" in t["case"]) * 5 - ("128" in t["method"]) * 4 - ("64_64" in t["method"])
    tasks.sort(key=size)
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(run_task, str(out), t) for t in tasks]):
            f.result(); done += 1
            if done % 25 == 0 or done == len(tasks):
                print(time.strftime("%H:%M:%S"), done, "/", len(tasks), flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "execute"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--learned", action="store_true")
    ap.add_argument("--studies", default="ABCD")
    a = ap.parse_args()
    prepare(a.out) if a.command == "prepare" else execute(a.out, a.workers, a.learned, a.studies)
