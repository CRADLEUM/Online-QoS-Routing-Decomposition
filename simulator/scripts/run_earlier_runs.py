from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "simulator"
sys.path.insert(0, str(SIM))

import numpy as np

from gtnq.config import load
from gtnq.datasets import FrozenSets, seed as derive_seed
from gtnq.graph import SparseGraph, A_BW_CAP, A_BW_FREE
from gtnq.qos import QoSClass, Request, evaluate_path
from gtnq.runlog import FIELDS, record_from
from gtnq import oracle

BASE = ROOT / "runs/earlier_runs"
CORE_METHODS = ["bw_pruned_dijkstra", "yen_filter", "min_sum_util",
                "exact_min_delay", "exact_inverse_bandwidth"]
SYNTHETIC = [
    ("wax200", {"kind": "waxman", "n": 200, "beta": .05, "name": "wax200"}, 5.7),
    ("ba200", {"kind": "barabasi_albert", "n": 200, "m": 2, "name": "ba200"}, 5.5),
    ("ba500", {"kind": "barabasi_albert", "n": 500, "m": 2, "name": "ba500"}, 13.9),
    ("wax500", {"kind": "waxman", "n": 500, "beta": .02, "name": "wax500"}, 14.9),
]
CARRIERS = [("TataNld", .142, .001), ("GtsCe", .062, .001),
            ("Colt", .044, .001), ("UsCarrier", .058, .0005),
            ("Cogentco", .104, .0005), ("Kdl", .112, .0005)]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def checkpoint_for(method, replica):
    if method == "gtn_treatment":
        return ROOT / f"runs/causal_control/treatment/seed{replica}/best.pt"
    if method == "gtn_control":
        return ROOT / f"runs/causal_control/control/seed{replica}/best.pt"
    if method in ("gtn_ba", "gtn_wax"):
        family = "trainba" if method == "gtn_ba" else "trainwax"
        return ROOT / f"runs/lofo/{family}/s{replica}/best.pt"
    return None


def solver_for(name, replica):
    from gtnq.solvers.classical import BandwidthPrunedDijkstra, YenKShortestFiltered
    from gtnq.solvers.online import CongestionAwareCandidates, LeastLoaded
    from gtnq.solvers.exact_online import ExactMinDelay, ExactInverseBandwidth
    classes = {"bw_pruned_dijkstra": BandwidthPrunedDijkstra,
               "exact_min_delay": ExactMinDelay,
               "exact_inverse_bandwidth": ExactInverseBandwidth,
               "least_loaded": LeastLoaded}
    if name in classes:
        return classes[name]()
    if name == "yen_filter":
        return YenKShortestFiltered(k=32)
    if name == "min_sum_util":
        return CongestionAwareCandidates(k=32, candidates=8)
    cp = checkpoint_for(name, replica)
    if cp is not None:
        import torch
        torch.set_num_threads(1)
        from gtnq.agent.policy import GTNAgent
        return GTNAgent(checkpoint=str(cp), device="cpu", epsilon=0)
    raise KeyError(name)


def cases_for(suite, replicas):
    if suite == "legacy_baselines":
        return [{"name": f"usnet_load_{rate:g}", "topology": "usnet",
                 "spec": {"kind": "named", "name": "usnet"}, "load": rate,
                 "burn_seconds": 0, "measure_requests": 2000,
                 "methods": CORE_METHODS + ["gtn_treatment", "gtn_control"]}
                for rate in [.3, .6, 1., 1.5, 2.]]
    if suite == "scaling":
        return [{"name": name, "topology": name, "spec": spec, "load": rate,
                 "burn_seconds": 600, "measure_seconds": 1200,
                 "methods": CORE_METHODS + ["gtn_treatment", "gtn_ba"]}
                for name, spec, rate in SYNTHETIC]
    if suite == "carriers":
        return [{"name": name.lower(), "topology": name,
                 "spec": {"kind": "zoo", "name": name}, "load": rate,
                 "loss_high": loss, "burn_seconds": 600, "measure_requests": 2000,
                 "methods": CORE_METHODS + ["least_loaded", "gtn_treatment", "gtn_ba"]}
                for name, rate, loss in CARRIERS]
    raise KeyError(suite)


def prepare(suite, out, replicas, override_count=None):
    out = Path(out)
    if (out / "plan.json").exists():
        raise FileExistsError("Frozen plan already exists; choose a new output directory")
    cfg0 = load(SIM / "configs/e4_online.yaml").to_dict()["data"]
    cases = cases_for(suite, replicas)
    source_paths = sorted((SIM / "gtnq").rglob("*.py")) + [Path(__file__)]
    source_map = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    tasks, inputs = [], {}
    for case in cases:
        cfg = json.loads(json.dumps(cfg0))
        cfg["splits"]["test"] = [case["spec"]]
        cfg["poisson_load"] = case["load"]
        if "loss_high" in case:
            cfg["link"]["loss"] = [0., case["loss_high"]]
        if override_count is not None:
            case["burn_seconds"] = 0
            case.pop("measure_seconds", None)
            case["measure_requests"] = override_count
        duration = case["burn_seconds"] + case.get("measure_seconds", 0)
        expected = duration * case["load"]
        count = (case.get("measure_requests", 0)
                 + math.ceil(expected + 10 * math.sqrt(max(expected, 1)) + 100))
        cfg["requests_per_topology"] = max(count, case.get("measure_requests", 0))
        sets = FrozenSets(cfg)
        episode = sets.split("test")[0]
        case_dir = out / "inputs" / case["name"]
        case_dir.mkdir(parents=True)
        graph_path = case_dir / "graph.npz"
        graph = episode.graph
        np.savez_compressed(graph_path, n=graph.n, edge_index=graph.edge_index,
                            edge_attr=graph.edge_attr, link_id=graph.link_id)
        case["nodes"], case["links"] = graph.n, graph.num_links
        write_json(case_dir / "case.json", {"case": case, "data_config": cfg})
        for replica in range(replicas):
            trace = sets.requests_for(episode, replica)
            if "measure_seconds" in case:
                finish = case["burn_seconds"] + case["measure_seconds"]
                assert trace[-1].arrival > finish, "Increase fixed trace envelope before execution"
                trace = [r for r in trace if r.arrival < finish]
            else:
                post = [i for i, r in enumerate(trace) if r.arrival >= case["burn_seconds"]]
                assert len(post) >= case["measure_requests"]
                trace = trace[:post[case["measure_requests"] - 1] + 1]
            trace_path = case_dir / f"trace_seed{replica}.json.gz"
            with gzip.open(trace_path, "wt", compresslevel=1) as f:
                json.dump([asdict(r) for r in trace], f, separators=(",", ":"))
            inputs[str(trace_path.relative_to(out))] = digest(trace_path)
            for method in case["methods"]:
                if method == "gtn_control" and replica >= 5:
                    continue
                cp = checkpoint_for(method, replica)
                if cp is not None and not cp.exists():
                    raise FileNotFoundError(cp)
                task = {"suite": suite, "case": case["name"], "topology": case["topology"],
                        "method": method, "replica": replica,
                        "run_seed": derive_seed(cfg["seed"], "run", replica) % (2**31),
                        "graph": str(graph_path.relative_to(out)),
                        "trace": str(trace_path.relative_to(out)), "config": case,
                        "checkpoint": str(cp.relative_to(ROOT)) if cp else None,
                        "checkpoint_sha256": digest(cp) if cp else None}
                task["id"] = f"{case['name']}/{method}/seed{replica}"
                task["task_hash"] = stable_hash(task)
                tasks.append(task)
        inputs[str(graph_path.relative_to(out))] = digest(graph_path)
        inputs[str((case_dir / "case.json").relative_to(out))] = digest(case_dir / "case.json")
    plan = {"suite": suite, "replicas": replicas, "cases": cases, "tasks": tasks,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_sha256": source_map, "input_sha256": inputs,
            "analysis": "Whole paired seed trajectories; unweighted blocking over measurement phase."
                        "Burn-in uses the evaluated policy. Compare two 600s windows for synthetic drift."
                        "Report all results; no stopping or tuning based on ranking.",
            "historical_status": "New evaluation, not recovered original records."}
    write_json(out / "plan.json", plan)
    print(json.dumps({"plan": str(out / "plan.json"), "tasks": len(tasks),
                      "cases": [(c["name"], c["nodes"], c["links"]) for c in cases]}), flush=True)


EXTRA = ["replica", "phase", "window", "active_flows_before", "mean_utilization_before",
         "capacity_weighted_utilization_before", "labels_generated", "peak_queue",
         "solver_objective", "decision_note"]


def run_task(out_s, task, concurrency):
    assert stable_hash({k: v for k, v in task.items() if k != "task_hash"}) == task["task_hash"], "Stale task hash"
    out = Path(out_s)
    target = out / "tasks" / task["id"]
    result_path, log_path = target / "summary.json", target / "requests.csv.gz"
    if result_path.exists():
        prior = json.loads(result_path.read_text())
        assert stable_hash({k: v for k, v in prior.items() if k != "completion_hash"}) == prior["completion_hash"], "Changed completion record"
        assert prior["task_hash"] == task["task_hash"]
        assert digest(log_path) == prior["log_sha256"]
        return {"id": task["id"], "status": "verified_existing", "seconds": prior["seconds"]}
    target.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with np.load(out / task["graph"]) as data:
        graph = SparseGraph(int(data["n"]), data["edge_index"], data["edge_attr"],
                            data["link_id"], task["topology"])
    with gzip.open(out / task["trace"], "rt") as f:
        raw = json.load(f)
    trace = [Request(**{**d, "qos": QoSClass(**d["qos"])}) for d in raw]
    solver = solver_for(task["method"], task["replica"])
    reset = getattr(solver, "reset", None)
    if reset:
        reset(graph)
    if task["checkpoint"]:
        assert digest(ROOT / task["checkpoint"]) == task["checkpoint_sha256"]
    holding = []
    measure_start = task["config"]["burn_seconds"]
    buckets = {}
    temp_log = target / "requests.csv.gz.partial"
    manifest = {"task": task, "python": platform.python_version(), "numpy": np.__version__,
                "host": platform.node(), "cpus_available": os.cpu_count(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                "parallel_workers": concurrency, "timing_scope": "Concurrent throughput run, not isolated latency",
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if task["checkpoint"]:
        import torch
        manifest["torch"] = torch.__version__
        manifest["torch_threads"] = torch.get_num_threads()
    write_json(target / "manifest.json", manifest)
    with gzip.open(temp_log, "wt", newline="", compresslevel=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS) + EXTRA)
        writer.writeheader()
        for request in trace:
            still = []
            for departure, rows, bandwidth in holding:
                if departure <= request.arrival:
                    graph.release(rows, bandwidth)
                else:
                    still.append((departure, rows, bandwidth))
            holding = still
            free, cap = graph.edge_attr[:, A_BW_FREE], graph.edge_attr[:, A_BW_CAP]
            utilization = float(np.mean(1.0 - free / cap))
            weighted = float(np.sum(cap - free) / np.sum(cap))
            assert np.min(free) >= -1e-6 and np.max(free - cap) < 1e-6
            active = len(holding)
            adj = graph.adjacency()
            verdict = oracle.solve_request(graph, request, adj=adj)
            clock = time.perf_counter_ns()
            decision = solver.route(graph, request, adj)
            elapsed = time.perf_counter_ns() - clock
            evaluation = evaluate_path(graph, decision.path, request) if decision.path else None
            if evaluation is not None:
                assert evaluation.satisfied, "Invalid candidate must not be scored as an admission"
            admitted = evaluation is not None and evaluation.satisfied
            if task["method"].startswith("exact_"):
                assert admitted == verdict.feasible, "Exact baseline disagrees with feasibility audit"
            if admitted:
                graph.reserve(evaluation.rows, request.bandwidth)
                if request.bandwidth > 0:
                    holding.append((request.arrival + request.duration, evaluation.rows, request.bandwidth))
            phase = "burn_in" if request.arrival < measure_start else "measurement"
            window = -1 if phase == "burn_in" else (int((request.arrival - measure_start) // 600)
                       if "measure_seconds" in task["config"] else 0)
            row = record_from(request, decision, evaluation, verdict,
                              method=task["method"], seed=task["run_seed"], split="test",
                              topology=graph.name, route_time_ns=elapsed, admitted=admitted,
                              blocked=bool(verdict.feasible and not admitted), load_offered=task["config"]["load"]).as_row()
            st = getattr(solver, "last_stats", None)
            row.update(replica=task["replica"], phase=phase, window=window,
                       active_flows_before=active, mean_utilization_before=utilization,
                       capacity_weighted_utilization_before=weighted,
                       labels_generated=getattr(st, "labels_generated", None),
                       peak_queue=getattr(st, "peak_queue", None),
                       solver_objective=getattr(st, "objective_value", None), decision_note=decision.note)
            writer.writerow(row)
            for key in [phase, f"{phase}_window_{window}"]:
                bucket = buckets.setdefault(key, {"requests": 0, "admitted": 0, "feasible": 0,
                                                  "utilization_sum": 0., "active_sum": 0,
                                                  "route_time_ns_sum": 0})
                bucket["requests"] += 1
                bucket["admitted"] += int(admitted)
                bucket["feasible"] += int(verdict.feasible)
                bucket["utilization_sum"] += utilization
                bucket["active_sum"] += active
                bucket["route_time_ns_sum"] += elapsed
    temp_log.replace(log_path)
    for b in buckets.values():
        b["blocking"] = 1 - b["admitted"] / b["requests"]
        b["mean_utilization"] = b["utilization_sum"] / b["requests"]
        b["mean_active_flows"] = b["active_sum"] / b["requests"]
    result = {"task_hash": task["task_hash"], "task": task["id"], "buckets": buckets,
              "seconds": time.monotonic() - started, "log_sha256": digest(log_path),
              "first_arrival": trace[0].arrival, "last_arrival": trace[-1].arrival,
              "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    result["completion_hash"] = stable_hash(result)
    write_json(result_path, result)
    return {"id": task["id"], "status": "complete", "seconds": result["seconds"],
            "blocking": buckets["measurement"]["blocking"]}


def execute(out, workers, methods=None, cases=None):
    out = Path(out)
    plan = json.loads((out / "plan.json").read_text())
    for relative, expected in plan["source_sha256"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Code changed after freezing: {relative}")
    for relative, expected in plan["input_sha256"].items():
        assert digest(out / relative) == expected, relative
    tasks = [t for t in plan["tasks"] if (not methods or t["method"] in methods)
             and (not cases or t["case"] in cases)]
    for task in tasks:
        assert stable_hash({k: v for k, v in task.items() if k != "task_hash"}) == task["task_hash"], "Stale task hash"
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_task, str(out), t, workers): t["id"] for t in tasks}
        for future in as_completed(futures):
            result = future.result()
            print(json.dumps(result), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--suite", choices=["legacy_baselines", "scaling", "carriers"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replicas", type=int, default=10)
    p.add_argument("--smoke-requests", type=int)
    e = sub.add_parser("execute")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--workers", type=int, default=12)
    e.add_argument("--methods", help="Comma separated subset of already frozen methods")
    e.add_argument("--cases", help="Comma separated subset of already frozen cases")
    args = ap.parse_args()
    if args.command == "prepare":
        prepare(args.suite, args.out, args.replicas, args.smoke_requests)
    else:
        execute(args.out, args.workers, args.methods.split(",") if args.methods else None,
                args.cases.split(",") if args.cases else None)


if __name__ == "__main__":
    main()
