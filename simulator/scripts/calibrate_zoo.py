from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gtnq import oracle
from gtnq.datasets import FrozenSets
from gtnq.solvers import build as build_solver

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


TARGET_FN = 0.910


CHOSEN = {"TataNld": 0.001, "GtsCe": 0.001, "Colt": 0.001,
          "UsCarrier": 0.0005, "Cogentco": 0.0005, "Kdl": 0.0005}

SCAN = (0.003, 0.001, 0.0005, 0.0002, 0.0001)


def _config(name: str, loss_hi: float, requests: int) -> dict:
    base = yaml.safe_load(open(os.path.join(SIM, "configs", "base.yaml")))["data"]
    cfg = dict(base)
    cfg["requests_per_topology"] = requests
    cfg["bandwidth_range"] = [10.0, 100.0]
    cfg["link"] = dict(base["link"])
    cfg["link"]["loss"] = [0.0, loss_hi]
    cfg["splits"] = dict(base["splits"])
    cfg["splits"]["test"] = [{"kind": "zoo", "name": name}]
    return cfg


def measure(name: str, loss_hi: float, requests: int, candidates: bool = True) -> dict:
    sets = FrozenSets(_config(name, loss_hi, requests))
    episode = sets.split("test")[0]
    graph, reqs = episode.graph, sets.requests_for(episode, 0)
    adj = graph.adjacency()
    yen = build_solver({"name": "yen_filter", "k": 32}) if candidates else None

    feasible = 0
    per_class: dict[str, list[int]] = {}
    hops: list[int] = []
    sizes: list[int] = []
    for request in reqs:
        result = oracle.solve_request(graph, request, adj=adj)
        slot = per_class.setdefault(request.qos.name, [0, 0])
        slot[1] += 1
        if not result.feasible:
            continue
        feasible += 1
        slot[0] += 1
        hops.append(len(result.path) - 1)
        if yen is not None:
            seen = set()
            for path in yen.enumerate(graph, request, adj):
                seen.add(tuple(path))
                if len(seen) >= 8:
                    break
            sizes.append(len(seen))
    return dict(
        n=graph.n, links=graph.num_links,
        degree=2.0 * graph.num_links / graph.n,
        fn=feasible / len(reqs),
        per_class={k: v[0] / v[1] for k, v in per_class.items()},
        hops=float(np.mean(hops)) if hops else 0.0,
        candidates=float(np.mean(sizes)) if sizes else 0.0,
        single=sum(1 for s in sizes if s <= 1) / max(len(sizes), 1),
        load=0.6 * graph.num_links / 43.0,
    )


def do_scan(requests: int) -> None:
    print(f"loss scan, {requests} requests on an empty graph\n")
    print(f"{'loss_hi':>9}" + "".join(f"{n:>11}" for n in CHOSEN))
    table = {}
    for loss_hi in SCAN:
        row = []
        for name in CHOSEN:
            m = measure(name, loss_hi, requests, candidates=False)
            table[(loss_hi, name)] = m["fn"]
            row.append(m["fn"])
        print(f"{loss_hi:>9.5f}" + "".join(f"{v:>11.3f}" for v in row))
    print(f"\nrule: the point nearest F/N = {TARGET_FN}")
    for name in CHOSEN:
        best = min(SCAN, key=lambda h: abs(table[(h, name)] - TARGET_FN))
        flag = "" if best == CHOSEN[name] else "   <-- DIFFERS FROM configs/e3_zoo.yaml"
        print(f"  {name:<11} rule picks {best:<8} config has {CHOSEN[name]}{flag}")


def do_verify(requests: int) -> int:
    print(f"chosen values, {requests} requests on an empty graph "
          f"(USNET reference: F/N {TARGET_FN}, mean |C| 4.93)\n")
    print(f"{'network':<11}{'V':>5}{'L':>5}{'deg':>6}{'loss':>9}{'F/N':>7}"
          f"{'|C|':>7}{'|C|=1':>8}{'hops':>7}{'load':>7}")
    bad = 0
    for name, loss_hi in CHOSEN.items():
        m = measure(name, loss_hi, requests)
        print(f"{name:<11}{m['n']:>5}{m['links']:>5}{m['degree']:>6.2f}{loss_hi:>9.5f}"
              f"{m['fn']:>7.3f}{m['candidates']:>7.2f}{m['single']:>8.2f}"
              f"{m['hops']:>7.1f}{m['load']:>7.2f}")

        if not 0.80 <= m["fn"] <= 0.97:
            print(f"           ^ F/N outside [0.80, 0.97]; gate G1 is not met")
            bad += 1
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true", help="run the full loss scan")
    ap.add_argument("--requests", type=int, default=400)
    args = ap.parse_args()
    if args.scan:
        do_scan(args.requests)
        return 0
    bad = do_verify(args.requests)
    print()
    print("Zoo calibration holds." if not bad
          else f"{bad} topologies are out of calibration.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
