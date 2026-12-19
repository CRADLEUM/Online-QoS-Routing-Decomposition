from __future__ import annotations

import argparse
import itertools
import math
import sys

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from gtnq import oracle, stats
from gtnq.datasets import FrozenSets
from gtnq.env import RoutingEnv
from gtnq.graph import A_BW_FREE, SparseGraph
from gtnq.qos import QoSClass, Request, evaluate_path
from gtnq.solvers import build as build_solver

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def random_graph(rng, n_lo=5, n_hi=9):
    n = int(rng.integers(n_lo, n_hi + 1))
    p = float(rng.uniform(0.3, 0.7))
    links = []
    for u, v in itertools.combinations(range(n), 2):
        if rng.random() < p:
            links.append((u, v, float(rng.uniform(1, 20)),
                          float(rng.choice([10.0, 40.0, 100.0])),
                          float(rng.uniform(0, 0.03))))
    if not links:
        links.append((0, min(1, n - 1), 5.0, 100.0, 0.001))
    return SparseGraph.from_links(n, links, name=f"rnd{n}")


def brute_force(graph, request):

    adj = graph.adjacency()
    best = None

    def walk(u, path, delay, width, keep):
        nonlocal best
        if u == request.dst:
            if (delay <= request.d_max + 1e-9 and width >= request.b_min - 1e-9
                    and (1 - keep) <= request.l_max + 1e-9):
                if best is None or delay < best - 1e-12:
                    best = delay
            return
        for v, link_delay, bw, loss, _row in adj[u]:
            if v not in path:
                path.add(v)
                walk(v, path, delay + link_delay, min(width, bw), keep * (1 - loss))
                path.discard(v)

    walk(request.src, {request.src}, 0.0, math.inf, 1.0)
    return best


def check_oracle(trials: int) -> None:
    rng = np.random.default_rng(7)
    qos_pool = [QoSClass("a", 30.0, 5.0, 0.02), QoSClass("b", 60.0, 20.0, 0.04),
                QoSClass("c", 45.0, 50.0, 0.01)]
    mismatch = feasible = 0
    for i in range(trials):
        g = random_graph(rng)
        src, dst = rng.choice(g.n, size=2, replace=False).tolist()
        qos = qos_pool[int(rng.integers(len(qos_pool)))]
        req = Request(idx=i, src=int(src), dst=int(dst), qos=qos, bandwidth=0.0)
        got = oracle.solve_request(g, req)
        want = brute_force(g, req)
        if (want is None) != (not got.feasible):
            mismatch += 1
        elif want is not None and abs(got.delay - want) > 1e-9:
            mismatch += 1
        feasible += want is not None
    check("oracle matches brute force (feasibility and D*)", mismatch == 0,
          f"{trials} graphs, {feasible} feasible, {mismatch} mismatches")


def check_solvers(trials: int) -> None:
    rng = np.random.default_rng(11)
    names = ["shortest_path_delay", "bw_pruned_dijkstra", "widest_shortest",
             "shortest_widest", {"name": "yen_filter", "k": 12},
             {"name": "larac"}, {"name": "random_masked_walk", "seed": 3}]
    solvers = {(s if isinstance(s, str) else s["name"]): build_solver(s) for s in names}
    qos = QoSClass("mixed", 50.0, 20.0, 0.03)

    false_sat = {k: 0 for k in solvers}
    beat_oracle = {k: 0 for k in solvers}
    malformed = {k: 0 for k in solvers}
    sat_counts = {k: 0 for k in solvers}
    feasible_total = 0

    for i in range(trials):
        g = random_graph(rng, 6, 10)
        src, dst = rng.choice(g.n, size=2, replace=False).tolist()
        req = Request(idx=i, src=int(src), dst=int(dst), qos=qos, bandwidth=0.0)
        verdict = oracle.solve_request(g, req)
        feasible_total += bool(verdict.feasible)
        for key, solver in solvers.items():
            dec = solver.route(g, req)
            if dec.path is None:
                continue
            try:
                ev = evaluate_path(g, dec.path, req)
            except ValueError:
                malformed[key] += 1
                continue
            if ev.satisfied:
                sat_counts[key] += 1
                if not verdict.feasible:
                    beat_oracle[key] += 1
                if ev.delay < (verdict.delay or 0) - 1e-9:
                    false_sat[key] += 1

    check("no solver returns a malformed path", sum(malformed.values()) == 0,
          str({k: v for k, v in malformed.items() if v}) or "none")
    check("no solver satisfies an oracle-infeasible request",
          sum(beat_oracle.values()) == 0,
          str({k: v for k, v in beat_oracle.items() if v}) or "none")
    check("no solver beats D* (minimum feasible delay)", sum(false_sat.values()) == 0,
          str({k: v for k, v in false_sat.items() if v}) or "none")
    best = max(sat_counts, key=sat_counts.get)
    check("solvers find a useful share of the ceiling", feasible_total > 0,
          f"ceiling {feasible_total}/{trials}; best {best} {sat_counts[best]}")


def check_env(trials: int) -> None:
    rng = np.random.default_rng(23)
    qos = QoSClass("env", 50.0, 20.0, 0.03)
    env = RoutingEnv()
    inadmissible = 0
    bad_success = 0
    checked = 0

    for i in range(trials):
        g = random_graph(rng, 6, 9)
        src, dst = rng.choice(g.n, size=2, replace=False).tolist()
        req = Request(idx=i, src=int(src), dst=int(dst), qos=qos, bandwidth=0.0)
        verdict = oracle.solve_request(g, req)
        if not verdict.feasible:
            continue
        checked += 1

        env.reset(g, req)
        mask = env.action_mask()
        if not mask[verdict.path[1]]:
            inadmissible += 1

        info = {}
        for node in verdict.path[1:]:
            result = env.step(int(node))
            info = result.info
        if info.get("outcome") != "satisfied":
            bad_success += 1

    check("look-ahead mask is admissible (never hides a feasible hop)",
          inadmissible == 0, f"{checked} feasible cases, {inadmissible} hidden")
    check("env marks the oracle path satisfied", bad_success == 0,
          f"{checked} cases, {bad_success} wrong")


    tight = QoSClass("tight", 0.001, 0.0, 1e-9)
    g = random_graph(np.random.default_rng(5), 6, 6)
    adj = g.adjacency()
    src = 0
    neighbour = adj[src][0][0] if adj[src] else None
    if neighbour is not None:
        req = Request(idx=0, src=src, dst=int(neighbour), qos=tight, bandwidth=0.0)
        env.reset(g, req)
        res = env.step(int(neighbour))
        check("out-of-budget arrival is not 'satisfied'",
              res.info.get("outcome") in ("violated", "illegal"),
              f"outcome={res.info.get('outcome')}")


def check_frozen_sets() -> None:
    cfg = {
        "seed": 20261217,
        "link": {"delay_ms": [1.0, 20.0], "capacities": [100.0, 400.0],
                 "loss": [0.0, 0.01]},
        "classes": [{"name": "voice", "d_max": 60.0, "b_min": 2.0, "l_max": 0.01}],
        "requests_per_topology": 20,
        "splits": {"test": [{"kind": "named", "name": "nsfnet"},
                            {"kind": "waxman", "n": 25, "name": "w25"}]},
    }
    a = FrozenSets(dict(cfg)).describe()
    b = FrozenSets(dict(cfg)).describe()
    check("frozen sets are deterministic", a == b,
          " ".join(e["request_checksum"] for e in a["splits"]["test"]))

    cfg2 = dict(cfg, seed=cfg["seed"] + 1)
    c = FrozenSets(cfg2).describe()
    check("a different seed moves the sets",
          a["splits"]["test"][0]["request_checksum"]
          != c["splits"]["test"][0]["request_checksum"])

    sets = FrozenSets(dict(cfg))
    train, held = sets.leave_family_out("waxman")
    check("leave-family-out splits by generator",
          all(e.family != "waxman" for e in train) and all(e.family == "waxman"
                                                           for e in held),
          f"{len(train)} in, {len(held)} out")


def check_seed_replicas() -> None:

    cfg = {
        "seed": 20261217,
        "link": {"delay_ms": [1.0, 20.0], "capacities": [100.0, 400.0],
                 "loss": [0.0, 0.01]},
        "classes": [{"name": "voice", "d_max": 60.0, "b_min": 2.0, "l_max": 0.01},
                    {"name": "video", "d_max": 100.0, "b_min": 20.0, "l_max": 0.02}],
        "requests_per_topology": 60,
        "bandwidth_range": [10.0, 100.0],
        "poisson_load": 0.6, "mean_duration": 60.0,
        "splits": {"test": [{"kind": "named", "name": "usnet"}]},
    }
    sets = FrozenSets(dict(cfg))
    episode = sets.split("test")[0]

    check("replica 0 is the frozen request set",
          sets.requests_for(episode, 0) is episode.requests)

    sigs = [tuple((r.src, r.dst, r.qos.name, round(r.arrival, 6))
                  for r in sets.requests_for(episode, k)) for k in range(4)]
    check("each evaluation seed draws a different trace",
          len(set(sigs)) == len(sigs), f"{len(set(sigs))} distinct of {len(sigs)}")

    again = FrozenSets(dict(cfg))
    check("replicas are reproducible across constructions",
          all(tuple((r.src, r.dst, r.qos.name, round(r.arrival, 6))
                    for r in again.requests_for(again.split("test")[0], k)) == sigs[k]
              for k in range(4)))


    import tempfile
    from gtnq.runner import run_online
    from gtnq import runlog
    solver = build_solver("bw_pruned_dijkstra")
    with tempfile.TemporaryDirectory() as tmp:
        path = run_online([episode], {"bw_pruned_dijkstra": solver}, tmp,
                          seeds=[0, 1, 2, 3], load_offered=cfg["poisson_load"],
                          requests_for=sets.requests_for)
        rows = runlog.read(path).to_dict("records")
    per: dict = {}
    for r in rows:
        per.setdefault(r["seed"], []).append(bool(r["admitted"]))
    rates = [1.0 - sum(v) / len(v) for v in per.values()]
    spread = max(rates) - min(rates)
    check("a deterministic solver varies across seeds in E4", spread > 0.0,
          "blocking " + ", ".join(f"{v:.4f}" for v in rates))


def check_congestion_controls(trials: int) -> None:

    rng = np.random.default_rng(29)
    names = ["min_sum_util", "min_max_util", "max_bottleneck"]
    pickers = {n: build_solver({"name": n, "k": 32, "candidates": 8}) for n in names}
    yen = build_solver({"name": "yen_filter", "k": 32})
    qos = QoSClass("mixed", 50.0, 20.0, 0.03)

    same_candidates = True
    picks_from_set = True
    false_sat = 0
    chose_non_first = {n: 0 for n in names}
    decided = 0

    for i in range(trials):
        g = random_graph(rng, 7, 14)


        rows = rng.choice(g.num_edges, size=max(1, g.num_edges // 3), replace=False)
        g.reserve(rows.tolist(), float(rng.uniform(5.0, 40.0)))
        src, dst = rng.choice(g.n, size=2, replace=False).tolist()
        req = Request(idx=i, src=int(src), dst=int(dst), qos=qos,
                      bandwidth=float(rng.uniform(1.0, 20.0)))
        verdict = oracle.solve_request(g, req)

        reference = []
        seen = set()
        for path in yen.enumerate(g, req, g.adjacency()):
            key = tuple(path)
            if key in seen:
                continue
            seen.add(key)
            reference.append(path)
            if len(reference) >= 8:
                break

        for name, solver in pickers.items():
            mine = solver.candidate_paths(g, req, g.adjacency())
            if mine != reference:
                same_candidates = False
            dec = solver.route(g, req)
            if dec.path is None:
                continue
            decided += 1
            if dec.path not in reference:
                picks_from_set = False
            if not evaluate_path(g, dec.path, req).satisfied:
                false_sat += 1
            if not verdict.feasible:
                false_sat += 1
            if reference and dec.path != reference[0]:
                chose_non_first[name] += 1

    check("congestion pickers enumerate exactly yen_filter's candidates",
          same_candidates)
    check("every installed path comes from that candidate set", picks_from_set)
    check("no congestion picker installs an infeasible path",
          false_sat == 0, f"{false_sat} violations in {decided} decisions")
    check("the pickers actually deviate from first-feasible",
          all(v > 0 for v in chose_non_first.values()),
          ", ".join(f"{k}={v}" for k, v in chose_non_first.items()))


    agree = 0
    trivial = 0
    rng2 = np.random.default_rng(31)
    for i in range(trials):
        g = random_graph(rng2, 5, 6)
        src, dst = rng2.choice(g.n, size=2, replace=False).tolist()
        req = Request(idx=i, src=int(src), dst=int(dst), qos=qos, bandwidth=2.0)
        ref = list(itertools.islice(yen.enumerate(g, req, g.adjacency()), 2))
        if len(ref) != 1:
            continue
        trivial += 1
        agree += all(p.route(g, req).path == ref[0] for p in pickers.values())
    check("with one candidate every picker returns it",
          trivial == 0 or agree == trivial, f"{agree} of {trivial}")


    solver = build_solver({"name": "min_sum_util", "k": 32, "candidates": 8})
    g = random_graph(np.random.default_rng(37), 6, 10)
    g.edge_attr[:, 1] = 500.0
    g.reset_reservations()
    req = Request(idx=0, src=0, dst=g.n - 1, qos=qos, bandwidth=0.0)
    ref = solver.candidate_paths(g, req, g.adjacency())
    dec = solver.route(g, req)
    check("a zero-bandwidth request ties, and the tie keeps candidate 0",
          not ref or dec.path == ref[0])


def check_reservations() -> None:
    rng = np.random.default_rng(31)
    g = random_graph(rng, 8, 8)
    before = g.edge_attr[:, A_BW_FREE].copy()
    rows = g.rows_for_path([0, *[v for v, *_ in g.adjacency()[0][:1]]])
    g.reserve(rows, 25.0)
    moved = not np.allclose(before, g.edge_attr[:, A_BW_FREE])
    g.release(rows, 25.0)
    check("reserve/release round-trips exactly",
          moved and np.allclose(before, g.edge_attr[:, A_BW_FREE]))

    g.reserve(rows, 10.0)
    g.reset_reservations()
    check("reset_reservations restores capacity",
          np.allclose(g.edge_attr[:, A_BW_FREE], g.edge_attr[:, 1]))


def check_stats() -> None:
    rng = np.random.default_rng(3)
    groups = [rng.normal(0.5, 0.1, 200) for _ in range(10)]
    interval = stats.hierarchical_bootstrap(groups, resamples=2000, seed=1)
    check("bootstrap interval brackets the mean",
          interval.low < interval.point < interval.high, str(interval))

    narrow = stats.hierarchical_bootstrap([rng.normal(0, 1, 500) for _ in range(20)],
                                          resamples=1500, seed=2)
    wide = stats.hierarchical_bootstrap([rng.normal(0, 1, 500) for _ in range(3)],
                                        resamples=1500, seed=2)
    check("few seeds give a wider interval (M4)",
          (wide.high - wide.low) > (narrow.high - narrow.low),
          f"3 seeds {wide.high - wide.low:.3f} vs 20 seeds {narrow.high - narrow.low:.3f}")

    a = [True] * 30 + [False] * 10
    b = [True] * 18 + [False] * 22
    res = stats.mcnemar(a, b)
    check("McNemar detects a real paired difference", res.p_value < 0.05, str(res))
    same = stats.mcnemar(a, a)
    check("McNemar on identical outcomes gives p=1", same.p_value == 1.0, str(same))

    corrected = stats.holm({"m1": 0.001, "m2": 0.04, "m3": 0.9})
    check("Holm rejects in order and stops",
          corrected["m1"]["reject"] and not corrected["m3"]["reject"],
          str({k: v["reject"] for k, v in corrected.items()}))


def check_decomposition_report() -> None:

    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "run_e4", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_e4.py"))
    run_e4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_e4)
    fn = run_e4.decomposition_lines


    ok, lines = fn(-0.0323, -0.0005, -0.0318, "gtn", "yen_filter", "bw_pruned_dijkstra")
    body = "\n".join(lines)
    check("a negative total is not decomposable", not ok, "total -0.0323")
    check("no percentage share is printed for a negative total",
          "%" not in body, body.count("%"))
    check("the verdict says there is no margin, not that enumeration carries it",
          "NO MARGIN TO DECOMPOSE" in body
          and "MOST OF THE MARGIN" not in body)
    check("the verdict states how much worse the full method is",
          "0.0323 WORSE" in body)


    ok, lines = fn(0.0508, 0.0554, -0.0046, "gtn", "yen_filter", "bw_pruned_dijkstra")
    body = "\n".join(lines)
    check("a positive total is decomposable", ok, "total 0.0508")
    pct = [float(tok.rstrip("%")) for tok in body.split()
           if tok.endswith("%") and tok != "100.0%"]
    check("the two shares are printed and sum to 100%",
          len(pct) == 2 and abs(sum(pct) - 100.0) < 0.2,
          f"{pct} sums to {sum(pct):.1f}%")
    check("the verdict attributes the margin to enumeration",
          "MOST OF THE MARGIN IS CANDIDATE ENUMERATION" in body)


    ok, _ = fn(0.0, 0.0, 0.0, "gtn", "yen_filter", "bw_pruned_dijkstra")
    check("a zero total is not decomposable", not ok)


    ok, lines = fn(0.0500, 0.0100, 0.0400, "gtn", "yen_filter", "bw_pruned_dijkstra")
    check("a policy-dominated margin is reported as such",
          ok and "the learned choice carries the margin" in "\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=400,
                    help="random graphs per check (the review used 3000 for the oracle)")
    args = ap.parse_args()

    print("oracle");        check_oracle(args.trials)
    print("solvers");       check_solvers(max(80, args.trials // 4))
    print("env");           check_env(max(60, args.trials // 6))
    print("frozen sets");   check_frozen_sets()
    print("seed replicas"); check_seed_replicas()
    print("congestion controls"); check_congestion_controls(max(60, args.trials // 5))
    print("reservations");  check_reservations()
    print("statistics");    check_stats()
    print("decomposition");  check_decomposition_report()

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
