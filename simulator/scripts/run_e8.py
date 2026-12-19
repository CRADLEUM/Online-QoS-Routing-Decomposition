from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from gtnq import oracle as oracle_mod
from gtnq import timing
from gtnq.datasets import FrozenSets


SWEEP = [
    ("usnet",     {"kind": "named", "name": "usnet"},                            0.6,   None),
    ("ba100",     {"kind": "barabasi_albert", "n": 100, "m": 2, "name": "ba100"}, 2.7,  None),
    ("wax100",    {"kind": "waxman", "n": 100, "name": "wax100"},                 4.2,  None),
    ("ba200",     {"kind": "barabasi_albert", "n": 200, "m": 2, "name": "ba200"}, 5.5,  None),
    ("wax200",    {"kind": "waxman", "n": 200, "beta": 0.05, "name": "wax200"},   5.7,  None),
    ("ba500",     {"kind": "barabasi_albert", "n": 500, "m": 2, "name": "ba500"}, 13.9, None),
    ("wax500",    {"kind": "waxman", "n": 500, "beta": 0.02, "name": "wax500"},   14.9, None),
    ("cogentco",  {"kind": "zoo", "name": "Cogentco"},                            0.104, 0.0005),
    ("kdl",       {"kind": "zoo", "name": "Kdl"},                                 0.112, 0.0005),
]


def measure(label, spec, load, loss_hi, base, requests, warmup, seed_index):

    data = dict(base)
    data["requests_per_topology"] = requests
    data["bandwidth_range"] = [10.0, 100.0]
    data["poisson_load"] = load
    data["mean_duration"] = 60.0
    if loss_hi is not None:
        data["link"] = dict(base["link"])
        data["link"]["loss"] = [0.0, loss_hi]
    data["splits"] = dict(base["splits"])
    data["splits"]["test"] = [spec]

    sets = FrozenSets(data)
    episode = sets.split("test")[0]
    graph = episode.graph.copy()
    graph.reset_reservations()
    trace = sorted(sets.requests_for(episode, seed_index), key=lambda r: r.arrival)


    adj0 = graph.adjacency()
    timing.warm_up(lambda: oracle_mod.solve_request(graph, trace[0], adj=adj0),
                   rounds=warmup)

    samples, feasible, hops = [], 0, []
    holding: list[tuple[float, list[int], float]] = []
    for request in trace:
        now = request.arrival
        still = []
        for release_at, rows, amount in holding:
            if release_at <= now:
                graph.release(rows, amount)
            else:
                still.append((release_at, rows, amount))
        holding = still

        adj = graph.adjacency()
        with timing.Stopwatch() as watch:
            result = oracle_mod.solve_request(graph, request, adj=adj)
        samples.append(watch.elapsed_ns)

        if result.feasible:
            feasible += 1
            hops.append(len(result.path) - 1)
            if request.bandwidth > 0:
                rows = graph.rows_for_path(result.path)
                graph.reserve(rows, request.bandwidth)
                holding.append((now + request.duration, rows, request.bandwidth))

    stats = timing.summarise_ns(samples).as_dict("us")
    stats.update(topology=label, nodes=graph.n, links=graph.num_links,
                 degree_mean=round(graph.degree_mean(), 2), load=load,
                 feasible_share=round(feasible / max(len(trace), 1), 3),
                 mean_hops=round(sum(hops) / max(len(hops), 1), 1))
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/e8")
    ap.add_argument("--requests", type=int, default=800)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed-index", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated topology labels")
    args = ap.parse_args()

    timing.pin_threads(1)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = yaml.safe_load(open(os.path.join(here, "configs", "base.yaml")))["data"]

    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    rows = []
    for label, spec, load, loss_hi in SWEEP:
        if wanted and label not in wanted:
            continue
        row = measure(label, spec, load, loss_hi, base,
                      args.requests, args.warmup, args.seed_index)
        rows.append(row)
        print(f"  {label:<10} n={row['nodes']:<5} done "
              f"median={row['median_us']:.0f}us p95={row['p95_us']:.0f}us", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "timing.json"), "w") as fh:
        json.dump(rows, fh, indent=1)

    print(f"\nE8: exact Pareto label-setting search, {args.requests} requests per "
          f"topology,\n    threads pinned, adjacency built outside the timer, "
          f"{args.warmup} warm-up rounds.\n")
    head = (f"{'topology':<10}{'|V|':>6}{'|E|':>6}{'deg':>6}{'load':>7}"
            f"{'F/N':>7}{'hops':>6}{'median':>9}{'p95':>9}{'p99':>9}{'max':>9}")
    print(head)
    print("-" * len(head))
    for r in rows:
        print(f"{r['topology']:<10}{r['nodes']:>6}{r['links']:>6}"
              f"{r['degree_mean']:>6.2f}{r['load']:>7.3f}{r['feasible_share']:>7.3f}"
              f"{r['mean_hops']:>6.1f}{r['median_us']:>9.0f}{r['p95_us']:>9.0f}"
              f"{r['p99_us']:>9.0f}{r['max_us']:>9.0f}")
    print("\nall times in microseconds; compare against Table 9, where the "
          "learned\npolicy's median is 2069 us and the congestion rule's 1092 us "
          "on usnet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
