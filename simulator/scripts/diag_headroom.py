from __future__ import annotations
import argparse, os, sys, json

import numpy as np

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SIM)

from gtnq import config as config_mod, oracle as oracle_mod, stats
from gtnq.stats import mcnemar
from gtnq.datasets import FrozenSets
from gtnq.graph import A_BW_FREE
from gtnq.qos import evaluate_path
from gtnq.runner import seeds_for
from gtnq.solvers.classical import YenKShortestFiltered


def candidates(yen, graph, request, adj, m):
    out, seen = [], set()
    for p in yen.enumerate(graph, request, adj):
        k = tuple(p)
        if k in seen:
            continue
        seen.add(k)
        out.append(p)
        if len(out) >= m:
            break
    return out


def pick_first(g, r, adj, paths, evs, rng, fut):      return 0
def pick_last(g, r, adj, paths, evs, rng, fut):       return len(paths) - 1
def pick_random(g, r, adj, paths, evs, rng, fut):     return int(rng.integers(len(paths)))
def pick_min_hops(g, r, adj, paths, evs, rng, fut):
    return int(np.argmin([e.hops for e in evs]))
def pick_max_bottleneck(g, r, adj, paths, evs, rng, fut):

    return int(np.argmax([e.bottleneck_bw - r.bandwidth for e in evs]))
def pick_min_sum_util(g, r, adj, paths, evs, rng, fut):
    ea = g.edge_attr
    scores = []
    for e in evs:
        free = ea[e.rows, A_BW_FREE]
        scores.append(float(np.sum(r.bandwidth / np.maximum(free, 1e-9))))
    return int(np.argmin(scores))
def pick_min_max_util(g, r, adj, paths, evs, rng, fut):
    ea = g.edge_attr
    scores = []
    for e in evs:
        free = ea[e.rows, A_BW_FREE]
        scores.append(float(np.max(r.bandwidth / np.maximum(free, 1e-9))))
    return int(np.argmin(scores))


def make_clairvoyant(window):

    def pick(g, r, adj, paths, evs, rng, fut):
        if len(paths) == 1 or not fut:
            return 0
        best_i, best_n = 0, -1
        for i, e in enumerate(evs):
            if r.bandwidth > 0:
                g.reserve(e.rows, r.bandwidth)
            a2 = g.adjacency()
            n = 0
            for f in fut:
                n += bool(oracle_mod.solve_request(g, f, adj=a2).feasible)
            if r.bandwidth > 0:
                g.release(e.rows, r.bandwidth)
            if n > best_n:
                best_i, best_n = i, n
        return best_i
    pick.__name__ = f"clairvoyant_w{window}"
    return pick


def run(episode, trace, picker, m, yen_k, seed):
    rng = np.random.default_rng(seed)
    yen = YenKShortestFiltered(k=yen_k)
    graph = episode.graph.copy()
    graph.reset_reservations()
    holding = []
    admitted_by_idx, feasible_by_idx = {}, {}
    choice_hist = np.zeros(m, dtype=int)
    n_cand = []
    window = getattr(picker, "_window", 0)

    for pos, request in enumerate(trace):
        now = request.arrival
        keep = []
        for rel, rows, amt in holding:
            if rel <= now:
                graph.release(rows, amt)
            else:
                keep.append((rel, rows, amt))
        holding = keep

        adj = graph.adjacency()
        feasible_by_idx[request.idx] = bool(
            oracle_mod.solve_request(graph, request, adj=adj).feasible)

        paths = candidates(yen, graph, request, adj, m)
        n_cand.append(len(paths))
        if not paths:
            admitted_by_idx[request.idx] = 0.0
            continue
        evs = [evaluate_path(graph, p, request) for p in paths]
        fut = trace[pos + 1: pos + 1 + window] if window else ()
        choice = picker(graph, request, adj, paths, evs, rng, fut)
        choice_hist[min(choice, m - 1)] += 1
        ev = evs[choice]
        if ev.satisfied:
            admitted_by_idx[request.idx] = 1.0
            if request.bandwidth > 0:
                graph.reserve(ev.rows, request.bandwidth)
                holding.append((now + request.duration, ev.rows, request.bandwidth))
        else:
            admitted_by_idx[request.idx] = 0.0
    return admitted_by_idx, feasible_by_idx, choice_hist, float(np.mean(n_cand))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(SIM, "configs/e4_online.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--topology", default="usnet")
    ap.add_argument("--load", type=float, default=0.6)
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = config_mod.load(args.config, [
        f"data.poisson_load={args.load}",
        f"data.requests_per_topology={args.requests}"])
    sets = FrozenSets(cfg["data"])
    eps = [e for e in sets.split(args.split) if args.topology in e.graph.name]
    if not eps:
        raise SystemExit(f"no {args.topology} episode in split {args.split}: "
                         f"{[e.graph.name for e in sets.split(args.split)]}")
    episode = eps[0]
    seeds = seeds_for(cfg, args.seeds)

    clair = make_clairvoyant(args.window)
    clair._window = args.window
    pickers = [pick_first, pick_last, pick_random, pick_min_hops,
               pick_max_bottleneck, pick_min_sum_util, pick_min_max_util, clair]

    print(f"topology    : {episode.graph.name}  ({episode.graph.n} nodes, "
          f"{episode.graph.num_edges} directed edges)")
    print(f"load        : {args.load} req/s   requests: {args.requests}   "
          f"seeds: {args.seeds}")
    print(f"candidates  : M={args.m} from Yen(k={args.m * 4}), identical for every picker")
    print(f"lookahead   : clairvoyant sees the next {args.window} arrivals\n")

    results, hists, ncand = {}, {}, {}
    for picker in pickers:
        name = picker.__name__.replace("pick_", "")
        per_seed_adm, per_seed_feas, hist = [], [], np.zeros(args.m, dtype=int)
        nc = []
        for replica, seed in enumerate(seeds):
            trace = sorted(sets.requests_for(episode, replica), key=lambda r: r.arrival)
            adm, feas, h, c = run(episode, trace, picker, args.m, args.m * 4, seed)
            per_seed_adm.append(adm)
            per_seed_feas.append(feas)
            hist += h
            nc.append(c)
        results[name] = (per_seed_adm, per_seed_feas)
        hists[name] = hist
        ncand[name] = float(np.mean(nc))
        blocking = 1.0 - np.mean([np.mean(list(a.values())) for a in per_seed_adm])
        print(f"  {name:<18} blocking {blocking:.4f}")

    print("\n" + "=" * 70)
    print("Blocking, and the paired difference against pick_first (= yen_filter)")
    print(f"{'picker':<18}{'blocking':>10}{'vs first':>11}   "
          f"{'paired admission delta [95% CI]':<34}")
    print("-" * 78)
    base_adm = results["first"][0]
    rows = []
    for name, (adm, feas) in results.items():
        blocking = 1.0 - np.mean([np.mean(list(a.values())) for a in adm])
        ga, gb = [], []
        for a, b in zip(adm, base_adm):
            shared = sorted(set(a) & set(b))
            ga.append([a[i] for i in shared])
            gb.append([b[i] for i in shared])
        iv = stats.paired_difference(ga, gb)
        est, lo, hi = iv.point, iv.low, iv.high
        flag = "" if (lo <= 0 <= hi) else ("  BETTER" if est > 0 else "  WORSE")
        rows.append((blocking, name, est, lo, hi, flag))
    for blocking, name, est, lo, hi, flag in sorted(rows):
        rel = "" if name == "first" else f"{(blocking / (1 - np.mean([np.mean(list(a.values())) for a in base_adm])) - 1) * 100:+.1f}%"
        print(f"{name:<18}{blocking:>10.4f}{rel:>11}   "
              f"{est:+.4f} [{lo:+.4f}, {hi:+.4f}]{flag}")

    print("\nChoice index histogram (share of decisions taking candidate i):")
    print(f"{'picker':<18}" + "".join(f"{i:>7}" for i in range(args.m)) + "   mean |C|")
    for name in results:
        h = hists[name]
        tot = max(int(h.sum()), 1)
        print(f"{name:<18}" + "".join(f"{x / tot:>7.3f}" for x in h) +
              f"   {ncand[name]:>7.2f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({n: {"blocking": float(1.0 - np.mean(
                [np.mean(list(a.values())) for a in results[n][0]])),
                "hist": hists[n].tolist()} for n in results}, fh, indent=2)


if __name__ == "__main__":
    main()
