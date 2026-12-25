import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from gtnq import graph as G, oracle
from gtnq.qos import QoSClass, Request, evaluate_path
from gtnq.solvers.classical import YenKShortestFiltered
from gtnq.solvers.exact_online import ExactInverseBandwidth
from gtnq.solvers.online import CongestionAwareCandidates
from gtnq.solvers.search_baselines import CandidateGenerator, CandidateRule, FirstFeasible, TwoStepSearch

CFG = {"delay_ms": [1., 20.], "capacities": [100., 400., 1000.], "loss": [0., .01]}
rng = np.random.default_rng(5)
n_req = feasible = 0
for trial in range(120):
    n = int(rng.integers(6, 9))
    spec = {"kind": "waxman", "n": n, "beta": .6, "name": "t"} if trial % 2 else {"kind": "barabasi_albert", "n": n, "m": 2, "name": "t"}
    g = G.build(spec, rng, CFG)
    g.edge_attr[:, 3] = g.edge_attr[:, 1] * rng.uniform(.02, 1, len(g.edge_attr))
    adj = g.adjacency()
    edges = {(u, e[0]) for u in range(n) for e in adj[u]}
    for _ in range(6):
        s, t = map(int, rng.choice(n, 2, replace=False))
        q = QoSClass(name="q", d_max=float(rng.uniform(10, 60)), b_min=1., l_max=float(rng.uniform(.002, .03)), weight=1.)
        r = Request(idx=0, src=s, dst=t, qos=q, bandwidth=float(rng.uniform(10, 100)), arrival=0., duration=1.)
        good = []
        others = [v for v in range(n) if v not in (s, t)]
        for k in range(len(others) + 1):
            for mid in itertools.permutations(others, k):
                p = [s, *mid, t]
                if all(h in edges for h in zip(p, p[1:])):
                    ev = evaluate_path(g, p, r)
                    if ev.satisfied:
                        good.append((ev.delay, p, sum(1 / g.edge_attr[j, 3] for j in ev.rows)))
        good.sort(key=lambda x: x[0])
        got = list(CandidateGenerator(10**6).enumerate(g, r, adj))
        assert got == [p for _, p, _ in good]
        for k in (1, 3, 8, 32):
            assert list(CandidateGenerator(k).enumerate(g, r, adj)) == list(YenKShortestFiltered(k=k).enumerate(g, r, adj))
            assert CandidateRule(k, 4).route(g, r, adj).path == CongestionAwareCandidates(k=k, candidates=4).route(g, r, adj).path
        full = CandidateRule(10**6, 10**6).route(g, r, adj).path
        best = ExactInverseBandwidth().route(g, r, adj).path
        two = TwoStepSearch().route(g, r, adj).path
        ok = oracle.solve_request(g, r, adj=adj).feasible
        assert ok == bool(good) == (full is not None) == (best is not None) == (two is not None)
        assert FirstFeasible(10**6).route(g, r, adj).path == (good[0][1] if good else None)
        if ok:
            cost = lambda p: sum(1 / g.edge_attr[j, 3] for j in g.rows_for_path(p))
            assert abs(cost(full) - cost(best)) < 1e-12 and abs(cost(best) - min(c for *_, c in good)) < 1e-12
            assert evaluate_path(g, two, r).satisfied
        n_req += 1; feasible += ok
print(f"PASS: {n_req} requests, {feasible} feasible, against brute force and the earlier generator")
