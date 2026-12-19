from __future__ import annotations

import math

from ..graph import A_BW_CAP, A_BW_FREE, SparseGraph
from ..qos import TOL, Request
from .base import Decision, register
from .classical import _gate, dijkstra


@register
class LeastLoaded:


    name = "least_loaded"

    def __init__(self, delay_weight: float = 1e-3, validate: bool = True):
        self.delay_weight = float(delay_weight)
        self.validate = bool(validate)

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        cap = graph.edge_attr[:, A_BW_CAP]
        w = self.delay_weight

        def weight(delay, bw, loss, _cap=cap):
            util = 1.0 - min(max(bw, 0.0) / max(float(_cap.max()), 1e-9), 1.0)
            return util + w * delay

        path, _, expanded = dijkstra(adj, request.src, request.dst, graph.n, weight,
                                     b_min=request.b_min)
        if path is None:
            return Decision(None, rejected=True, expanded=expanded)
        return _gate(graph, request, Decision(path=path, expanded=expanded), self.validate)


@register
class MIRA:


    name = "mira"

    def __init__(self, samples: int = 64, seed: int = 0, delay_weight: float = 1e-3,
                 validate: bool = True):
        import numpy as np
        self.validate = bool(validate)
        self.samples = int(samples)
        self.rng = np.random.default_rng(seed)
        self.delay_weight = float(delay_weight)
        self._critical: dict[int, float] = {}

    def reset(self, graph: SparseGraph) -> None:

        adj = graph.adjacency(residual=False)
        counts: dict[int, int] = {}
        from .classical import W_HOPS
        for _ in range(self.samples):
            s, t = self.rng.choice(graph.n, size=2, replace=False).tolist()
            path, _, _ = dijkstra(adj, int(s), int(t), graph.n, W_HOPS)
            if not path:
                continue
            for row in graph.rows_for_path(path):
                lid = int(graph.link_id[row])
                counts[lid] = counts.get(lid, 0) + 1
        peak = max(counts.values()) if counts else 1
        self._critical = {k: v / peak for k, v in counts.items()}

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        if not self._critical:
            self.reset(graph)
        crit, link_id = self._critical, graph.link_id
        w = self.delay_weight

        def weight(delay, bw, loss, _row=None):
            return w * delay + 1.0 / max(bw, 1e-6)


        wrapped = [[(v, d, b, l, r) for (v, d, b, l, r) in row] for row in adj]
        scaled = []
        for u_edges in wrapped:
            out = []
            for v, d, b, l, r in u_edges:
                penalty = 1.0 + crit.get(int(link_id[r]), 0.0)
                out.append((v, d * penalty, b, l, r))
            scaled.append(out)
        path, _, expanded = dijkstra(scaled, request.src, request.dst, graph.n,
                                     weight, b_min=request.b_min)
        if path is None:
            return Decision(None, rejected=True, expanded=expanded)
        return _gate(graph, request, Decision(path=path, expanded=expanded), self.validate)


@register
class TrunkReservation:


    name = "trunk_reservation"

    def __init__(self, reserve_fraction: float = 0.1, delay_weight: float = 1.0,
                 validate: bool = True):
        self.reserve = float(reserve_fraction)
        self.delay_weight = float(delay_weight)
        self.validate = bool(validate)

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        cap = graph.edge_attr[:, A_BW_CAP]
        need = request.b_min
        guarded = []
        for u_edges in adj:
            out = []
            for v, d, b, l, r in u_edges:
                floor = self.reserve * float(cap[r])
                if b - need >= floor - TOL:
                    out.append((v, d, b, l, r))
            guarded.append(out)
        path, _, expanded = dijkstra(guarded, request.src, request.dst, graph.n,
                                     lambda d, b, l: self.delay_weight * d,
                                     b_min=need)
        if path is None:
            return Decision(None, rejected=True, expanded=expanded,
                            note="blocked by trunk reservation")
        return _gate(graph, request, Decision(path=path, expanded=expanded), self.validate)


@register
class CongestionAwareCandidates:


    name = "min_sum_util"

    metric = "sum_util"

    def __init__(self, k: int | None = None, candidates: int = 8,
                 metric: str | None = None, validate: bool = True):
        from .classical import YenKShortestFiltered
        self.candidates = int(candidates)
        self.k = int(k) if k is not None else max(self.candidates * 4, 16)
        self.metric = str(metric or self.metric)
        if self.metric not in ("sum_util", "max_util", "bottleneck"):
            raise ValueError(f"unknown metric {self.metric!r}; expected "
                             f"sum_util, max_util or bottleneck")
        self.validate = bool(validate)
        self._yen = YenKShortestFiltered(k=self.k, validate=False)

    def candidate_paths(self, graph: SparseGraph, request: Request, adj=None):

        out, seen = [], set()
        for path in self._yen.enumerate(graph, request, adj):
            key = tuple(path)
            if key in seen:
                continue
            seen.add(key)
            out.append(path)
            if len(out) >= self.candidates:
                break
        return out

    def _score(self, graph: SparseGraph, request: Request, rows) -> float:
        free = graph.edge_attr[rows, A_BW_FREE]
        need = request.bandwidth
        if self.metric == "bottleneck":

            return -float(min(free) - need)
        pressure = [need / max(float(b), 1e-9) for b in free]
        return float(sum(pressure)) if self.metric == "sum_util" else float(max(pressure))

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        paths = self.candidate_paths(graph, request, adj)
        if not paths:
            return Decision(None, rejected=True, expanded=self._yen.last_expanded,
                            note=f"no feasible path in K={self.k}")
        best, best_score = paths[0], math.inf
        for path in paths:
            score = self._score(graph, request, graph.rows_for_path(path))
            if score < best_score:
                best, best_score = path, score
        return _gate(graph, request,
                     Decision(path=best, expanded=self._yen.last_expanded),
                     self.validate)


@register
class MinMaxUtilCandidates(CongestionAwareCandidates):


    name = "min_max_util"
    metric = "max_util"


@register
class MaxBottleneckCandidates(CongestionAwareCandidates):


    name = "max_bottleneck"
    metric = "bottleneck"
