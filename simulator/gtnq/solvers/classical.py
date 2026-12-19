from __future__ import annotations

import heapq
import math

from ..graph import SparseGraph
from ..qos import TOL, Request, loss_to_cost
from .base import Decision, register


def dijkstra(adj, src: int, dst: int, n: int, weight, b_min: float = 0.0,
             banned_edges=frozenset(), banned_nodes=frozenset()):

    dist = [math.inf] * n
    prev: dict[int, int] = {}
    dist[src] = 0.0
    heap = [(0.0, src)]
    seen = set()
    expanded = 0
    while heap:
        d, u = heapq.heappop(heap)
        if u in seen:
            continue
        seen.add(u)
        expanded += 1
        if u == dst:
            path = [u]
            while path[-1] != src:
                path.append(prev[path[-1]])
            return path[::-1], d, expanded
        for entry in adj[u]:
            v, delay, bw, loss, row = entry
            if v in seen or v in banned_nodes or row in banned_edges:
                continue
            if bw < b_min - TOL:
                continue
            nd = d + weight(delay, bw, loss)
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return None, math.inf, expanded


W_DELAY = lambda delay, bw, loss: delay
W_HOPS = lambda delay, bw, loss: 1.0
W_LOSS = lambda delay, bw, loss: loss_to_cost(loss)


def _ok(graph, path, request):
    from ..qos import evaluate_path
    try:
        return evaluate_path(graph, path, request).satisfied
    except ValueError:
        return False


def _gate(graph, request, decision, validate: bool):

    if not validate or decision.path is None:
        return decision
    if _ok(graph, decision.path, request):
        return decision
    return Decision(None, rejected=True, encoder_calls=decision.encoder_calls,
                    expanded=decision.expanded, note="failed validation")


@register
class ShortestPathDelay:


    name = "shortest_path_delay"


    validates = False

    def __init__(self, validate: bool = False):
        self.validate = bool(validate)
        self.validates = bool(validate)

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        path, _, expanded = dijkstra(adj, request.src, request.dst, graph.n, W_DELAY)
        return _gate(graph, request, Decision(path=path, expanded=expanded),
                     self.validate)


@register
class BandwidthPrunedDijkstra:


    name = "bw_pruned_dijkstra"

    def __init__(self, validate: bool = True):
        self.validate = bool(validate)

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        path, _, expanded = dijkstra(adj, request.src, request.dst, graph.n, W_DELAY,
                                     b_min=request.b_min)
        if path is None:
            return Decision(None, rejected=True, expanded=expanded, note="no bw-feasible path")
        return _gate(graph, request, Decision(path=path, expanded=expanded), self.validate)


@register
class WidestShortest:


    name = "widest_shortest"

    def __init__(self, tie_scale: float = 1e-6, validate: bool = True):
        self.tie_scale = float(tie_scale)
        self.validate = bool(validate)

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        scale = self.tie_scale
        weight = lambda d, b, l: d - scale * min(b, 1e9)
        path, _, expanded = dijkstra(adj, request.src, request.dst, graph.n, weight,
                                     b_min=request.b_min)
        if path is None:
            return Decision(None, rejected=True, expanded=expanded)
        return _gate(graph, request, Decision(path=path, expanded=expanded), self.validate)


@register
class ShortestWidest:


    name = "shortest_widest"

    def __init__(self, validate: bool = True):
        self.validate = bool(validate)

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        n = graph.n
        best = [-math.inf] * n
        prev: dict[int, int] = {}
        best[request.src] = math.inf
        heap = [(-math.inf, 0.0, request.src)]
        seen: set[int] = set()
        expanded = 0
        while heap:
            neg_width, delay, u = heapq.heappop(heap)
            if u in seen:
                continue
            seen.add(u)
            expanded += 1
            if u == request.dst:
                path = [u]
                while path[-1] != request.src:
                    path.append(prev[path[-1]])
                return _gate(graph, request,
                             Decision(path=path[::-1], expanded=expanded), self.validate)
            for v, link_delay, bw, _loss, _row in adj[u]:
                if v in seen or bw < request.b_min - TOL:
                    continue
                width = min(-neg_width if neg_width != -math.inf else math.inf, bw)
                if width > best[v]:
                    best[v] = width
                    prev[v] = u
                    heapq.heappush(heap, (-width, delay + link_delay, v))
        return Decision(None, rejected=True, expanded=expanded)


@register
class YenKShortestFiltered:


    name = "yen_filter"

    def __init__(self, k: int = 20, validate: bool = True):
        self.k = int(k)
        self.validate = bool(validate)
        self.last_expanded = 0

    def enumerate(self, graph: SparseGraph, request: Request, adj=None):

        adj = graph.adjacency() if adj is None else adj
        src, dst, n = request.src, request.dst, graph.n
        self.last_expanded = 0

        first, _, exp = dijkstra(adj, src, dst, n, W_DELAY, b_min=request.b_min)
        self.last_expanded += exp
        if first is None:
            return
        if _ok(graph, first, request):
            yield first

        accepted = [first]
        pending: list[tuple[float, list[int]]] = []
        row_of = {}
        ei = graph.edge_index
        for j in range(graph.num_edges):
            row_of.setdefault((int(ei[0, j]), int(ei[1, j])), j)

        for _ in range(1, self.k):
            prev_path = accepted[-1]
            for i in range(len(prev_path) - 1):
                spur, root = prev_path[i], prev_path[:i + 1]
                banned_edges = set()
                for p in accepted:
                    if len(p) > i and p[:i + 1] == root:
                        row = row_of.get((int(p[i]), int(p[i + 1])))
                        if row is not None:
                            banned_edges.add(row)
                tail, _, exp = dijkstra(adj, spur, dst, n, W_DELAY,
                                        b_min=request.b_min,
                                        banned_edges=banned_edges,
                                        banned_nodes=set(root[:-1]))
                self.last_expanded += exp
                if tail is None:
                    continue
                cand = root[:-1] + tail
                if len(set(cand)) != len(cand) or any(cand == p for p in accepted):
                    continue
                if any(cand == c for _d, c in pending):
                    continue
                delay = float(graph.edge_attr[graph.rows_for_path(cand), 0].sum())
                pending.append((delay, cand))
            if not pending:
                return
            pending.sort(key=lambda x: x[0])
            _, best = pending.pop(0)
            accepted.append(best)
            if _ok(graph, best, request):
                yield best

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        for path in self.enumerate(graph, request, adj):
            return _gate(graph, request, Decision(path=path,
                                                  expanded=self.last_expanded),
                         self.validate)
        return Decision(None, rejected=True, expanded=self.last_expanded,
                        note=f"no feasible path in K={self.k}")


@register
class LARAC:


    name = "larac"

    def __init__(self, max_iter: int = 32):
        self.max_iter = int(max_iter)

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        n, b_min = graph.n, request.b_min
        c_max = request.qos.c_max
        expanded = 0

        def path_metrics(path):
            rows = graph.rows_for_path(path)
            delay = float(graph.edge_attr[rows, 0].sum())
            cost = float(sum(loss_to_cost(x) for x in graph.edge_attr[rows, 2]))
            return delay, cost

        pd, _, exp = dijkstra(adj, request.src, request.dst, n, W_DELAY, b_min=b_min)
        expanded += exp
        if pd is None:
            return Decision(None, rejected=True, expanded=expanded)
        d_delay, d_cost = path_metrics(pd)
        if d_delay <= request.d_max + TOL and d_cost <= c_max + TOL:
            return Decision(path=pd, expanded=expanded)

        pc, _, exp = dijkstra(adj, request.src, request.dst, n, W_LOSS, b_min=b_min)
        expanded += exp
        if pc is None:
            return Decision(None, rejected=True, expanded=expanded)
        c_delay, c_cost = path_metrics(pc)
        if c_cost > c_max + TOL:
            return Decision(None, rejected=True, expanded=expanded,
                            note="loss budget unreachable")
        if c_delay <= request.d_max + TOL:
            best = pc
            for _ in range(self.max_iter):
                if abs(d_cost - c_cost) < 1e-15:
                    break
                lam = (d_delay - c_delay) / (c_cost - d_cost)
                if not math.isfinite(lam) or lam <= 0:
                    break
                weight = lambda d, b, l: d + lam * loss_to_cost(l)
                pr, _, exp = dijkstra(adj, request.src, request.dst, n, weight, b_min=b_min)
                expanded += exp
                if pr is None:
                    break
                r_delay, r_cost = path_metrics(pr)
                if r_delay + lam * r_cost >= d_delay + lam * d_cost - 1e-12:
                    break
                if r_cost <= c_max + TOL:
                    best, c_delay, c_cost = pr, r_delay, r_cost
                    if r_delay <= request.d_max + TOL:
                        break
                else:
                    pd, d_delay, d_cost = pr, r_delay, r_cost
            if _ok(graph, best, request):
                return Decision(path=best, expanded=expanded)
        return Decision(None, rejected=True, expanded=expanded, note="larac found none")


@register
class RandomMaskedWalk:


    name = "random_masked_walk"

    def __init__(self, seed: int = 0, max_hops: int = 32, validate: bool = True):
        import numpy as np
        self.rng = np.random.default_rng(seed)
        self.max_hops = int(max_hops)
        self.validate = bool(validate)

    def reset(self, graph: SparseGraph) -> None:
        pass

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        path = [request.src]
        visited = {request.src}
        for _ in range(self.max_hops):
            options = [e for e in adj[path[-1]]
                       if e[0] not in visited and e[2] >= request.b_min - TOL]
            if not options:
                return Decision(None, rejected=True, note="walk stuck")
            nxt = options[int(self.rng.integers(len(options)))][0]
            path.append(nxt)
            visited.add(nxt)
            if nxt == request.dst:
                return _gate(graph, request, Decision(path=path), self.validate)
        return Decision(None, rejected=True, note="walk exceeded max_hops")
