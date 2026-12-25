from __future__ import annotations

import heapq
import math

from .. import oracle
from ..qos import TOL
from .base import Decision
from .classical import _gate, dijkstra
from .exact_online import ExactMinDelay

DELAY_SLACK = 1e-6


class CandidateGenerator:
    name = "candidate_generator"

    def __init__(self, k: int = 32):
        self.k = int(k)
        self.last_expanded = 0

    def enumerate(self, graph, request, adj=None):
        for path, _pressure in self.scored(graph, request, adj):
            yield path

    def scored(self, graph, request, adj=None):
        adj = graph.adjacency() if adj is None else adj
        src, dst, n = int(request.src), int(request.dst), graph.n
        limit = request.d_max + DELAY_SLACK
        need = request.b_min - TOL
        out = [[] for _ in range(n)]
        back = [[] for _ in range(n)]
        link = {}
        for u in range(n):
            for v, delay, bw, loss, _row in adj[u]:
                if bw >= need:
                    out[u].append((v, delay))
                    back[v].append((u, delay))
                    link.setdefault((u, v), (delay, loss, bw))
        h = [math.inf] * n
        nxt = [-1] * n
        h[dst] = 0.0
        heap = [(0.0, dst)]
        done = [False] * n
        self.last_expanded = 0
        while heap:
            d, v = heapq.heappop(heap)
            if done[v]:
                continue
            if d > limit:
                break
            done[v] = True
            self.last_expanded += 1
            for u, delay in back[v]:
                nd = d + delay
                if nd < h[u]:
                    h[u] = nd
                    nxt[u] = v
                    heapq.heappush(heap, (nd, u))
        if not done[src]:
            return
        path = [src]
        while path[-1] != dst:
            path.append(nxt[path[-1]])

        def check(p):
            delay, keep, pressure = 0.0, 1.0, 0.0
            for hop in zip(p, p[1:]):
                d, loss, bw = link[hop]
                delay += d
                keep *= 1.0 - loss
                pressure += 1.0 / max(bw, 1e-9)
            ok = delay <= request.d_max + TOL and 1.0 - keep <= request.l_max + TOL
            return ok, pressure

        ok, pressure = check(path)
        if ok:
            yield path, pressure

        accepted = [path]
        pending = []
        serial = 0
        current, start = path, 0
        for _ in range(1, self.k):
            root_delay = 0.0
            for i in range(len(current) - 1):
                u, v = current[i], current[i + 1]
                if i >= start:
                    root = current[:i + 1]
                    banned = {p[i + 1] for p in accepted if len(p) > i + 1 and p[:i + 1] == root}
                    tail = self._spur(out, h, u, dst, set(root[:-1]), banned, limit - root_delay)
                    if tail is not None:
                        cand = root[:-1] + tail
                        delay = sum(link[hop][0] for hop in zip(cand, cand[1:]))
                        heapq.heappush(pending, (delay, serial, i, cand))
                        serial += 1
                root_delay += link[u, v][0]
            if not pending:
                return
            delay, _, start, current = heapq.heappop(pending)
            if delay > limit:
                return
            accepted.append(current)
            ok, pressure = check(current)
            if ok:
                yield current, pressure

    def _spur(self, out, h, spur, dst, blocked, banned, budget):
        g = {spur: 0.0}
        prev = {}
        closed = set()
        heap = [(h[spur], spur)]
        while heap:
            f, u = heapq.heappop(heap)
            if u in closed:
                continue
            if f > budget:
                return None
            closed.add(u)
            self.last_expanded += 1
            if u == dst:
                path = [u]
                while path[-1] != spur:
                    path.append(prev[path[-1]])
                return path[::-1]
            base = g[u]
            for v, delay in out[u]:
                if v in blocked or v in closed or (u == spur and v in banned):
                    continue
                nd = base + delay
                if nd + h[v] > budget:
                    continue
                if nd < g.get(v, math.inf):
                    g[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd + h[v], v))
        return None


class CandidateRule:

    def __init__(self, k: int = 32, keep: int = 8, precheck: bool = False):
        self.generator = CandidateGenerator(k)
        self.keep = int(keep)
        self.precheck = bool(precheck)
        self.name = f"rule_{k}_{keep}"

    def route(self, graph, request, adj=None):
        adj = graph.adjacency() if adj is None else adj
        if self.precheck and not oracle.solve_request(graph, request, adj=adj).feasible:
            return Decision(None, rejected=True, note="no feasible path")
        best, best_score, seen = None, math.inf, 0
        for path, score in self.generator.scored(graph, request, adj):
            if score < best_score:
                best, best_score = path, score
            seen += 1
            if seen >= self.keep:
                break
        if best is None:
            return Decision(None, rejected=True, expanded=self.generator.last_expanded)
        return _gate(graph, request, Decision(path=best, expanded=self.generator.last_expanded), True)


class FirstFeasible(CandidateRule):
    def __init__(self, k: int = 32, precheck: bool = False):
        super().__init__(k=k, keep=1, precheck=precheck)
        self.name = f"first_feasible_{k}"


class InverseBandwidthDijkstra:

    name = "inverse_bandwidth_dijkstra"

    def route(self, graph, request, adj=None):
        adj = graph.adjacency() if adj is None else adj
        path, _, expanded = dijkstra(adj, request.src, request.dst, graph.n,
                                     lambda d, b, l: 1.0 / max(b, 1e-9), b_min=request.b_min)
        if path is None:
            return Decision(None, rejected=True, expanded=expanded)
        return _gate(graph, request, Decision(path=path, expanded=expanded), True)


class TwoStepSearch:

    name = "two_step"

    def __init__(self):
        self.first = InverseBandwidthDijkstra()
        self.fallback = ExactMinDelay()

    def route(self, graph, request, adj=None):
        adj = graph.adjacency() if adj is None else adj
        decision = self.first.route(graph, request, adj)
        return decision if decision.path is not None else self.fallback.route(graph, request, adj)
