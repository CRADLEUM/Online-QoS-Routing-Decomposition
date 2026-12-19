from __future__ import annotations

import heapq
from dataclasses import dataclass

from .graph import SparseGraph
from .qos import EPS, Request, cost_to_loss, loss_to_cost


@dataclass
class OracleResult:
    feasible: bool
    path: list[int] | None
    delay: float | None
    loss: float | None


def solve(adj, src: int, dst: int, d_max: float, b_min: float,
          l_max: float) -> OracleResult:

    c_max = loss_to_cost(l_max)
    labels: dict[int, list[tuple[float, float]]] = {}
    heap: list[tuple[float, float, int, tuple[int, ...]]] = [(0.0, 0.0, src, (src,))]
    while heap:
        delay, cost, node, path = heapq.heappop(heap)
        if node == dst:
            return OracleResult(True, list(path), delay, cost_to_loss(cost))
        settled = labels.setdefault(node, [])
        if any(d2 <= delay and c2 <= cost for d2, c2 in settled):
            continue
        settled.append((delay, cost))
        for entry in adj[node]:
            nxt, link_delay, bandwidth, link_loss = entry[0], entry[1], entry[2], entry[3]
            if bandwidth < b_min - 1e-9 or nxt in path:
                continue
            nd = delay + link_delay
            nc = cost + loss_to_cost(link_loss)
            if nd <= d_max + 1e-12 and nc <= c_max + 1e-12:
                heapq.heappush(heap, (nd, nc, nxt, path + (nxt,)))
    return OracleResult(False, None, None, None)


def solve_request(graph: SparseGraph, request: Request, adj=None,
                  residual: bool = True) -> OracleResult:
    adj = graph.adjacency(residual=residual) if adj is None else adj
    return solve(adj, request.src, request.dst, request.d_max, request.b_min,
                 request.l_max)


def feasibility_table(graph: SparseGraph, requests, residual: bool = True) -> dict:

    adj = graph.adjacency(residual=residual)
    return {r.idx: solve_request(graph, r, adj=adj) for r in requests}
