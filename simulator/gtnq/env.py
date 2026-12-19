from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .graph import A_BW_FREE, A_DELAY, A_LOSS, SparseGraph
from .qos import TOL, PathEval, Request, evaluate_path, loss_to_cost

REJECT = -1


@dataclass
class StepResult:
    observation: dict
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


class RoutingEnv:


    def __init__(self, success_reward: float = 1.0, violation_penalty: float = -1.0,
                 reject_reward: float = -0.05, delay_shaping: float = 0.05,
                 max_hops: int = 32):
        self.success_reward = float(success_reward)
        self.violation_penalty = float(violation_penalty)
        self.reject_reward = float(reject_reward)
        self.delay_shaping = float(delay_shaping)
        self.max_hops = int(max_hops)
        self.graph: SparseGraph | None = None
        self.request: Request | None = None


    def _delay_to_dst(self, graph: SparseGraph, request: Request, adj) -> np.ndarray:

        import heapq
        dist = np.full(graph.n, math.inf)
        dist[request.dst] = 0.0
        heap = [(0.0, request.dst)]
        seen: set[int] = set()
        while heap:
            d, u = heapq.heappop(heap)
            if u in seen:
                continue
            seen.add(u)
            for v, delay, bw, _loss, _row in adj[u]:
                if bw < request.b_min - TOL or v in seen:
                    continue
                nd = d + delay
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
        return dist


    def reset(self, graph: SparseGraph, request: Request, adj=None) -> dict:
        self.graph = graph
        self.request = request
        self._adj = graph.adjacency() if adj is None else adj
        self._lb = self._delay_to_dst(graph, request, self._adj)
        self.path = [request.src]
        self.rows: list[int] = []
        self.spent_delay = 0.0
        self.spent_cost = 0.0
        self.done = False
        return self.observation()

    def action_mask(self) -> np.ndarray:

        g, r = self.graph, self.request
        mask = np.zeros(g.n + 1, dtype=bool)
        mask[g.n] = True
        if self.done:
            return mask
        budget = r.d_max - self.spent_delay
        cost_budget = r.qos.c_max - self.spent_cost
        for v, delay, bw, loss, _row in self._adj[self.path[-1]]:
            if v in self.path or bw < r.b_min - TOL:
                continue
            if delay + self._lb[v] > budget + TOL:
                continue
            if loss_to_cost(loss) > cost_budget + TOL:
                continue
            mask[v] = True
        return mask

    def observation(self) -> dict:

        g, r = self.graph, self.request
        node_feat = np.zeros((g.n, 4), dtype=np.float32)
        node_feat[self.path[-1], 0] = 1.0
        node_feat[r.dst, 1] = 1.0
        node_feat[list(self.path), 2] = 1.0
        finite = np.isfinite(self._lb)
        if finite.any() and r.d_max > 0:
            node_feat[finite, 3] = np.clip(self._lb[finite] / r.d_max, 0.0, 4.0)
        return {
            "edge_index": g.edge_index,
            "edge_attr": g.edge_attr.astype(np.float32),
            "node_feat": node_feat,
            "current": self.path[-1],
            "destination": r.dst,
            "remaining_delay": max(0.0, 1.0 - self.spent_delay / r.d_max) if r.d_max else 0.0,
            "remaining_loss": (max(0.0, 1.0 - self.spent_cost / r.qos.c_max)
                               if r.qos.c_max else 0.0),
            "b_min_norm": r.b_min / max(float(g.edge_attr[:, 1].max()), 1e-9),
            "action_mask": self.action_mask(),
            "hops": len(self.rows),
        }

    def step(self, action: int) -> StepResult:
        g, r = self.graph, self.request
        if self.done:
            raise RuntimeError("step called on a finished episode")

        if action == g.n or action == REJECT:
            self.done = True
            return StepResult(self.observation(), self.reject_reward, True,
                              {"outcome": "rejected"})

        edge = next((e for e in self._adj[self.path[-1]] if e[0] == action), None)
        if edge is None or not self.action_mask()[action]:
            self.done = True
            return StepResult(self.observation(), self.violation_penalty, True,
                              {"outcome": "illegal"})

        v, delay, _bw, loss, row = edge
        self.path.append(v)
        self.rows.append(row)
        self.spent_delay += delay
        self.spent_cost += loss_to_cost(loss)
        reward = -self.delay_shaping * (delay / r.d_max if r.d_max else 0.0)

        if v == r.dst:
            self.done = True
            ev = evaluate_path(g, self.path, r)
            if ev.satisfied:
                return StepResult(self.observation(), reward + self.success_reward, True,
                                  {"outcome": "satisfied", "eval": ev})
            return StepResult(self.observation(), reward + self.violation_penalty, True,
                              {"outcome": "violated", "eval": ev,
                               "violations": ev.violations})

        if len(self.rows) >= self.max_hops or not self.action_mask()[: g.n].any():
            self.done = True
            return StepResult(self.observation(), reward + self.violation_penalty, True,
                              {"outcome": "stuck"})
        return StepResult(self.observation(), reward, False, {"outcome": "continue"})


    def rollout(self, policy) -> tuple[list[int] | None, float, dict]:

        obs = self.observation()
        total, info = 0.0, {}
        while not self.done:
            res = self.step(int(policy(obs)))
            obs, info = res.observation, res.info
            total += res.reward
        outcome = info.get("outcome")
        return (self.path if outcome == "satisfied" else None), total, info
