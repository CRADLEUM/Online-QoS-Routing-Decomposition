from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..graph import A_BW_CAP, A_BW_FREE, A_DELAY, A_LOSS, SparseGraph
from ..qos import Request, evaluate_path, loss_to_cost


NODE_FEATURES = ("is_source", "is_destination", "norm_degree", "norm_lb_delay")

EDGE_FEATURES = ("norm_delay", "norm_free_bw", "norm_loss_cost", "utilisation")

DEMAND_FEATURES = ("norm_d_max", "norm_b_min", "norm_l_max", "class_onehot...")


@dataclass
class GraphTensors:
    node_feat: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    demand: torch.Tensor


def demand_dim(num_classes: int) -> int:
    return 3 + num_classes


def lower_bound_delay(graph: SparseGraph, request: Request, adj=None) -> np.ndarray:

    import heapq

    adj = graph.adjacency() if adj is None else adj
    dist = np.full(graph.n, np.inf)
    dist[request.dst] = 0.0
    heap = [(0.0, request.dst)]
    seen: set[int] = set()
    while heap:
        d, u = heapq.heappop(heap)
        if u in seen:
            continue
        seen.add(u)
        for v, delay, bw, _loss, _row in adj[u]:
            if bw < request.b_min - 1e-9 or v in seen:
                continue
            if d + delay < dist[v]:
                dist[v] = d + delay
                heapq.heappush(heap, (dist[v], v))
    return dist


def build_tensors(graph: SparseGraph, request: Request, class_index: dict[str, int],
                  adj=None, device="cpu", lb: np.ndarray | None = None) -> GraphTensors:
    attr = graph.edge_attr
    cap_scale = max(float(attr[:, A_BW_CAP].max()), 1e-9)
    d_scale = max(request.d_max, 1e-9)
    c_scale = max(request.qos.c_max, 1e-9)


    norm_delay = attr[:, A_DELAY] / d_scale
    norm_free = attr[:, A_BW_FREE] / cap_scale
    norm_loss = np.array([loss_to_cost(x) for x in attr[:, A_LOSS]]) / c_scale
    util = 1.0 - np.clip(attr[:, A_BW_FREE] / np.maximum(attr[:, A_BW_CAP], 1e-9), 0.0, 1.0)
    edge_attr = np.stack([norm_delay, norm_free, norm_loss, util], axis=1)


    if lb is None:
        lb = lower_bound_delay(graph, request, adj)
    degree = np.zeros(graph.n)
    np.add.at(degree, graph.edge_index[1], 1.0)
    node_feat = np.zeros((graph.n, len(NODE_FEATURES)))
    node_feat[request.src, 0] = 1.0
    node_feat[request.dst, 1] = 1.0
    node_feat[:, 2] = degree / max(degree.max(), 1.0)
    finite = np.isfinite(lb)
    node_feat[finite, 3] = np.clip(lb[finite] / d_scale, 0.0, 4.0)
    node_feat[~finite, 3] = 4.0


    demand = np.zeros(demand_dim(len(class_index)))
    demand[0] = min(request.d_max / d_scale, 1.0)
    demand[1] = request.b_min / cap_scale
    demand[2] = min(request.l_max / max(request.l_max, 1e-9), 1.0)
    slot = class_index.get(request.qos.name)
    if slot is not None:
        demand[3 + slot] = 1.0

    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    return GraphTensors(
        node_feat=t(node_feat),
        edge_index=torch.as_tensor(graph.edge_index, dtype=torch.int64, device=device),
        edge_attr=t(edge_attr),
        demand=t(demand),
    )


def candidate_features(graph: SparseGraph, request: Request, path,
                       device="cpu") -> tuple[torch.Tensor, torch.Tensor]:

    ev = evaluate_path(graph, path, request)
    rows = torch.as_tensor(ev.rows, dtype=torch.int64, device=device)
    cap_scale = max(float(graph.edge_attr[:, A_BW_CAP].max()), 1e-9)
    residual = torch.as_tensor([
        1.0 - ev.delay / max(request.d_max, 1e-9),
        1.0 - loss_to_cost(ev.loss) / max(request.qos.c_max, 1e-9),
        min(ev.bottleneck_bw / cap_scale, 1.0),
        ev.hops / 16.0,
    ], dtype=torch.float32, device=device)
    return rows, residual


RESIDUAL_DIM = 4
