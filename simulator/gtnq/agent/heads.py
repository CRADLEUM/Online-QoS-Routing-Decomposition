from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import EncoderConfig
from .features import RESIDUAL_DIM


def _mlp(sizes, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class CandidateHead(nn.Module):


    def __init__(self, cfg: EncoderConfig, demand_dim: int,
                 use_residual: bool = True, use_graph_encoder: bool = True):
        super().__init__()
        d = cfg.width
        self.use_residual = use_residual
        self.use_graph_encoder = use_graph_encoder
        self.edge_score = nn.Linear(d, 1)
        extra = (RESIDUAL_DIM if use_residual else 0)
        in_dim = (d + d + demand_dim + extra) if use_graph_encoder else (RESIDUAL_DIM + demand_dim)
        self.mlp = _mlp([in_dim, d, d // 2, 1], cfg.dropout)

    def forward(self, edge_emb: torch.Tensor, graph_vec: torch.Tensor,
                demand: torch.Tensor, rows: torch.Tensor,
                residual: torch.Tensor) -> torch.Tensor:
        if not self.use_graph_encoder:

            parts = [residual, demand]
            return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)

        path_edges = edge_emb.index_select(0, rows)
        weights = torch.softmax(self.edge_score(path_edges), dim=0)
        pooled = (weights * path_edges).sum(dim=0)
        parts = [pooled, graph_vec, demand]
        if self.use_residual:
            parts.append(residual)
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


class RejectHead(nn.Module):


    def __init__(self, cfg: EncoderConfig, demand_dim: int, init_bias: float = -0.5):
        super().__init__()
        d = cfg.width
        self.mlp = _mlp([d + demand_dim, d, d // 2, 1], cfg.dropout)
        with torch.no_grad():
            self.mlp[-1].bias.fill_(float(init_bias))

    def forward(self, graph_vec: torch.Tensor, demand: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([graph_vec, demand], dim=-1)).squeeze(-1)


class HopHead(nn.Module):


    def __init__(self, cfg: EncoderConfig, demand_dim: int):
        super().__init__()
        d = cfg.width
        self.mlp = _mlp([4 * d + demand_dim + RESIDUAL_DIM, d, d // 2, 1], cfg.dropout)

    def forward(self, h: torch.Tensor, edge_emb: torch.Tensor, graph_vec: torch.Tensor,
                demand: torch.Tensor, current: int, neighbours: torch.Tensor,
                rows: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        k = neighbours.shape[0]
        feats = torch.cat([
            h[current].expand(k, -1),
            h.index_select(0, neighbours),
            edge_emb.index_select(0, rows),
            graph_vec.expand(k, -1),
            demand.expand(k, -1),
            residual.expand(k, -1),
        ], dim=-1)
        return self.mlp(feats).squeeze(-1)
