from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EncoderConfig:
    node_dim: int = 4
    edge_dim: int = 4
    width: int = 64
    layers: int = 3
    heads: int = 4
    ffn_mult: int = 2
    dropout: float = 0.0
    use_edge_bias: bool = True
    use_global_attention: bool = False
    attention_kind: str = "transformer"
    structural_dim: int = 8

    def head_dim(self) -> int:
        if self.width % self.heads:
            raise ValueError(f"width {self.width} not divisible by heads {self.heads}")
        return self.width // self.heads


def segment_softmax(logits: torch.Tensor, index: torch.Tensor,
                    num_segments: int) -> torch.Tensor:

    heads = logits.shape[1]
    peak = torch.full((num_segments, heads), float("-inf"), device=logits.device,
                      dtype=logits.dtype)
    peak = peak.scatter_reduce(0, index.unsqueeze(-1).expand(-1, heads), logits,
                               reduce="amax", include_self=True)
    peak = torch.nan_to_num(peak, neginf=0.0)
    shifted = torch.exp(logits - peak.index_select(0, index))
    denom = torch.zeros((num_segments, heads), device=logits.device,
                        dtype=logits.dtype)
    denom.index_add_(0, index, shifted)
    return shifted / (denom.index_select(0, index) + 1e-16)


class EdgeAwareAttentionLayer(nn.Module):


    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        d, h = cfg.width, cfg.heads
        self.dk = cfg.head_dim()

        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d)
        if cfg.use_edge_bias:

            self.edge_bias = nn.Linear(d, h, bias=False)
        if cfg.attention_kind == "gatv2":


            self.gatv2_lin = nn.Linear(3 * d, d, bias=True)
            self.gatv2_att = nn.Linear(self.dk, 1, bias=False)

        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.ffn_mult * d), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.ffn_mult * d, d),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor,
                edge_emb: torch.Tensor) -> torch.Tensor:
        n, d = h.shape
        heads, dk = self.cfg.heads, self.dk
        src, dst = edge_index[0], edge_index[1]

        value = self.v(h).view(n, heads, dk)

        if self.cfg.attention_kind == "gatv2":
            joint = torch.cat(
                [h.index_select(0, dst), h.index_select(0, src), edge_emb], dim=-1)
            logits = self.gatv2_att(
                F.leaky_relu(self.gatv2_lin(joint), 0.2).view(-1, heads, dk)
            ).squeeze(-1)
        else:
            query = self.q(h).view(n, heads, dk)
            key = self.k(h).view(n, heads, dk)
            logits = (query.index_select(0, dst) * key.index_select(0, src)).sum(-1) / math.sqrt(dk)

        if self.cfg.use_edge_bias:
            logits = logits + self.edge_bias(edge_emb)

        alpha = segment_softmax(logits, dst, n)
        messages = alpha.unsqueeze(-1) * value.index_select(0, src)

        gathered = torch.zeros(n, heads, dk, device=h.device, dtype=h.dtype)
        gathered.index_add_(0, dst, messages)
        m = self.o(gathered.reshape(n, d))

        h = self.norm1(h + self.drop(m))
        return self.norm2(h + self.drop(self.ffn(h)))


class GlobalAttentionBlock(nn.Module):


    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.attn = nn.MultiheadAttention(cfg.width, cfg.heads, dropout=cfg.dropout,
                                          batch_first=True)
        self.struct = nn.Linear(cfg.structural_dim, cfg.width, bias=False)
        self.norm = nn.LayerNorm(cfg.width)

    def degree_encoding(self, n: int, edge_index: torch.Tensor,
                        device, dtype) -> torch.Tensor:
        deg = torch.zeros(n, device=device, dtype=dtype)
        deg.index_add_(0, edge_index[1], torch.ones(edge_index.shape[1],
                                                    device=device, dtype=dtype))
        freqs = torch.arange(self.cfg.structural_dim // 2, device=device, dtype=dtype)
        scaled = torch.log1p(deg).unsqueeze(-1) / (10.0 ** (freqs / 4.0))
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = h.shape[0]
        pe = self.struct(self.degree_encoding(n, edge_index, h.device, h.dtype))
        x = (h + pe).unsqueeze(0)
        out, _ = self.attn(x, x, x, need_weights=False)
        return self.norm(h + out.squeeze(0))


class GraphEncoder(nn.Module):


    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.node_in = nn.Linear(cfg.node_dim, cfg.width)
        self.edge_in = nn.Linear(cfg.edge_dim, cfg.width)
        self.layers = nn.ModuleList(EdgeAwareAttentionLayer(cfg) for _ in range(cfg.layers))
        self.global_block = GlobalAttentionBlock(cfg) if cfg.use_global_attention else None

    def forward(self, node_feat: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor):
        h = self.node_in(node_feat)
        edge_emb = self.edge_in(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, edge_emb)
        if self.global_block is not None:
            h = self.global_block(h, edge_index)
        return h, edge_emb, h.mean(dim=0)
