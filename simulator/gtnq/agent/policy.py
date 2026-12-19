from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from ..graph import SparseGraph
from ..qos import QoSClass, Request, evaluate_path
from ..solvers.base import Decision, register
from ..solvers.classical import YenKShortestFiltered, dijkstra, W_DELAY
from .encoder import EncoderConfig, GraphEncoder
from .features import build_tensors, candidate_features, demand_dim, lower_bound_delay
from .heads import CandidateHead, HopHead, RejectHead


@dataclass
class PolicyConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    classes: tuple[str, ...] = ("control", "voice", "video", "besteffort")
    candidates: int = 8
    use_residual: bool = True
    use_reject: bool = True
    use_graph_encoder: bool = True
    device: str = "cpu"

    @property
    def class_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.classes)}


class QNetwork(nn.Module):


    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        dd = demand_dim(len(cfg.classes))
        self.encoder = GraphEncoder(cfg.encoder)
        self.candidate_head = CandidateHead(cfg.encoder, dd,
                                           use_residual=cfg.use_residual,
                                           use_graph_encoder=cfg.use_graph_encoder)
        self.reject_head = RejectHead(cfg.encoder, dd)
        self.hop_head = HopHead(cfg.encoder, dd)

    def encode(self, tensors):
        return self.encoder(tensors.node_feat, tensors.edge_index, tensors.edge_attr)

    def score_candidates(self, tensors, candidate_rows, candidate_residuals):

        _h, edge_emb, graph_vec = self.encode(tensors)
        scores = [
            self.candidate_head(edge_emb, graph_vec, tensors.demand, rows, residual)
            for rows, residual in zip(candidate_rows, candidate_residuals)
        ]
        if self.cfg.use_reject:
            scores.append(self.reject_head(graph_vec, tensors.demand))
        if not scores:
            return torch.zeros(0, device=tensors.demand.device)
        return torch.stack(scores)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@register
class GTNAgent:


    name = "gtn"

    def __init__(self, checkpoint: str | None = None, candidates: int = 8,
                 device: str = "cpu", epsilon: float = 0.0, seed: int = 0,
                 config: PolicyConfig | None = None, network: QNetwork | None = None,
                 checkpoints: list | None = None, **encoder_overrides):
        if config is None:
            enc = EncoderConfig(**{k: v for k, v in encoder_overrides.items()
                                   if k in EncoderConfig.__dataclass_fields__})
            policy_kwargs = {k: v for k, v in encoder_overrides.items()
                             if k in PolicyConfig.__dataclass_fields__}
            config = PolicyConfig(encoder=enc, candidates=candidates, device=device,
                                  **policy_kwargs)
        self.cfg = config
        self.device = torch.device(device)
        self.epsilon = float(epsilon)
        self.generator = torch.Generator().manual_seed(int(seed))


        self.checkpoints = [str(c) for c in (checkpoints or [])]
        self._replica = -1

        if network is not None:
            self.net = network
        else:
            self.net = QNetwork(config)
        if checkpoint:
            self.load(checkpoint)
        elif self.checkpoints:
            self.set_replica(0)
        self.net.to(self.device).eval()
        self._yen = YenKShortestFiltered(k=max(config.candidates * 4, 16))
        self.encoder_calls = 0

    def set_replica(self, index: int) -> None:

        if not self.checkpoints:
            return
        index = int(index) % len(self.checkpoints)
        if index == self._replica:
            return
        self.load(self.checkpoints[index])
        self.net.to(self.device).eval()
        self._replica = index


    def save(self, path: str) -> None:
        torch.save({"state_dict": self.net.state_dict(),
                    "policy_config": self.cfg,
                    "format": 1}, path)

    def load(self, path: str) -> None:
        blob = torch.load(path, map_location=self.device, weights_only=False)
        stored = blob.get("policy_config")
        if stored is not None:
            self.cfg = stored
            self.net = QNetwork(stored)
        self.net.load_state_dict(blob["state_dict"])


    def candidate_paths(self, graph: SparseGraph, request: Request, adj=None) -> list[list[int]]:

        adj = graph.adjacency() if adj is None else adj
        out: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        for path in self._yen.enumerate(graph, request, adj):
            key = tuple(path)
            if key in seen:
                continue
            seen.add(key)
            out.append(path)
            if len(out) >= self.cfg.candidates:
                break
        return out


    def reset(self, graph: SparseGraph) -> None:
        self.encoder_calls = 0

    @torch.no_grad()
    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:
        adj = graph.adjacency() if adj is None else adj
        paths = self.candidate_paths(graph, request, adj)
        if not paths:
            return Decision(None, rejected=True, note="no feasible candidate")

        tensors = build_tensors(graph, request, self.cfg.class_index, adj=adj,
                                device=self.device)
        rows, residuals = [], []
        for path in paths:
            r, res = candidate_features(graph, request, path, device=self.device)
            rows.append(r)
            residuals.append(res)

        scores = self.net.score_candidates(tensors, rows, residuals)
        self.encoder_calls += 1

        if self.epsilon > 0 and torch.rand(1, generator=self.generator).item() < self.epsilon:
            choice = int(torch.randint(len(scores), (1,), generator=self.generator).item())
        else:
            choice = int(torch.argmax(scores).item())

        if self.cfg.use_reject and choice == len(paths):
            return Decision(None, rejected=True, encoder_calls=1, note="policy rejected")

        chosen = paths[choice]

        if not evaluate_path(graph, chosen, request).satisfied:
            return Decision(None, rejected=True, encoder_calls=1,
                            note="VALIDATION FAILURE: candidate generator returned "
                                 "an infeasible path")
        return Decision(path=chosen, encoder_calls=1)
