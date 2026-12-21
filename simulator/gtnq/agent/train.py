from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .. import oracle as oracle_mod
from ..datasets import Episode
from ..graph import A_BW_FREE
from ..qos import Request, evaluate_path
from .features import build_tensors, candidate_features
from .policy import GTNAgent, PolicyConfig, QNetwork, parameter_count
from .replay import ReplayBuffer, Transition


@dataclass
class TrainConfig:
    episodes: int = 2000
    batch_size: int = 32
    learning_rate: float = 3e-4
    gamma: float = 0.95
    target_period: int = 200
    replay_capacity: int = 50_000
    warmup: int = 256
    grad_clip: float = 1.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 5000
    eval_every: int = 100
    seed: int = 0

    class_weight: dict = field(default_factory=lambda: {})
    default_class_weight: float = 1.0
    delay_shaping: float = 0.05
    reject_penalty_feasible: float = 0.2
    device: str = "cpu"


    regime: str = "online"


    trace_length: int = 64


    updates_per_episode: int = 8


    val_trace_length: int = 400


    credit_blocked_arrivals: bool = False


    pressure_shaping: float = 0.0


    burn_in_seconds: float = 0.0


def reward_for(request: Request, path, graph, cfg: TrainConfig,
               oracle_feasible: bool) -> float:

    if path is None:
        return 0.0 if not oracle_feasible else -cfg.reject_penalty_feasible
    w = cfg.class_weight.get(request.qos.name, cfg.default_class_weight)
    ev = evaluate_path(graph, path, request)
    if not ev.satisfied:
        return -w
    r = w - cfg.delay_shaping * (ev.delay / max(request.d_max, 1e-9))
    if cfg.pressure_shaping and request.bandwidth > 0:
        free = graph.edge_attr[ev.rows, A_BW_FREE]
        r -= cfg.pressure_shaping * float(np.sum(request.bandwidth / np.maximum(free, 1e-9)))
    return r


class Trainer:


    def __init__(self, policy_cfg: PolicyConfig, train_cfg: TrainConfig,
                 train_episodes: list[Episode], val_episodes: list[Episode]):
        torch.manual_seed(train_cfg.seed)
        np.random.seed(train_cfg.seed)
        self.pcfg = policy_cfg
        self.tcfg = train_cfg
        self.device = torch.device(train_cfg.device)
        self.train_episodes = train_episodes
        self.val_episodes = val_episodes

        self.online = QNetwork(policy_cfg).to(self.device)
        self.target = QNetwork(policy_cfg).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.opt = torch.optim.Adam(self.online.parameters(), lr=train_cfg.learning_rate)
        self.buffer = ReplayBuffer(train_cfg.replay_capacity, seed=train_cfg.seed)
        self.rng = np.random.default_rng(train_cfg.seed)
        self.steps = 0
        self.updates = 0
        self.history: list[dict] = []


        self.agent = GTNAgent(config=policy_cfg, network=self.online,
                              device=train_cfg.device, seed=train_cfg.seed)
        self._episode_index = {ep.key: ep for ep in train_episodes + val_episodes}
        self._scratch: dict[str, object] = {}
        self._pristine: dict[str, tuple] = {}
        self._request_index = {
            ep.key: {r.idx: r for r in ep.requests}
            for ep in train_episodes + val_episodes}


    @property
    def epsilon(self) -> float:
        t = min(1.0, self.steps / max(self.tcfg.epsilon_decay_steps, 1))
        return self.tcfg.epsilon_start + t * (self.tcfg.epsilon_end - self.tcfg.epsilon_start)

    def _score_live(self, net: QNetwork, graph, request: Request, paths) -> torch.Tensor:

        adj = graph.adjacency()
        tensors = build_tensors(graph, request, self.pcfg.class_index, adj=adj,
                                device=self.device)
        rows, residuals = [], []
        for path in paths:
            r, res = candidate_features(graph, request, list(path), device=self.device)
            rows.append(r)
            residuals.append(res)
        return net.score_candidates(tensors, rows, residuals)

    def _graph_at(self, episode: Episode, residual) -> "object":

        graph = self._scratch.get(episode.key)
        if graph is None:
            graph = episode.graph.copy()
            self._scratch[episode.key] = graph
        if residual is None:
            graph.reset_reservations()
        else:
            graph.edge_attr[:, A_BW_FREE] = residual
        return graph

    def _score(self, net: QNetwork, episode: Episode, request: Request,
               paths, residual=None) -> torch.Tensor:
        graph = self._graph_at(episode, residual)
        adj = graph.adjacency()
        tensors = build_tensors(graph, request, self.pcfg.class_index, adj=adj,
                                device=self.device)
        rows, residuals = [], []
        for path in paths:
            r, res = candidate_features(graph, request, list(path), device=self.device)
            rows.append(r)
            residuals.append(res)
        return net.score_candidates(tensors, rows, residuals)

    def _statically_feasible(self, episode: Episode, request: Request) -> bool:

        cached = self._pristine.get(episode.key)
        if cached is None:
            g = episode.graph.copy()
            g.reset_reservations()
            cached = (g, g.adjacency())
            self._pristine[episode.key] = cached
        g, adj = cached
        return bool(oracle_mod.solve_request(g, request, adj=adj).feasible)


    def collect(self) -> dict:

        if self.tcfg.regime == "online":
            return self.collect_online()
        return self.collect_oneshot()

    def collect_online(self) -> dict:

        episode = self.train_episodes[int(self.rng.integers(len(self.train_episodes)))]
        graph = episode.graph.copy()
        graph.reset_reservations()
        trace = sorted(episode.requests, key=lambda r: r.arrival)
        burn: list[Request] = []
        burn_s = float(self.tcfg.burn_in_seconds)
        if burn_s > 0 and len(trace) > self.tcfg.trace_length:
            t0 = trace[0].arrival + burn_s
            lo = next((i for i, r in enumerate(trace) if r.arrival >= t0), 0)
            hi = max(lo + 1, len(trace) - self.tcfg.trace_length)
            start = int(self.rng.integers(lo, hi))
            first = next(i for i, r in enumerate(trace)
                         if r.arrival >= trace[start].arrival - burn_s)
            burn = trace[first:start]
            trace = trace[start:start + self.tcfg.trace_length]
        elif len(trace) > self.tcfg.trace_length:
            start = int(self.rng.integers(0, len(trace) - self.tcfg.trace_length))
            trace = trace[start:start + self.tcfg.trace_length]

        holding: list[tuple[float, list[int], float]] = []

        for request in burn:
            now = request.arrival
            keep = []
            for release_at, rows, amount in holding:
                if release_at <= now:
                    graph.release(rows, amount)
                else:
                    keep.append((release_at, rows, amount))
            holding = keep
            paths = self.agent.candidate_paths(graph, request, graph.adjacency())
            if paths:
                ev = evaluate_path(graph, paths[0], request)
                if ev.satisfied and request.bandwidth > 0:
                    graph.reserve(ev.rows, request.bandwidth)
                    holding.append((now + request.duration, ev.rows, request.bandwidth))
        pending: list[tuple[Transition, Request, tuple]] = []
        credit: list[list[float]] = []
        crediting = bool(self.tcfg.credit_blocked_arrivals)
        routed = rejected = 0

        for position, request in enumerate(trace):
            now = request.arrival
            keep = []
            for release_at, rows, amount in holding:
                if release_at <= now:
                    graph.release(rows, amount)
                else:
                    keep.append((release_at, rows, amount))
            holding = keep

            adj = graph.adjacency()
            paths = self.agent.candidate_paths(graph, request, adj)
            verdict = oracle_mod.solve_request(graph, request, adj=adj)

            if not paths:
                if crediting and credit:
                    blocked = (-self.tcfg.reject_penalty_feasible
                               if self._statically_feasible(episode, request) else 0.0)
                    credit[-1][0] += (self.tcfg.gamma ** credit[-1][1]) * blocked
                    credit[-1][1] += 1
                continue


            residual = graph.edge_attr[:, A_BW_FREE].astype("float32").copy()

            with torch.no_grad():
                scores = self._score_live(self.online, graph, request, paths)
            if self.rng.random() < self.epsilon:
                action = int(self.rng.integers(len(scores)))
            else:
                action = int(torch.argmax(scores).item())

            chosen = None if (self.pcfg.use_reject and action == len(paths)) else paths[action]
            reward = reward_for(request, chosen, graph, self.tcfg, bool(verdict.feasible))

            if chosen is not None:
                ev = evaluate_path(graph, chosen, request)
                if ev.satisfied:
                    routed += 1
                    if request.bandwidth > 0:
                        graph.reserve(ev.rows, request.bandwidth)
                        holding.append((now + request.duration, ev.rows, request.bandwidth))
            else:
                rejected += 1

            tr = Transition(episode.key, request.idx,
                            tuple(tuple(p) for p in paths), action, reward,
                            done=(position == len(trace) - 1), residual=residual)
            pending.append((tr, request, tuple(tuple(p) for p in paths)))
            credit.append([0.0, 1])
            self.steps += 1


        for i, (tr, _req, _paths) in enumerate(pending):
            extra, gap = credit[i]
            disc = (self.tcfg.gamma ** gap) if crediting else None
            if i + 1 < len(pending):
                nxt_tr, nxt_req, nxt_paths = pending[i + 1]
                tr = Transition(tr.episode_key, tr.request_idx, tr.candidate_paths,
                                tr.action, tr.reward + extra, done=False,
                                next_request_idx=nxt_req.idx,
                                next_candidate_paths=nxt_paths,
                                residual=tr.residual,
                                next_residual=nxt_tr.residual,
                                discount=disc)
            elif crediting:
                tr = Transition(tr.episode_key, tr.request_idx, tr.candidate_paths,
                                tr.action, tr.reward + extra, done=True,
                                residual=tr.residual)
            self.buffer.push(tr)

        return {"outcome": "trace", "routed": routed, "rejected": rejected,
                "length": len(pending)}

    def collect_oneshot(self) -> dict:

        episode = self.train_episodes[int(self.rng.integers(len(self.train_episodes)))]
        graph = episode.graph
        graph.reset_reservations()
        request = episode.requests[int(self.rng.integers(len(episode.requests)))]
        adj = graph.adjacency()

        paths = self.agent.candidate_paths(graph, request, adj)
        verdict = oracle_mod.solve_request(graph, request, adj=adj)

        if not paths:

            self.buffer.push(Transition(episode.key, request.idx, tuple(), 0,
                                        reward_for(request, None, graph, self.tcfg,
                                                   bool(verdict.feasible))))
            self.steps += 1
            return {"outcome": "no_candidate"}

        with torch.no_grad():
            scores = self._score(self.online, episode, request, paths)
        n_actions = len(scores)
        if self.rng.random() < self.epsilon:
            action = int(self.rng.integers(n_actions))
        else:
            action = int(torch.argmax(scores).item())

        chosen = None if (self.pcfg.use_reject and action == len(paths)) else paths[action]
        reward = reward_for(request, chosen, graph, self.tcfg, bool(verdict.feasible))
        self.buffer.push(Transition(
            episode.key, request.idx,
            tuple(tuple(p) for p in paths), action, reward))
        self.steps += 1
        return {"outcome": "rejected" if chosen is None else "routed", "reward": reward}


    def learn(self) -> float | None:
        if not self.buffer.ready(max(self.tcfg.warmup, self.tcfg.batch_size)):
            return None
        batch = self.buffer.sample(self.tcfg.batch_size)
        losses = []
        for tr in batch:
            episode = self._episode_index.get(tr.episode_key)
            if episode is None or not tr.candidate_paths:
                continue
            request = self._request_index[tr.episode_key].get(tr.request_idx)
            if request is None:
                continue
            q = self._score(self.online, episode, request, tr.candidate_paths,
                            residual=tr.residual)
            if tr.action >= len(q):
                continue
            predicted = q[tr.action]

            if tr.done or not tr.next_candidate_paths:
                target = torch.tensor(float(tr.reward), device=self.device)
            else:
                nxt = self._request_index[tr.episode_key].get(tr.next_request_idx)
                if nxt is None:
                    target = torch.tensor(float(tr.reward), device=self.device)
                else:
                    with torch.no_grad():


                        online_next = self._score(self.online, episode, nxt,
                                                  tr.next_candidate_paths,
                                                  residual=tr.next_residual)
                        target_next = self._score(self.target, episode, nxt,
                                                  tr.next_candidate_paths,
                                                  residual=tr.next_residual)
                        best = int(torch.argmax(online_next).item())
                        g = self.tcfg.gamma if tr.discount is None else tr.discount
                        target = tr.reward + g * target_next[best]
            losses.append(nn.functional.smooth_l1_loss(predicted, target.detach()))

        if not losses:
            return None
        loss = torch.stack(losses).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.tcfg.grad_clip)
        self.opt.step()


        self.updates += 1
        if self.updates % self.tcfg.target_period == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())


    @torch.no_grad()
    def validate(self) -> dict:

        self.online.eval()
        agent = GTNAgent(config=self.pcfg, network=self.online,
                         device=self.tcfg.device, epsilon=0.0)
        satisfied = feasible = total = 0

        for episode in self.val_episodes:
            graph = episode.graph.copy()
            graph.reset_reservations()
            if self.tcfg.regime == "online":
                trace = sorted(episode.requests, key=lambda r: r.arrival)
                trace = trace[:max(1, int(self.tcfg.val_trace_length))]
                holding: list[tuple[float, list[int], float]] = []
                for request in trace:
                    now = request.arrival
                    keep = []
                    for release_at, rows, amount in holding:
                        if release_at <= now:
                            graph.release(rows, amount)
                        else:
                            keep.append((release_at, rows, amount))
                    holding = keep
                    adj = graph.adjacency()
                    total += 1
                    feasible += bool(oracle_mod.solve_request(graph, request,
                                                              adj=adj).feasible)
                    decision = agent.route(graph, request, adj)
                    if decision.path is None:
                        continue
                    ev = evaluate_path(graph, decision.path, request)
                    if ev.satisfied:
                        satisfied += 1
                        if request.bandwidth > 0:
                            graph.reserve(ev.rows, request.bandwidth)
                            holding.append((now + request.duration, ev.rows,
                                            request.bandwidth))
            else:
                adj = graph.adjacency()
                requests = episode.requests[:max(1, int(self.tcfg.val_trace_length))]
                table = oracle_mod.feasibility_table(graph, requests)
                for request in requests:
                    total += 1
                    feasible += bool(table[request.idx].feasible)
                    decision = agent.route(graph, request, adj)
                    if decision.path is not None and \
                            evaluate_path(graph, decision.path, request).satisfied:
                        satisfied += 1

        self.online.train()
        return {
            "n": total,
            "F/N": feasible / total if total else 0.0,
            "S/F": satisfied / feasible if feasible else 0.0,
            "S/N": satisfied / total if total else 0.0,
            "blocking": 1.0 - (satisfied / total if total else 0.0),
        }


    def run(self, out_dir: str, progress=None) -> str:
        os.makedirs(out_dir, exist_ok=True)
        best = math.inf
        best_path = os.path.join(out_dir, "best.pt")
        started = time.time()

        for episode_i in range(1, self.tcfg.episodes + 1):
            self.collect()
            loss = None
            for _ in range(max(1, self.tcfg.updates_per_episode)):
                step_loss = self.learn()
                if step_loss is not None:
                    loss = step_loss
            if episode_i % self.tcfg.eval_every == 0 or episode_i == self.tcfg.episodes:
                metrics = self.validate()
                row = {"episode": episode_i, "steps": self.steps,
                       "updates": self.updates,
                       "epsilon": round(self.epsilon, 4),
                       "loss": (None if loss is None else round(loss, 6)),
                       "seconds": round(time.time() - started, 1), **metrics}
                self.history.append(row)
                if metrics["blocking"] < best:
                    best = metrics["blocking"]
                    GTNAgent(config=self.pcfg, network=self.online).save(best_path)
                if progress:
                    progress(f"ep {episode_i:>6}  eps={row['epsilon']:.3f}  "
                             f"S/F={metrics['S/F']:.3f}  blocking={metrics['blocking']:.4f}"
                             f"{'  <- best' if metrics['blocking'] == best else ''}")

        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as fh:
            json.dump({"config": {"policy": str(self.pcfg), "train": asdict(self.tcfg)},
                       "parameters": parameter_count(self.online),
                       "history": self.history}, fh, indent=2, default=str)
        GTNAgent(config=self.pcfg, network=self.online).save(
            os.path.join(out_dir, "last.pt"))
        return best_path
