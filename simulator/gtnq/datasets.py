from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

from . import graph as graph_mod
from .qos import QoSClass, Request, classes_from_config, sample_requests


def seed(base: int, *parts) -> int:

    key = json.dumps([base, *[str(p) for p in parts]], separators=(",", ":"))
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


@dataclass
class Episode:


    graph: graph_mod.SparseGraph
    requests: list[Request]
    split: str
    family: str

    @property
    def key(self) -> str:
        return f"{self.split}/{self.graph.name}"


class FrozenSets:


    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base_seed = int(cfg.get("seed", 0))
        self.link_cfg = dict(cfg["link"])
        self.classes: list[QoSClass] = classes_from_config(cfg["classes"])
        self.count = int(cfg.get("requests_per_topology", 240))
        lo, hi = cfg.get("bandwidth_range", [0.0, 0.0])
        self.bandwidth_range = (float(lo), float(hi))
        self.load = cfg.get("poisson_load")
        self.mean_duration = float(cfg.get("mean_duration", 60.0))
        self._cache: dict[str, list[Episode]] = {}
        self._replicas: dict[tuple[str, str, int], list[Request]] = {}


    def split(self, name: str) -> list[Episode]:
        if name in self._cache:
            return self._cache[name]
        specs = self.cfg["splits"].get(name)
        if specs is None:
            raise KeyError(f"no split {name!r}; have {sorted(self.cfg['splits'])}")
        episodes: list[Episode] = []
        for pos, spec in enumerate(specs):
            spec = dict(spec)
            label = spec.get("name") or f"{spec['kind']}{spec.get('n', '')}"
            g_rng = np.random.default_rng(seed(self.base_seed, name, label, "graph"))
            g = graph_mod.build(spec, g_rng, self.link_cfg)
            g.name = label
            r_rng = np.random.default_rng(seed(self.base_seed, name, label, "requests"))
            requests = sample_requests(
                g, self.classes, self.count, r_rng,
                bandwidth_range=self.bandwidth_range, start_idx=pos * self.count,
                poisson_load=self.load, mean_duration=self.mean_duration,
            )
            episodes.append(Episode(graph=g, requests=requests, split=name,
                                    family=spec["kind"]))
        self._cache[name] = episodes
        return episodes

    def requests_for(self, episode: Episode, replica: int = 0) -> list[Request]:

        key = (episode.split, episode.graph.name, int(replica))
        if key in self._replicas:
            return self._replicas[key]
        if replica == 0:
            self._replicas[key] = episode.requests
            return episode.requests
        pos = self._position(episode)
        parts = (self.base_seed, episode.split, episode.graph.name, "requests",
                 int(replica))
        rng = np.random.default_rng(seed(*parts))
        requests = sample_requests(
            episode.graph, self.classes, self.count, rng,
            bandwidth_range=self.bandwidth_range, start_idx=pos * self.count,
            poisson_load=self.load, mean_duration=self.mean_duration,
        )
        self._replicas[key] = requests
        return requests

    def _position(self, episode: Episode) -> int:

        for pos, ep in enumerate(self.split(episode.split)):
            if ep.graph.name == episode.graph.name:
                return pos
        return 0

    def replica_checksums(self, name: str, replicas: int) -> dict:

        return {
            ep.graph.name: [_checksum(self.requests_for(ep, r))
                            for r in range(int(replicas))]
            for ep in self.split(name)
        }

    def all_splits(self) -> dict[str, list[Episode]]:
        return {name: self.split(name) for name in self.cfg["splits"]}

    def leave_family_out(self, held_out: str) -> tuple[list[Episode], list[Episode]]:

        inside, outside = [], []
        for episodes in self.all_splits().values():
            for ep in episodes:
                (outside if ep.family == held_out else inside).append(ep)
        if not outside:
            raise KeyError(f"no episode from family {held_out!r}")
        return inside, outside


    def describe(self) -> dict:

        out: dict = {"seed": self.base_seed, "requests_per_topology": self.count,
                     "classes": [c.__dict__ for c in self.classes], "splits": {}}
        for name, episodes in self.all_splits().items():
            out["splits"][name] = [
                {"name": ep.graph.name, "family": ep.family, "nodes": ep.graph.n,
                 "links": ep.graph.num_links,
                 "mean_degree": round(2 * ep.graph.num_links / ep.graph.n, 3),
                 "requests": len(ep.requests),
                 "request_checksum": _checksum(ep.requests)}
                for ep in episodes
            ]
        return out

    def write(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "frozen_sets.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.describe(), fh, indent=2, sort_keys=True)
        return path


def _checksum(requests) -> str:

    blob = ";".join(
        f"{r.idx},{r.src},{r.dst},{r.qos.name},{r.bandwidth:.6f},{r.arrival:.6f}"
        for r in requests
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
