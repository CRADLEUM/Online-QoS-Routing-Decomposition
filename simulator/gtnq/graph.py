from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


A_DELAY, A_BW_CAP, A_LOSS, A_BW_FREE = 0, 1, 2, 3
ATTR_NAMES = ("delay_ms", "bw_capacity", "loss", "bw_free")


@dataclass
class SparseGraph:


    n: int
    edge_index: np.ndarray
    edge_attr: np.ndarray
    link_id: np.ndarray
    name: str = "graph"


    @classmethod
    def from_links(cls, n: int, links, name: str = "graph") -> "SparseGraph":

        links = list(links)
        src, dst, attr, lid = [], [], [], []
        for k, (u, v, delay, cap, loss) in enumerate(links):
            for a, b in ((u, v), (v, u)):
                src.append(int(a)); dst.append(int(b))
                attr.append((float(delay), float(cap), float(loss), float(cap)))
                lid.append(k)
        return cls(
            n=int(n),
            edge_index=np.asarray([src, dst], dtype=np.int64),
            edge_attr=np.asarray(attr, dtype=np.float64),
            link_id=np.asarray(lid, dtype=np.int64),
            name=name,
        )


    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def num_links(self) -> int:
        return int(self.link_id.max()) + 1 if self.num_edges else 0

    def copy(self) -> "SparseGraph":
        return SparseGraph(self.n, self.edge_index.copy(), self.edge_attr.copy(),
                           self.link_id.copy(), self.name)

    def adjacency(self, residual: bool = True):

        col = A_BW_FREE if residual else A_BW_CAP
        adj: list[list[tuple]] = [[] for _ in range(self.n)]
        ei, ea = self.edge_index, self.edge_attr
        for j in range(self.num_edges):
            u, v = int(ei[0, j]), int(ei[1, j])
            adj[u].append((v, float(ea[j, A_DELAY]), float(ea[j, col]),
                           float(ea[j, A_LOSS]), j))
        return adj

    def rows_for_path(self, path) -> list[int]:

        index = {}
        ei = self.edge_index
        for j in range(self.num_edges):
            index.setdefault((int(ei[0, j]), int(ei[1, j])), j)
        rows = []
        for u, v in zip(path, path[1:]):
            j = index.get((int(u), int(v)))
            if j is None:
                raise ValueError(f"path uses absent edge {u}->{v}")
            rows.append(j)
        return rows


    def reserve(self, rows, amount: float) -> None:

        for lid in {int(self.link_id[j]) for j in rows}:
            mask = self.link_id == lid
            self.edge_attr[mask, A_BW_FREE] -= amount

    def release(self, rows, amount: float) -> None:
        self.reserve(rows, -amount)

    def reset_reservations(self) -> None:
        self.edge_attr[:, A_BW_FREE] = self.edge_attr[:, A_BW_CAP]

    def fail_links(self, link_ids) -> None:

        for lid in link_ids:
            self.edge_attr[self.link_id == int(lid), A_BW_FREE] = 0.0

    def degree_mean(self) -> float:
        return self.num_edges / self.n if self.n else 0.0


NSFNET_LINKS = [
    (0, 1), (0, 2), (0, 7), (1, 2), (1, 3), (2, 5), (3, 4), (3, 10), (4, 5), (4, 6),
    (5, 9), (6, 7), (7, 8), (8, 9), (8, 11), (8, 12), (9, 13), (10, 11), (10, 13),
    (11, 12), (12, 13),
]


USNET_LINKS = [
    (0, 1), (0, 5), (1, 2), (1, 5), (2, 3), (2, 6), (3, 4), (3, 6), (4, 11), (5, 6),
    (5, 7), (6, 8), (7, 8), (7, 9), (8, 10), (9, 10), (9, 12), (10, 11), (10, 13),
    (11, 14), (12, 13), (12, 15), (13, 14), (13, 16), (14, 17), (15, 16), (15, 18),
    (16, 17), (16, 19), (17, 20), (18, 19), (18, 21), (19, 20), (19, 22), (20, 23),
    (21, 22), (22, 23), (0, 7), (4, 17), (8, 12), (11, 20), (15, 21), (18, 22),
]


def _attributes(rng, link_count, cfg) -> list[tuple[float, float, float]]:
    delays = rng.uniform(cfg["delay_ms"][0], cfg["delay_ms"][1], link_count)
    caps = rng.choice(np.asarray(cfg["capacities"], dtype=float), link_count)
    loss = rng.uniform(cfg["loss"][0], cfg["loss"][1], link_count)
    return list(zip(delays.tolist(), caps.tolist(), loss.tolist()))


def named_topology(name: str, rng: np.random.Generator, cfg: dict) -> SparseGraph:

    table = {"nsfnet": (14, NSFNET_LINKS), "usnet": (24, USNET_LINKS)}
    key = name.lower()
    if key not in table:
        raise KeyError(f"unknown topology {name!r}; have {sorted(table)}")
    n, pairs = table[key]
    attrs = _attributes(rng, len(pairs), cfg)
    links = [(u, v, d, c, l) for (u, v), (d, c, l) in zip(pairs, attrs)]
    return SparseGraph.from_links(n, links, name=key)


def waxman(n: int, rng: np.random.Generator, cfg: dict,
           alpha: float = 0.4, beta: float = 0.15, name: str | None = None) -> SparseGraph:

    pos = rng.random((n, 2))
    scale = math.sqrt(2.0)
    pairs: list[tuple[int, int]] = []
    for u in range(n):
        for v in range(u + 1, n):
            dist = float(np.hypot(*(pos[u] - pos[v])))
            if rng.random() < beta * math.exp(-dist / (alpha * scale)):
                pairs.append((u, v))


    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in pairs:
        parent[find(u)] = find(v)
    roots: dict[int, int] = {}
    for u in range(n):
        roots.setdefault(find(u), u)
    reps = list(roots.values())
    for a, b in zip(reps, reps[1:]):
        pairs.append((a, b))
        parent[find(a)] = find(b)

    caps = rng.choice(np.asarray(cfg["capacities"], dtype=float), len(pairs))
    loss = rng.uniform(cfg["loss"][0], cfg["loss"][1], len(pairs))
    links = []
    for k, (u, v) in enumerate(pairs):
        dist = float(np.hypot(*(pos[u] - pos[v])))
        delay = cfg["delay_ms"][0] + (cfg["delay_ms"][1] - cfg["delay_ms"][0]) * dist / scale
        links.append((u, v, delay, float(caps[k]), float(loss[k])))
    return SparseGraph.from_links(n, links, name=name or f"waxman{n}")


def barabasi_albert(n: int, rng: np.random.Generator, cfg: dict, m: int = 2,
                    name: str | None = None) -> SparseGraph:

    if n <= m:
        raise ValueError("n must exceed m")
    targets = list(range(m))
    repeated: list[int] = list(range(m))
    pairs: list[tuple[int, int]] = []
    for new in range(m, n):
        for t in targets:
            pairs.append((t, new))
        repeated.extend(targets)
        repeated.extend([new] * m)
        chosen: set[int] = set()
        while len(chosen) < m:
            chosen.add(int(repeated[rng.integers(len(repeated))]))
        targets = list(chosen)
    attrs = _attributes(rng, len(pairs), cfg)
    links = [(u, v, d, c, l) for (u, v), (d, c, l) in zip(pairs, attrs)]
    return SparseGraph.from_links(n, links, name=name or f"ba{n}")


GENERATORS = {"waxman": waxman, "barabasi_albert": barabasi_albert}


def build(spec: dict, rng: np.random.Generator, link_cfg: dict) -> SparseGraph:

    kind = spec["kind"]
    if kind == "named":
        return named_topology(spec["name"], rng, link_cfg)
    if kind == "zoo":


        from .zoo import zoo_topology
        kwargs = {k: v for k, v in spec.items() if k not in ("kind", "name")}
        return zoo_topology(spec["name"], rng, link_cfg, **kwargs)
    if kind not in GENERATORS:
        raise KeyError(f"unknown graph kind {kind!r}")
    kwargs = {k: v for k, v in spec.items() if k not in ("kind", "n", "name")}
    return GENERATORS[kind](int(spec["n"]), rng, link_cfg, name=spec.get("name"), **kwargs)
