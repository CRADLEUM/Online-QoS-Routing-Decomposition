from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .graph import SparseGraph

NS = "{http://graphml.graphdrawing.org/xmlns}"


ZOO_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "zoo")


KM_TO_MS = 0.005


MAX_BYTES = 4 << 20


@dataclass
class ZooGraph:


    name: str
    n: int
    pairs: list[tuple[int, int]]
    dist_km: list[float]
    labels: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)

    @property
    def degree_mean(self) -> float:
        return 2.0 * len(self.pairs) / self.n if self.n else 0.0


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:

    (lat1, lon1), (lat2, lon2) = a, b
    p = math.pi / 180.0
    h = (math.sin((lat2 - lat1) * p / 2.0) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p)
         * math.sin((lon2 - lon1) * p / 2.0) ** 2)
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


def _resolve_keys(root) -> dict:

    return {k.get("id"): k.get("attr.name") for k in root.findall(NS + "key")}


def parse_graphml(path: str) -> ZooGraph:

    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise ValueError(f"{path}: {size} bytes exceeds the {MAX_BYTES} cap")
    with open(path, "rb") as fh:
        head = fh.read(2048)
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise ValueError(f"{path}: carries a DOCTYPE or entity declaration")

    root = ET.parse(path).getroot()
    keys = _resolve_keys(root)
    graph = root.find(NS + "graph")
    if graph is None:
        raise ValueError(f"{path}: no <graph> element")

    ids: list[str] = []
    pos: dict[str, tuple[float, float]] = {}
    labels: dict[str, str] = {}
    for node in graph.findall(NS + "node"):
        nid = node.get("id")
        ids.append(nid)
        data = {keys.get(d.get("key")): d.text for d in node.findall(NS + "data")}
        labels[nid] = (data.get("label") or nid)
        try:
            pos[nid] = (float(data["Latitude"]), float(data["Longitude"]))
        except (KeyError, TypeError, ValueError):
            pass
    index = {nid: k for k, nid in enumerate(ids)}
    n_raw = len(ids)

    raw: list[tuple[int, int]] = []
    dangling = 0
    for edge in graph.findall(NS + "edge"):
        s, t = edge.get("source"), edge.get("target")
        if s not in index or t not in index:
            dangling += 1
            continue
        raw.append((index[s], index[t]))

    loops = sum(1 for u, v in raw if u == v)
    unique = sorted({(min(u, v), max(u, v)) for u, v in raw if u != v})
    parallel = len(raw) - loops - len(unique)


    parent = list(range(n_raw))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in unique:
        parent[find(u)] = find(v)
    sizes = Counter(find(i) for i in range(n_raw))
    root_id, cc_size = sizes.most_common(1)[0]
    keep = [i for i in range(n_raw) if find(i) == root_id]
    relabel = {old: new for new, old in enumerate(keep)}
    pairs = [(relabel[u], relabel[v]) for u, v in unique if u in relabel]

    if len(keep) < 2 or not pairs:
        raise ValueError(f"{path}: nothing usable after cleaning")


    known: list[float | None] = []
    for u, v in pairs:
        a, b = pos.get(ids[keep[u]]), pos.get(ids[keep[v]])
        known.append(haversine_km(a, b) if (a and b) else None)
    have = sorted(d for d in known if d is not None)
    if not have:
        raise ValueError(f"{path}: no link has coordinates at both ends")
    median = have[len(have) // 2]
    dist_km = [median if d is None else d for d in known]
    imputed = sum(1 for d in known if d is None)

    return ZooGraph(
        name=os.path.basename(path)[:-8],
        n=len(keep),
        pairs=pairs,
        dist_km=dist_km,
        labels=[labels[ids[i]] for i in keep],
        report=dict(nodes_raw=n_raw, nodes_kept=len(keep), components=len(sizes),
                    edges_raw=len(raw), links_kept=len(pairs), self_loops=loops,
                    parallel_collapsed=parallel, dangling=dangling,
                    nodes_without_geo=n_raw - len(pos), links_imputed=imputed,
                    links_zero_km=sum(1 for d in known if d == 0.0),
                    median_km=median, max_km=have[-1]),
    )


def available() -> list[str]:

    if not os.path.isdir(ZOO_DIR):
        return []
    return sorted(f[:-8] for f in os.listdir(ZOO_DIR) if f.endswith(".graphml"))


def zoo_topology(name: str, rng: np.random.Generator, cfg: dict,
                 km_to_ms: float = KM_TO_MS, min_delay_ms: float = 0.05,
                 path: str | None = None) -> SparseGraph:

    file = path or os.path.join(ZOO_DIR, f"{name}.graphml")
    if not os.path.exists(file):
        raise KeyError(f"unknown Zoo topology {name!r}; vendored: {available()}")
    zg = parse_graphml(file)

    caps = rng.choice(np.asarray(cfg["capacities"], dtype=float), len(zg.pairs))
    loss = rng.uniform(cfg["loss"][0], cfg["loss"][1], len(zg.pairs))
    links = []
    for k, (u, v) in enumerate(zg.pairs):
        delay = max(min_delay_ms, km_to_ms * zg.dist_km[k])
        links.append((u, v, delay, float(caps[k]), float(loss[k])))
    graph = SparseGraph.from_links(zg.n, links, name=name.lower())
    graph.zoo_report = zg.report
    return graph
