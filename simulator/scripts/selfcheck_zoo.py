from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gtnq import zoo
from gtnq.graph import A_BW_CAP, A_BW_FREE, A_DELAY, A_LOSS, barabasi_albert, waxman

FAILED = 0


DIGESTS = {
    "Cogentco": "fca525c7484c1044feb09add79fec0861d4b234622e5d07b7d202470ad0a09ca",
    "Colt":     "e20cd0f5ecf0279d3308b90fa6749c41563d8463e45ba13f19460289f94946c5",
    "GtsCe":    "f04e777acee85df006eb2118647638350337a31a0ed668a9aab381e94797df76",
    "Kdl":      "f0ef1032bb89695c53dc7ff95cbbdb773eb1ca0a9f3b4396cd293bac1db961cf",
    "TataNld":  "aaa0f6c283ece2d2365afbcecd90fbd112d3e064b9fb420e94c07a0f80253ae2",
    "UsCarrier": "8fbb72f0ee93a08f062a8be1844c393e232ca4e59185254694651a026b2254ee",
}

LINK_CFG = {"delay_ms": [1.0, 20.0], "capacities": [100.0, 400.0, 1000.0],
            "loss": [0.0, 0.003]}


def check(label: str, ok: bool, detail: str = "") -> None:
    global FAILED
    if not ok:
        FAILED += 1
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {label}" + (f" -- {detail}" if detail else ""))


def connected(n, pairs) -> bool:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in pairs:
        parent[find(u)] = find(v)
    return len({find(i) for i in range(n)}) == 1


def check_digests() -> None:
    names = zoo.available()
    check("all six topologies are vendored",
          sorted(names) == sorted(DIGESTS), f"{names}")
    for name in sorted(DIGESTS):
        path = os.path.join(zoo.ZOO_DIR, f"{name}.graphml")
        if not os.path.exists(path):
            check(f"{name} present", False, "missing")
            continue
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        check(f"{name} matches its recorded SHA-256",
              got == DIGESTS[name], got[:16] + "...")


def check_parse() -> None:
    print(f"  {'network':<12}{'V':>5}{'L':>5}{'deg':>6}{'loop':>5}{'par':>4}"
          f"{'drop':>6}{'imp':>5}{'medkm':>7}")
    for name in sorted(DIGESTS):
        zg = zoo.parse_graphml(os.path.join(zoo.ZOO_DIR, f"{name}.graphml"))
        r = zg.report
        print(f"  {name:<12}{zg.n:>5}{len(zg.pairs):>5}{zg.degree_mean:>6.2f}"
              f"{r['self_loops']:>5}{r['parallel_collapsed']:>4}"
              f"{r['nodes_raw'] - r['nodes_kept']:>6}{r['links_imputed']:>5}"
              f"{r['median_km']:>7.0f}")

        check(f"{name}: cleaning is fully accounted for",
              all(k in r for k in ("self_loops", "parallel_collapsed",
                                   "components", "links_imputed",
                                   "nodes_without_geo")))
        check(f"{name}: no self-loop survives",
              all(u != v for u, v in zg.pairs))
        check(f"{name}: no parallel edge survives",
              len({(u, v) for u, v in zg.pairs}) == len(zg.pairs))
        check(f"{name}: node ids are contiguous from zero",
              max(max(p) for p in zg.pairs) == zg.n - 1)
        check(f"{name}: the kept component is connected",
              connected(zg.n, zg.pairs))


        check(f"{name}: every link has a finite distance",
              len(zg.dist_km) == len(zg.pairs)
              and all(d >= 0.0 and d == d and d != float("inf")
                      for d in zg.dist_km),
              f"{r['links_zero_km']} co-located")


def check_build() -> None:
    name = "Cogentco"
    g1 = zoo.zoo_topology(name, np.random.default_rng(0), LINK_CFG)
    g2 = zoo.zoo_topology(name, np.random.default_rng(0), LINK_CFG)
    g3 = zoo.zoo_topology(name, np.random.default_rng(1), LINK_CFG)
    zg = zoo.parse_graphml(os.path.join(zoo.ZOO_DIR, f"{name}.graphml"))

    check("same seed gives an identical graph",
          np.array_equal(g1.edge_attr, g2.edge_attr))
    check("a different seed redraws capacity and loss",
          not np.array_equal(g1.edge_attr, g3.edge_attr))
    check("structure does not depend on the seed",
          np.array_equal(g1.edge_index, g3.edge_index),
          f"{g1.num_links} links either way")
    check("each link contributes two directed rows",
          g1.num_edges == 2 * len(zg.pairs), f"{g1.num_edges} rows")

    caps = set(np.unique(g1.edge_attr[:, A_BW_CAP]).tolist())
    check("capacity is drawn from the config's ladder",
          caps <= set(LINK_CFG["capacities"]), f"{sorted(caps)}")
    check("loss is drawn from the config's range",
          float(g1.edge_attr[:, A_LOSS].min()) >= LINK_CFG["loss"][0]
          and float(g1.edge_attr[:, A_LOSS].max()) <= LINK_CFG["loss"][1])
    check("free bandwidth starts at capacity",
          np.array_equal(g1.edge_attr[:, A_BW_FREE], g1.edge_attr[:, A_BW_CAP]))


    rows = g1.rows_for_path
    delays = [max(0.05, zoo.KM_TO_MS * d) for d in zg.dist_km]
    got = [float(g1.edge_attr[2 * k, A_DELAY]) for k in range(len(zg.pairs))]
    check("delay equals 5 us per great-circle km",
          max(abs(a - b) for a, b in zip(delays, got)) < 1e-9,
          f"min {min(got):.3f} ms, max {max(got):.3f} ms")
    check("delay is NOT rescaled into the synthetic range",
          max(got) > LINK_CFG["delay_ms"][1],
          f"max {max(got):.1f} ms against a synthetic ceiling of "
          f"{LINK_CFG['delay_ms'][1]} ms -- long-haul links are real")

    worst = min(float(g1.edge_attr[j, A_DELAY]) for j in range(g1.num_edges))
    check("no link is free, even where the distance is zero",
          worst > 0.0, f"smallest delay {worst:.3f} ms")
    floored = zoo.zoo_topology("Kdl", np.random.default_rng(0), LINK_CFG)
    kdl = zoo.parse_graphml(os.path.join(zoo.ZOO_DIR, "Kdl.graphml"))
    zeros = [k for k, d in enumerate(kdl.dist_km) if d == 0.0]
    check("a zero-km link takes exactly the delay floor",
          bool(zeros) and all(
              abs(float(floored.edge_attr[2 * k, A_DELAY]) - 0.05) < 1e-12
              for k in zeros),
          f"{len(zeros)} such links in Kdl")
    check("the cleaning report is carried on the graph",
          getattr(g1, "zoo_report", None) is not None)


def check_sparser_than_synthetic() -> None:
    rng = np.random.default_rng(0)
    for name, beta, m in (("Cogentco", 0.05, 2), ("Kdl", 0.02, 2)):
        real = zoo.zoo_topology(name, np.random.default_rng(0), LINK_CFG)
        n = real.n
        real_deg = 2.0 * real.num_links / n
        wax = waxman(n, rng, LINK_CFG, beta=beta)
        ba = barabasi_albert(n, rng, LINK_CFG, m=m)
        check(f"{name} is sparser than Waxman at n={n}",
              real_deg < 2.0 * wax.num_links / n,
              f"real {real_deg:.2f} vs waxman {2.0 * wax.num_links / n:.2f}")
        check(f"{name} is sparser than Barabasi-Albert at n={n}",
              real_deg < 2.0 * ba.num_links / n,
              f"real {real_deg:.2f} vs BA {2.0 * ba.num_links / n:.2f}")


def survey(directory: str) -> None:

    import glob
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*.graphml"))):
        try:
            zg = zoo.parse_graphml(path)
        except Exception as exc:
            rows.append((os.path.basename(path)[:-8], None, str(exc)[:50]))
            continue
        rows.append((zg.name, zg, ""))
    ok = [(n, z) for n, z, _ in rows if z is not None]
    ok.sort(key=lambda t: -t[1].n)
    print(f"{'network':<22}{'V':>5}{'L':>5}{'deg':>6}{'comp':>5}{'nogeo':>6}{'imp':>5}")
    for name, z in ok[:30]:
        r = z.report
        print(f"{name:<22}{z.n:>5}{len(z.pairs):>5}{z.degree_mean:>6.2f}"
              f"{r['components']:>5}{r['nodes_without_geo']:>6}{r['links_imputed']:>5}")
    print(f"\n{len(rows)} files, {len(ok)} parsed, "
          f"{sum(1 for _, z in ok if z.n >= 140)} with >=140 nodes kept")
    bad = [(n, e) for n, z, e in rows if z is None]
    for name, err in bad:
        print(f"  unusable: {name}: {err}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--survey", metavar="DIR",
                    help="re-run the selection survey over an extracted archive")
    args = ap.parse_args()
    if args.survey:
        survey(args.survey)
        return 0
    print("provenance");  check_digests()
    print("parsing and cleaning"); check_parse()
    print("graph construction");   check_build()
    print("real vs synthetic density"); check_sparser_than_synthetic()
    print()
    if FAILED:
        print(f"{FAILED} Zoo checks FAILED.")
        return 1
    print("All Zoo checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
