# Topology Zoo data — provenance

## What these files are

Six GraphML topologies from the Internet Topology Zoo, vendored unmodified.
They are the real carrier networks used in Paper A's E3 generalisation test.

Cite the dataset: S. Knight, H. X. Nguyen, N. Falkner, R. Bowden and M. Roughan,
"The Internet Topology Zoo", *IEEE Journal on Selected Areas in Communications*,
vol. 29, no. 9, pp. 1765–1775, 2011.

## How they were obtained — 17 December 2026

`http://www.topology-zoo.org/files/archive.zip` **did not respond** (TCP connect
to port 80 timed out after 134 s; the HTTPS host likewise failed to connect).
The archive was therefore retrieved from the Internet Archive's snapshot:

    http://web.archive.org/web/2020id_/http://www.topology-zoo.org/files/archive.zip
    -> http://web.archive.org/web/20260304173450id_/https://topology-zoo.org/files/archive.zip

| property | value |
|---|---|
| bytes | 1 087 032 |
| SHA-256 | `7c15c2acac91514f25c77ebbadad1ec6ce4f1a9b01148b7678d4c9255c70b783` |
| contents | 522 files = 261 topologies × {`.gml`, `.graphml`} |
| member mtime | 2012-07-18 12:44 (the canonical 2012 release) |

Only the `.graphml` members were used. Whoever re-runs this should check the
origin first and fall back to the snapshot only if it is still down; the SHA-256
above identifies the exact archive these six files came from.

## SHA-256 of the vendored files

    fca525c7484c1044feb09add79fec0861d4b234622e5d07b7d202470ad0a09ca  Cogentco.graphml
    e20cd0f5ecf0279d3308b90fa6749c41563d8463e45ba13f19460289f94946c5  Colt.graphml
    f04e777acee85df006eb2118647638350337a31a0ed668a9aab381e94797df76  GtsCe.graphml
    f0ef1032bb89695c53dc7ff95cbbdb773eb1ca0a9f3b4396cd293bac1db961cf  Kdl.graphml
    aaa0f6c283ece2d2365afbcecd90fbd112d3e064b9fb420e94c07a0f80253ae2  TataNld.graphml
    8fbb72f0ee93a08f062a8be1844c393e232ca4e59185254694651a026b2254ee  UsCarrier.graphml

`scripts/selfcheck_zoo.py` verifies these digests, so a file that is edited or
replaced fails the self-check rather than quietly changing a published result.

## Why these six, out of 261

Selection was on structural criteria, fixed before any routing was run:
at least 140 nodes after cleaning, a single connected component, and geographic
coordinates on enough nodes that propagation delay is mostly measured rather
than imputed. Nine networks met the size-and-connectivity bar; of those, `Pern`
(119 of 127 nodes without coordinates), `DialtelecomCz` (56 components, largest
138 of 193) and `Ion` (22 of 125 without coordinates, and a near-duplicate of
`UsCarrier` in extent) were excluded. The six kept span 145–754 nodes and three
continents.

The full 261-network survey is reproducible with `scripts/selfcheck_zoo.py
--survey <dir>` pointed at an extracted archive; the selection above is not
cherry-picked on any routing outcome, and no routing result influenced it.

## What is real in a loaded graph, and what is not

**Real:** nodes, links, and coordinates — hence propagation delay, computed as
great-circle distance × 5 µs/km (single-mode fibre, ≈2×10⁸ m/s).

**Not real:** capacity and loss, drawn from the study's shared `link` config.
This is forced rather than chosen: the `LinkSpeedRaw` attribute is absent from
**every** edge of all six networks (0% coverage), so there is no real capacity
in the data to use. Any paper reporting these rows must state it.
