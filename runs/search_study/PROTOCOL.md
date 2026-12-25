# Search study: protocol fixed before the runs

Written on 22 December 2026, before any trajectory of this study. It is an internal protocol, not an external registration.

## What was known before
Exploratory runs with other random graphs, and on the saved traces, had already suggested the direction of several results. Those runs are not used here. Study B uses graphs and streams that did not exist when this file was written. Studies A and D reuse saved traces, so they describe known cases and are not independent confirmation.

## Methods
- `pruned`: least-delay path on links with enough bandwidth, then validation.
- `first`: first feasible path among K = 32 paths in delay order.
- `rule_K_M`: least summed inverse residual bandwidth among the first M feasible paths, K paths examined.
- `plain`: one inverse-bandwidth Dijkstra run, then validation.
- `two_step`: `plain`, and exact minimum delay if its path breaks a bound.
- `exact_delay`, `exact_inv`: exact constrained search on the full graph.
- `gtn_*`: saved learned checkpoints, K = 32, M = 8. `treatment`: NSFNET, revised training. `control`: NSFNET, original training. `ba`, `wax`: three Barabasi-Albert or Waxman graphs, original training. `treatment_nr`: `treatment` with the reject action off.

All candidate methods use `gtnq/solvers/search_baselines.CandidateGenerator`. It must return the same paths in the same order as the earlier generator. The runs of `first` and `rule_32_8` in Study A must reproduce every earlier admission decision.

## Studies
- **A. Saved cases.** USNET at five loads, four synthetic graphs, six carrier maps, ten streams each. Methods: `first`, `rule` with K/M = 8/8, 32/8, 32/32, 64/8, 64/64, 128/128, `plain`, `two_step`.
- **B. Fresh graphs (confirmatory).** Five families: USNET with redrawn link attributes, Waxman and Barabasi-Albert graphs with 100 and 200 nodes. Thirty graphs per family, one stream per graph. Arrival rate 0.6 x links / 43 per second, 600 s burn-in, 1,200 s measured. Methods: `pruned`, `first`, `rule_32_8`, `rule_32_32`, `two_step`, `exact_delay`, `exact_inv`, `gtn_treatment`, `gtn_ba`. Graph i uses checkpoint i mod 10.
- **C. Busier carriers.** The six carrier graphs with the arrival rate multiplied by eight, ten new streams, 600 s burn-in, 2,000 measured arrivals. Methods: `first`, `rule_32_8`, `rule_32_32`, `two_step`, `exact_inv`, `gtn_treatment`, `gtn_ba`.
- **D. Training arms on saved cases.** `ba` and `wax` on USNET (five loads); `control` (five seeds) and `wax` on the four synthetic graphs; `treatment_nr` on the six carriers.
- **E. Timing.** All methods on the 700 saved states, one process, one thread, after the other studies end.

## Unit and analysis
In Study B the unit is the graph. Blocking is the share of measured arrivals that are not admitted.
Primary contrasts, each in five families: (P1) `rule_32_8` minus `exact_inv`; (P2) `rule_32_32` minus `exact_inv`; (P3) `rule_32_32` minus `two_step`; (P4) `gtn_treatment` minus `rule_32_8`. Two-sided sign-flip tests with 1,000,000 random flips, Holm correction over all 20, and 95% bootstrap intervals over graphs. A contrast is supported in a family when its adjusted p is below 0.05 and its interval is above zero.
All else is secondary and is given with intervals only.

Each blocked request gets one cause: no feasible path on the empty graph; none under the current reservations; or a feasible path existed and was not used.

## Rules
No method, family, graph or seed is added or dropped after the first result is seen. Failures are reported. Every admitted path is checked by an independent replay.
