# Deviation from the protocol

`PROTOCOL.md` was not changed after the runs started.

**Reproduction of earlier decisions.** The protocol says that the Study A runs of `first` and `rule_32_8` must reproduce every earlier admission decision. All 150 runs of `first` do. Of the 150 runs of `rule_32_8`, 105 follow the same paths and 45 do not. Nine of the 45 also change at least one admission decision.

**Cause.** `scripts/check_score_ties.py` replays both logs up to the first difference, where the network state is the same, with exact fractions. In all 45 runs the two chosen paths have exactly equal scores. The earlier code summed `b/free`, the new code sums `1/free`. Rounding in the last digit then breaks the tie differently, and later states can drift apart.

**Effect.** The mean blocking of a case changes by at most 0.034 percentage points, and a single run by at most 0.27. The paper uses the new runs of both methods.

**Change made after the runs.** `analyze_search_study.py` stopped because it required zero different paths. It now requires that every first difference is an exact tie. No method, run, contrast or test was changed.
