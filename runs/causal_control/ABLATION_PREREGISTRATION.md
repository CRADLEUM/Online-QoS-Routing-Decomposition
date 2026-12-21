# Ablation pre-registration: credit fix without the pressure reward

Written on 2026-12-21, before any ablation run started. Its sha256 is stored in
`~/gtnq-causal-control/logs/ablation_prereg.sha256` at launch.

## Why
The causal control (`PREREGISTRATION.md`, results in `RESULTS.md`) passed its primary test. The
treatment beat yen_filter at load 0.6 by +0.0175 [+0.0120, +0.0230]. But the treatment bundled three
changes:
1. credit for blocked arrivals;
2. a 120 s burn-in;
3. a pressure reward with coefficient 0.13.

The pressure reward uses the same quantity as the min_sum_util rule. So the result cannot tell whether
the credit fix helps on its own, or whether the policy mostly learned the rule's signal. This ablation
removes the pressure reward and keeps everything else.

## Arm
- **Name:** `noshape`.
- **Settings:** `train.credit_blocked_arrivals=true`, `train.burn_in_seconds=120`,
  `train.pressure_shaping=0.0`.
- **Unchanged:** all other settings match the treatment. That covers the config `configs/agent.yaml`,
  6000 episodes, the training loads, validation on wax30_val, and checkpoint selection by `best.pt`.
- **Seeds:** training seeds 0-4. These are the same seed indices as treatment 0-4 and control 0-4.
- **Code:** the same `train.py` and `replay.py` as the causal control, with no code change.

## Evaluation
- **Protocol:** the same E4 protocol on USNET at loads 0.3, 0.6, 1.0, 1.5 and 2.0, with 10 evaluation
  seeds of 2000 requests each.
- **Solvers:** yen_filter, min_sum_util, bw_pruned_dijkstra, gtn_treatment (10 checkpoints),
  gtn_control (5 checkpoints) and gtn_noshape (5 checkpoints). All of them run again in one new
  evaluation folder, `eval_ablation/`.
- **Seeds compared:** gtn_noshape is compared on evaluation seeds 0-4 only. Each evaluation seed k loads
  training seed k's checkpoint.
- **Reproduction check:** the yen_filter, min_sum_util and gtn_treatment blocking values must match the
  causal-control evaluation. If they do not, I report the mismatch before reading the ablation.

## Primary outcome
A = B(yen_filter) - B(noshape) at load 0.6, on evaluation seeds 0-4 (10,000 paired requests). It uses
the paired hierarchical bootstrap (`gtnq.stats.paired_difference`, 10,000 resamples, 95%).
A is positive when its interval excludes 0 and its point estimate is above 0.

## Secondary outcomes
All are computed on evaluation seeds 0-4 at all five loads:
- **S** = B(noshape) - B(treatment). This is what the pressure reward adds on top of the credit fix.
- **N** = B(control) - B(noshape). This is what the credit fix and burn-in add over the old code.
- **R** = B(rule) - B(noshape). This compares noshape with the rule.
- **Validation trend** for noshape: OLS slope, first-to-last change, and the number of seeds that got
  worse.

## How Paper A's causal sentence will read, fixed now
S counts as positive only when its interval excludes 0 and its point estimate is above 0.

| Case | Condition | Reading |
|---|---|---|
| 1 | A positive, S not positive | The credit fix with burn-in is enough to make the learned choice useful. The pressure reward adds no detectable gain. If S is negative with an interval that excludes 0, the reading says the pressure reward hurt. |
| 2 | A positive, S positive | Both help. The credit fix alone makes the learned choice useful, and the pressure reward adds more. |
| 3 | A not positive, S positive | The credit fix alone does not make the learned choice useful. The gain needs the pressure reward, which carries the rule's own signal. |
| 4 | A not positive, S not positive | Inconclusive. Paper A reports the bundle only and says the ablation could not separate the parts. |

## Rules
- No change to this plan after any ablation result is seen.
- No dropped seeds and no choice of loads after the fact. Every load is reported.
- Any deviation goes into the deviation log in `RESULTS.md`, with its reason.
