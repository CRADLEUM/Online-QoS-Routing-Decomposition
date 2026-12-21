# Causal control: results (run 2026-12-20 to 2026-12-21)

The pre-registration is `PREREGISTRATION.md`. Its sha256 (ff428a5e2fb1d4fd...) is unchanged since
2026-12-20 11:58 EST, and `logs/prereg.sha256` holds the stored hash.

## What ran
- **Training.** Treatment seeds 0-9 and control seeds 0-4, at 6000 episodes each. All 15 runs exited 0
  (`logs/done.txt`). Training ended at 2026-12-21 00:18 EST.
- **Evaluation.** The E4 protocol on USNET at loads 0.3, 0.6, 1.0, 1.5 and 2.0, with 10 evaluation seeds
  of 2000 requests each. It ended at 00:25 EST. Outputs are in `eval/load_*`. `eval/repro_l0.6` is the
  earlier reproduction of the published load-0.6 baselines.
- **Checkpoints.** `treatment/seed*/best.pt` and `control/seed*/best.pt` are the checkpoints that were
  evaluated. The `last.pt` files were not copied here.

## Analysis outputs
- `analysis.txt` holds the full printout of `analyse.py`. `results.json` holds the same numbers as JSON.
- `per_seed.txt` comes from `per_seed.py`. It is exploratory and was not pre-registered.

## Deviation log
1. **Training-curve block crashed.** On the first automatic run, the training-curve block of `analyse.py`
   crashed with an IndexError. The cause: `train.py` writes `history.json` as `{config, parameters,
   history}`, and the parser expected a bare list. The earlier dry run used substitute data and never
   reached this path. I added one line to unwrap the `history` key and re-ran the whole script. The
   evaluation tables and the primary verdict printed before the crash, and they are identical in both
   runs. No test, threshold, seed or load changed.

## Primary outcome (pre-registered)
C_T = B(yen_filter) - B(treatment) at load 0.6, over 10 seeds:
**+0.0175 [+0.0120, +0.0230]**. Verdict: **SUPPORTED**.

## Secondary outcomes (see `analysis.txt` for all values)
- **Treatment vs rule.** B(rule) - B(T) is -0.0076 [-0.0123, -0.0029] at load 0.6. The rule is still
  better at loads 0.3, 0.6 and 1.5 (each interval excludes 0). At loads 1.0 and 2.0 the intervals
  include 0.
- **C_T at all loads.** It is positive with an interval excluding 0 at every load: +0.0066 (0.3),
  +0.0175 (0.6), +0.0202 (1.0), +0.0214 (1.5) and +0.0216 (2.0).
- **Control vs published.** The control's choice term on seeds 0-4 is -0.0014 [-0.0092, +0.0066] at
  load 0.6. Its intervals include 0 at loads 0.6 to 2.0. At 0.3 it is negative, at -0.0075. This
  reproduces the published finding that the learned choice adds nothing. The baselines reproduce the
  published values exactly: rule 0.1676, yen_filter 0.1927.
- **Treatment vs control (seeds 0-4).** Treatment is better at every load. At load 0.6 the difference
  is +0.0195 [+0.0126, +0.0260].
- **Validation trend.** The treatment mean fell from 0.3084 to 0.2923 (OLS p = 0.003, Wilcoxon
  p = 0.002, 0 of 10 seeds worse). The control stayed flat at about 0.32 to 0.33: first-to-last change
  -0.0027, Wilcoxon p = 0.625.

## Exploratory (not pre-registered)
- **Per-seed wins.** The treatment beats yen_filter on 10 of 10 evaluation seeds at loads 0.3, 0.6, 1.0
  and 2.0, and on 9 of 10 at load 1.5. It beats the rule on 1 of 10 seeds at loads 0.3 to 1.0, on 2 of
  10 at 1.5, and on 4 of 10 at 2.0.
- **Validation vs test.** On the validation topology, the treatment's final mean (0.2923) is not below
  the yen_filter validation number recorded earlier in this project (0.2875). The gain over yen_filter
  shows on the USNET test split.

# Ablation: credit fix without the pressure reward (run 2026-12-21)

The plan is in `ABLATION_PREREGISTRATION.md` (sha256 a17dda19...). That file and `analyse_ablation.py`
were checked against `logs/ablation_prereg.sha256` after the run, and both match.

## What ran
- **Training.** Arm `noshape`: credit for blocked arrivals, 120 s burn-in, pressure reward 0.0. Seeds 0-4
  at 6000 episodes each. All 5 runs exited 0, and training ended at 10:34 EST.
- **Evaluation.** All six solvers ran again on USNET at the five loads, into `eval_ablation/`. It ended
  at 10:44 EST.
- **Outputs.** The full printout is `ablation_analysis.txt`, and `ablation_results.json` holds the same
  numbers.
- **Reproduction check.** It passed. yen_filter, min_sum_util and gtn_treatment match the causal-control
  evaluation exactly at all five loads.
- **Deviations.** None.

## Primary (pre-registered)
- A = B(yen_filter) - B(noshape) at load 0.6, seeds 0-4: **+0.0117 [-0.0035, +0.0255]**. Not positive.
- S = B(noshape) - B(treatment) at load 0.6, seeds 0-4: **+0.0064 [-0.0025, +0.0174]**. Not positive.
- **Pre-registered reading: case 4, inconclusive.** Paper A reports the bundle of three changes as the
  causal claim and says that the ablation could not separate the parts.

## Secondary (pre-registered, all loads, seeds 0-4)
| Load | A (yen - noshape) | S (noshape - treatment) | N (control - noshape) | R (rule - noshape) |
|---|---|---|---|---|
| 0.3 | +0.0022 [-0.0056, +0.0088] | +0.0043 [-0.0017, +0.0124] | +0.0097 [+0.0010, +0.0171] | -0.0148 [-0.0230, -0.0084] |
| 0.6 | +0.0117 [-0.0035, +0.0255] | +0.0064 [-0.0025, +0.0174] | +0.0131 [+0.0016, +0.0239] | -0.0121 [-0.0240, -0.0023] |
| 1.0 | +0.0219 [+0.0125, +0.0313] | -0.0032 [-0.0110, +0.0045] | +0.0205 [+0.0117, +0.0293] | -0.0001 [-0.0070, +0.0067] |
| 1.5 | +0.0227 [+0.0140, +0.0312] | -0.0060 [-0.0187, +0.0061] | +0.0195 [+0.0110, +0.0280] | -0.0083 [-0.0191, +0.0022] |
| 2.0 | +0.0238 [+0.0147, +0.0328] | -0.0047 [-0.0142, +0.0044] | +0.0232 [+0.0139, +0.0333] | +0.0048 [-0.0033, +0.0130] |

- **N.** It is positive at every load. The credit fix and burn-in, without the pressure reward, beat the
  old training code at every load.
- **A.** It is positive at loads 1.0, 1.5 and 2.0, but not at 0.3 or 0.6.
- **S.** Its interval includes 0 at every load. No load shows a detectable gain from the pressure reward.
- **R.** The rule beats noshape at loads 0.3 and 0.6. At 1.0, 1.5 and 2.0 the intervals include 0.
- **Validation trend for noshape.** The mean fell from 0.3265 to 0.2897 (OLS p < 0.001; Wilcoxon on
  first-to-last p = 0.062 with 5 seeds). 0 of 5 seeds got worse.

## Exploratory (not pre-registered): per-seed spread (`per_seed_ablation.txt`)
- **Evaluation seed 0 is the outlier.** At load 0.6 it blocks 0.1950, worse than both yen_filter
  (0.1805) and the control (0.1910). Seeds 1 and 2 block 0.1655 and 0.1675, level with the treatment.
  Seeds 3 and 4 fall in between. So the seeds spread widely at load 0.6, and seed 0 is the main outlier.
- **Not dropped.** Seed 0 stays in every analysis, as the pre-registration requires.
- **No more seeds now.** Adding seeds after seeing an inconclusive result would be optional stopping, so
  none were added.
