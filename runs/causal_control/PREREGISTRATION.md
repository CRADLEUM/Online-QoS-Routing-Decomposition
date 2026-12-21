# Causal control for Paper A's reward diagnosis: pre-registration

Written 2026-12-20 11:58 EST, before any training run of this experiment started.

## Question

Paper A says the learned chooser adds nothing because of the reward design, not
because of learning itself. The evidence so far is diagnostic: within one
request, the immediate reward only repeats the enumerator's delay order
(Proposition 3), and in training a block caused by an earlier choice never
enters the return. This experiment changes the reward and the credit assignment
and nothing else, and asks whether the learned choice then becomes useful.

## Arms

Both arms use the same code (`gtnq/agent/train.py` sha256 `55399f511bf1684e...`,
`gtnq/agent/replay.py` sha256 `42e9aa88e1fce5f0...`), `configs/agent.yaml`, 6,000
episodes per seed (the paper's budget), the five training loads, NSFNET for
training and `wax30` for validation, and best-on-validation checkpoint selection.

- **Control:** all new options off. With them off, the trainer was verified to be
  identical to the published one: same 1,097 transitions, same transition digest,
  same weights after 20 episodes on one seed. Seeds 0 to 4.
- **Treatment:** three changes, together.
  1. `credit_blocked_arrivals: true`. An arrival with no feasible candidate adds
     `-0.2` (the existing `reject_penalty_feasible`) if it is feasible on the empty
     network, else 0, discounted, to the previous decision's reward. That decision
     bootstraps with `gamma ** gap`, where `gap` counts every arrival up to the next
     decision.
  2. `pressure_shaping: 0.13`. The installed reward also subtracts
     `0.13 * sum_e(beta / b_e)` over the path's links, the rule's own metric.
  3. `burn_in_seconds: 120`. Each training episode first routes two mean holding
     times of arrivals with the first candidate, recording nothing, so training
     starts from a loaded network.
  Seeds 0 to 9.

`lambda_p = 0.13` came from a rule fixed in advance and applied to training data
only (NSFNET train split, five loads, first-candidate replay, 5,236 decisions with
at least two candidates). The rule sets the pressure term's median within-request
spread to 0.15, ten times the delay term's measured 0.015, and caps the
95th-percentile installed penalty at 0.5. The median pressure spread was 1.1936,
giving 0.1257, rounded to 0.13. The cap (0.307) did not bind. At 0.13 the p95
penalty is 0.21, below the smallest class weight (0.75).

## Evaluation

This is the paper's E4 protocol, unchanged. USNET test split, loads 0.3, 0.6, 1.0, 1.5
and 2.0, 10 evaluation seeds of 2,000 requests, evaluation seed k loads training
seed k's `best.pt`, and paired hierarchical bootstrap. `yen_filter` (first
candidate) and `min_sum_util` (the rule) run on the same traces. The control,
with five checkpoints, is evaluated on evaluation seeds 0 to 4.

## Primary outcome and decision rule

At the headline load 0.6, the treatment's choice term is
`C_T = B(yen_filter) - B(treatment)`, paired over 10 seeds x 2,000 requests, with a
95% hierarchical-bootstrap interval.

- If `C_T > 0` and its interval excludes zero, the claim that the reward design
  causes the null is supported by intervention.
- Otherwise, the reward changes do not rescue the learned chooser, and the paper's
  causal sentence must be weakened to a diagnosis.

## Secondary outcomes

These are reported whatever they show.

- The treatment against the rule at 0.6: does it match it, beat it, or trail it?
- The treatment's choice term at all five loads.
- The validation-blocking trend over training: does the treatment now improve
  with training, where the published policy was flat?
- The control against the paper's published learned-policy rows: is the result
  reproduced on this machine?

## What is not allowed

- Changing `lambda_p`, the burn-in or the penalty after seeing any result.
- Dropping a seed.
- Reporting only the loads that favour one arm.
