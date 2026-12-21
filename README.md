# Online QoS Routing Margin Decomposition: Replication Archive

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25405090.svg)](https://doi.org/10.5281/zenodo.25405090)

Code, configurations, Topology Zoo carrier graphs, frozen evaluation checksums,
trained leave-one-graph-family-out (LOFO) checkpoints, and derived logs for:

> M. K. Uludag, M. Karakus, E. Guler, F. Ayaz, K. Nahrstedt, and S. Uludag,
> **"Decomposing Gains in DRL-Based Online QoS Routing: Candidate Enumeration,
> Congestion-Aware Ranking, and Reward-Signal Collapse,"** 2026.

Companion inter-domain study archive:
[`CRADLEUM/InterDomain-QoS-Routing-Decomposition`](https://github.com/CRADLEUM/InterDomain-QoS-Routing-Decomposition)
([DOI: 10.5281/zenodo.25405093](https://doi.org/10.5281/zenodo.25405093))

## Summary of Findings

- **Single-request ceiling (E1):** Exact Pareto label-setting search solves the
  per-request constrained path problem; Yen's $K$-shortest with feasibility
  filtering ($K=20$) captures **99.7%** of the feasibility ceiling (`S/F`).
- **Online margin decomposition (E4, USNET, load 0.6, 10 seeds, 20,000 requests):**
  - Bandwidth-pruned Dijkstra blocks `0.2421`.
  - Candidate enumeration alone (`Yen + filter`, $K=32$) lowers blocking to `0.1927` (`-0.0494`).
  - One-line inverse-bandwidth ranking (`min. summed pressure`) lowers blocking
    further to `0.1676` (`-0.0251`, growing from 17% of the margin at load 0.3
    to 63% at load 1.5).
  - The 138,372-parameter edge-aware graph-attention Double-DQN policy blocks
    `0.1911` (`+0.0015` over its own enumerator, 95% CI `[-0.0043, +0.0078]`,
    McNemar $p=0.44$; significantly worse than the one-line rule at
    $p = 6.9 \times 10^{-35}$).
- **Signal diagnosis:** Because filtered candidates are all feasible, the class
  weight cancels within a request and the immediate reward names candidate 0
  the winner in 100% of 4,388 on-policy decisions (`0.075%` of bootstrapped return).
- **Generalisation & LOFO (E3):** Across six Internet Topology Zoo carriers (up
  to 754 nodes), the rule's margin narrows (`1.6%`–`9.5%`, significant on 2 of 6),
  while training on a three-graph family eliminates single-graph RL collapse
  without beating the one-line rule.

- **Pre-registered retraining (v1.0.2):** Retraining with three changes to the
  training signal makes the learned choice beat its own first candidate at every
  load. The changes are credit for blocked arrivals, a 120 s burn-in and a
  pressure term (`+0.0175` admission at load 0.6, 95% CI `[+0.0120, +0.0230]`,
  10 seeds). It still does not beat the one-line rule. A pre-registered ablation
  without the pressure term is inconclusive at load 0.6, so the gain is credited
  to the three changes together. See `runs/causal_control/RESULTS.md`.

## Repository Layout

```text
simulator/
  gtnq/          Exact Pareto oracle, classical/congestion baselines, DDQN encoder & heads
  configs/       base.yaml, agent.yaml, e1_ceiling.yaml, e4_online.yaml, e3_zoo.yaml
  data/zoo/      Six cleaned Internet Topology Zoo .graphml maps + PROVENANCE.md
  scripts/       freeze_sets.py, run_e1.py, run_e4.py, run_e8.py, train_agent.py,
                 diag_signal.py, diag_headroom.py, calibrate_zoo.py, selfcheck*.py,
                 make_figures.py
runs/
  frozen/        Frozen evaluation set definitions & SHA-derived checksums (base, E1, E4, E3)
  e1/            Verified 10-seed (7,200-request) one-shot E1 run
  e8/            Exact Pareto search timing sweep across 9 topologies (24 to 754 nodes)
  lofo/          20 trained LOFO checkpoints (trainwax s0..s9, trainba s0..s9),
                 per-request CSV logs on wax200/ba200/Cogentco, and Holm statistics
  causal_control/  Pre-registered retraining and ablation (v1.0.2): plans, hashes,
                 20 evaluated checkpoints, training histories and logs, USNET
                 per-request evaluation logs, analysis scripts and outputs
```

## Quick Verification (CPU only, no PyTorch required)

```bash
pip install -r requirements.txt
cd simulator
python3 scripts/selfcheck.py
python3 scripts/selfcheck_zoo.py
python3 scripts/freeze_sets.py --config configs/e4_online.yaml --out runs/check_frozen
python3 scripts/make_figures.py
```

### Reproducing Trained Policies (PyTorch required)

The 20 LOFO checkpoints (`runs/lofo/trainwax/s0..s9/best.pt` and
`runs/lofo/trainba/s0..s9/best.pt`) and complete LOFO per-request evaluation
logs are included directly. Single-graph NSFNET checkpoints and full 10-seed
E4/E2 runs can be reproduced deterministically from the frozen seeds in
`simulator/configs/e4_online.yaml` and `simulator/configs/agent.yaml`:

```bash
cd simulator
python3 scripts/train_agent.py --config configs/e4_online.yaml --agent configs/agent.yaml --seed 0 --out runs/nsfnet/s0
python3 scripts/run_e4.py --config configs/e4_online.yaml --checkpoints runs/nsfnet --out runs/e4
```

### The Pre-Registered Retraining (v1.0.2, PyTorch required)

The training options are `train.credit_blocked_arrivals`, `train.pressure_shaping`
and `train.burn_in_seconds`. All three are off by default, which reproduces the
original training exactly. The plans in `runs/causal_control/PREREGISTRATION.md`
and `ABLATION_PREREGISTRATION.md` were written and hashed before training. Check
them with:

```bash
cd runs/causal_control
sha256sum -c logs/prereg.sha256
```

To recompute every reported number from the included per-request logs:

```bash
python runs/causal_control/analyse.py runs/causal_control
python runs/causal_control/analyse_ablation.py runs/causal_control
```

`run_one.sh <arm> <seed>` (arms `treatment`, `control`, `noshape`),
`eval_all.sh` and `eval_ablation.sh` rerun training and evaluation. They
overwrite the archived outputs.

Archive notes:
- **Paths and host names.** In manifests and logs, absolute local paths were
  replaced by repository-relative ones, and the host name by `workstation`.
- **Stripped scripts.** As for the rest of the code, comments and docstrings were
  removed from the scripts. `analyse_ablation.py` therefore differs from its
  pre-launch hash in `logs/ablation_prereg.sha256`, but its syntax tree is
  identical to the hashed file. The two plan files are byte-identical to their
  hashed versions.

## Acknowledgements

Supported in part by TÜBİTAK project 120E448. Released under the MIT License.
