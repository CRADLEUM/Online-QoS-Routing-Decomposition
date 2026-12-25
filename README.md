# Search Before Learning: code, request streams and logs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25405090.svg)](https://doi.org/10.5281/zenodo.25405090)

This is the code and data of the paper

> M. K. Uludag, M. Karakus, E. Guler, F. Ayaz, K. Nahrstedt, and S. Uludag,
> "Search Before Learning: What Limits Candidate-Path QoS Routing," manuscript, 2026.

Many QoS routers list a few short paths and then choose one, by a simple rule or with a
learned selector. The paper measures what the list, the rule and the learning each
contribute. It compares them with an exact search of the full network that uses the same
cost as the rule. All methods see the same request streams.

## Main results

- **Where blocking comes from.** On the eleven fixed graphs, 18 to 63% of the
  blocking of a router that takes the first feasible path cannot be avoided. Of the rest,
  the rule removes 3 to 28% and exact search 7 to 54%.
- **Longer lists.** A longer list closes the gap to exact search only on USNET, the
  smallest test network. Exact search takes 0.57 to 1.18 times as long as the rule on
  a list of 32 paths.
- **Learning.** The learned selector depends strongly on its training. No version matches
  the rule on the larger graphs.
- **New graphs and higher load.** On 150 graphs drawn after the study protocol was
  written, exact search blocks 0.6 to 2.7 percentage points fewer requests than the
  rule, and the learned selector blocks 1.3 to 1.8 points more. At eight times the arrival
  rate on the six carrier maps, the gap between the rule and exact search is smaller, and
  on two maps its sign is uncertain.

The study protocol was written before the runs. It is an internal document and was not
registered with an outside party.

## Contents

| Folder | Contents |
|---|---|
| `simulator/gtnq/` | Routing code: path lists, rules, exact searches, learned selector, request simulator |
| `simulator/scripts/` | Programs that run, replay, analyse and time the experiments, and the training program |
| `simulator/configs/`, `simulator/data/zoo/` | Settings, and six cleaned carrier maps with their provenance |
| `runs/search_study/` | Protocol, the one deviation from it, the plan of all 3,340 runs, computing times |
| `runs/causal_control/` | Checkpoints and training records of the selectors trained on NSFNET |
| `runs/lofo/` | Checkpoints, training logs and training commands of the selectors trained on synthetic graphs |
| `runs/e1/`, `runs/frozen/` | Test on an empty network, and checksums of the fixed request sets |
| `analysis/` | Evidence files, and the programs that build the tables and figures from them |

The request streams and complete logs are too large for GitHub. They are a second file of
the [Zenodo record](https://doi.org/10.5281/zenodo.25405090), named
`Online-QoS-Routing-Decomposition-v2.0.0-logs.zip` (about 1.2 GB). It adds these folders:

| Folder | Contents |
|---|---|
| `runs/search_study/*.tar` | New graphs and request streams, complete logs, one replay report per run |
| `runs/earlier_runs/` | Graphs, streams and logs of the earlier runs on the fixed graphs, 725 of which are used in the paper, and the logs behind Tables S9 and S10 |
| `runs/timing_states/` | The 700 saved network states used to measure computing time |

Both files of the record unpack into the same folder. In a git clone, copy the `runs`
folder of the unpacked logs over the `runs` folder of the clone.

## Setup

Use Python 3.11 or later and run every command from the top folder of this repository.

```bash
pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

PyTorch is needed only for the learned selector, so `requirements.txt` does not include it.
LaTeX with PGFPlots is needed only for the figures. The study used Python 3.14.4, NumPy 2.3.5
and PyTorch 2.9.1.

## Quick test

These commands need no logs and take about a minute.

```bash
python3 simulator/scripts/test_search_baselines.py
python3 simulator/scripts/selfcheck.py
python3 analysis/build_search_tables.py
```

The first command compares the search methods with brute force on small graphs. The second
tests the simulator. The third rebuilds the table rows and the numbers in the text from
`analysis/search_study/`. The files in `analysis/generated_tables/` do not change.
`python3 analysis/make_search_figures.py` draws the result figures.

## Check the results from the logs

Unpack the logs first. Then replay every run in a separate folder:

```bash
(cd runs && sha256sum --quiet -c LOGS_SHA256SUMS)
mkdir check
cp runs/search_study/plan.json runs/search_study/earlier_causes.json check/
tar -xf runs/search_study/inputs.tar -C check
tar -xf runs/search_study/logs.tar -C check
python3 simulator/scripts/verify_search_study.py verify --out check --workers 8
python3 simulator/scripts/verify_earlier_runs.py --out check --workers 8
```

The two programs use none of the simulator code. They replay the 4,065 runs behind the
blocking results, with 24,308,744 requests. They check each admitted path against its
bounds and the free bandwidth, and they recompute the cause of blocked requests. Each program
takes a few minutes.

Then rebuild the evidence files from the logs and compare them with the ones in this
repository:

```bash
python3 simulator/scripts/check_score_ties.py --out check --workers 8
python3 simulator/scripts/export_search_study.py --out check --timing runs/search_study/timing --to check/evidence
python3 simulator/scripts/analyze_search_study.py --out check --to check/evidence/search_study.json
diff -r check/evidence analysis/search_study
```

`diff` prints nothing when all files are the same. The intervals and tests draw random numbers
from a fixed seed. Another NumPy version can draw other numbers and change them slightly.

## Check the trained selectors

Training keeps the checkpoint with the lowest blocking on a validation graph. This command
repeats that validation for all 40 selectors. It needs PyTorch but not the logs file, and it
takes about a minute on eight cores.

```bash
python3 simulator/scripts/check_checkpoints.py --workers 8
```

For 39 of the 40 selectors, the result is the lowest value in the training log. The logs of the
selectors trained on synthetic graphs end before the budget of 6,000 episodes, at episode 4,500
(Barabasi-Albert) and 5,000 (Waxman). The checkpoint `runs/lofo/trainwax/s2` is slightly better
than every value in its log, so it was saved after the log ends. With another PyTorch version,
single decisions of a selector can differ.

## Run the experiments again

```bash
python3 simulator/scripts/run_search_study.py prepare --out new-study
python3 simulator/scripts/run_search_study.py execute --out new-study --workers 8
python3 simulator/scripts/run_search_study.py execute --out new-study --workers 8 --learned
```

`prepare` draws the graphs and request streams again from their seeds. It also reads the
streams of the earlier runs, so it needs the logs. The last command runs the learned selector.
The full study takes several hours.

- `time_search_study.py --out new-timing --cpu 2` measures computing times on the saved states.
- `run_earlier_runs.py` made the earlier runs. See `--help`.
- `train_agent.py` trains a selector. The commands are in `runs/causal_control/run_one.sh` and
  `runs/lofo/train.sh`.

## Which files belong to which result

| Result | Evidence | Records |
|---|---|---|
| Tables 4 to 8, S2 to S6, Figures 2 to 5 | `analysis/search_study/` | `runs/search_study/`, `runs/earlier_runs/` |
| Table S7, empty network | `analysis/supplement/empty_network.json` | `runs/e1/` |
| Table S8, change during the measurement | `analysis/supplement/drift.json` | `runs/earlier_runs/scaling/` |
| Table S9, decisions of the selector | `analysis/supplement/diagnostic.json` | `runs/earlier_runs/diagnostic/` |
| Table S10, simple choices | `analysis/supplement/headroom.json` | `runs/earlier_runs/headroom/` |
| Table S11, training without the pressure term | `analysis/supplement/training.json` | `runs/causal_control/` |

## What was changed for this public copy

- **Programs.** Comments and docstrings were removed, and folder names follow this repository.
  `runs/search_study/code_digests.json` links each file to the digest of the file that ran.
- **Text records.** Absolute paths were shortened, and host names were replaced by `workstation`.
  Checksums that cover such a record refer to the original file.
- **Streams and logs.** These were not changed. Their checksums in the study plan, in the run
  summaries and in `runs/search_study/SHA256SUMS` still hold.

## Earlier versions

Versions 1.0.0 to 1.0.2 belong to an earlier version of this work, with the title "Decomposing
Gains in DRL-Based Online QoS Routing". They remain available as tags and on Zenodo. The paper
still uses their routing code, carrier maps, checkpoints and test on an empty network.

These files were kept from version 1, but the paper does not use them: `runs/e8/`, the results in
`runs/lofo/eval/` with `AGGREGATE.txt`, `aggregate_lofo.py` and `lofo_holm.py`, and the scripts
`run_e8.py`, `diag_signal.py`, `diag_headroom.py` and `make_figures.py`. The records in
`runs/causal_control/` call their training plans pre-registrations. The plans were written and
hashed before training, but they were not registered with an outside party.

## License and funding

MIT License. Supported in part by TÜBİTAK project 120E448.
