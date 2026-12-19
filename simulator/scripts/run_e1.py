from __future__ import annotations

import argparse
import json
import os

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from gtnq import config as config_mod
from gtnq import metrics, runlog, timing
from gtnq.datasets import FrozenSets
from gtnq.provenance import RunManifest
from gtnq.runner import run_oneshot, seeds_for
from gtnq.solvers import build as build_solver


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/e1_ceiling.yaml")
    ap.add_argument("--out", default="runs/e1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--set", action="append", default=[], metavar="key.sub=value")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = config_mod.load(args.config, args.set)
    timing.pin_threads(int(cfg.get_path("timing.torch_threads", 1)))

    sets = FrozenSets(cfg["data"])
    episodes = sets.split(args.split)
    solvers = {}
    for spec in cfg["solvers"]:
        solver = build_solver(spec)
        solvers[solver.name if isinstance(spec, str) else
                (spec.get("name") if isinstance(spec, dict) else solver.name)] = solver

    seeds = seeds_for(cfg)
    manifest = RunManifest(
        experiment=cfg.get("experiment", "e1_ceiling"), config_hash=cfg.hash,
        config=cfg.to_dict(), seeds={"base": int(cfg.get_path("data.seed", 0)),
                                     "run": seeds},
    )
    sets.write(args.out)

    report = (None if args.quiet else (lambda msg: print(f"  ... {msg}", flush=True)))
    print(f"config hash : {cfg.hash}")
    print(f"split       : {args.split} "
          f"({len(episodes)} topologies, {sum(len(e.requests) for e in episodes)} requests)")
    print(f"methods     : {', '.join(solvers)}")
    print(f"seeds       : {len(seeds)}\n")

    log_path = run_oneshot(episodes, solvers, args.out, seeds=seeds,
                           manifest=manifest, progress=report,
                           requests_for=sets.requests_for,
                           warmup_rounds=int(cfg.get_path("timing.warmup_rounds", 20)))

    rows = runlog.read(log_path).to_dict("records")
    table = metrics.comparison_table(rows)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(table, fh, indent=2)

    print(f"\nlog         : {log_path}")
    header = (f"\n{'method':<22}{'F/N':>8}{'S/F':>8}{'S/N':>8}"
              f"{'rejected':>10}{'rej.prec':>10}{'bad installs':>14}{'median us':>11}")
    print(header)
    print("-" * len(header.strip("\n")))
    for row in table:
        median_us = ("-" if row["median_route_time_ns"] is None
                     else f"{row['median_route_time_ns'] / 1e3:.1f}")
        print(f"{row['method']:<22}{row['F/N']:>8.3f}{row['S/F']:>8.3f}"
              f"{row['S/N']:>8.3f}{row['rejected']:>10}"
              f"{row['reject_precision']:>10.3f}{row['violated_installs']:>14}"
              f"{median_us:>11}")


    unvalidated = {name for name, solver in solvers.items()
                   if not getattr(solver, "validates", True)}
    offenders = {r["method"]: r["violated_installs"] for r in table
                 if r["violated_installs"] and r["method"] not in unvalidated}
    expected = {r["method"]: r["violated_installs"] for r in table
                if r["violated_installs"] and r["method"] in unvalidated}

    if expected:
        print(f"\nnote: {expected} -- installs without validating, by design. "
              f"This is the F4 failure mode reproduced on purpose: a method can look "
              f"strong on reward while most of its routes violate their class.")
    if offenders:
        print(f"\nWARNING: {offenders} installed paths violate their QoS class. "
              f"For a validating method that must be zero -- see F4 in the review.")
        return 2
    print("\nAll validating methods installed only feasible paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
