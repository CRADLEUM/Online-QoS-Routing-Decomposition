from __future__ import annotations

import argparse
import json
import os

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from gtnq import config as config_mod
from gtnq import metrics, runlog, stats, timing
from gtnq.datasets import FrozenSets
from gtnq.provenance import RunManifest
from gtnq.runner import run_online, seeds_for
from gtnq.solvers import build as build_solver


def _admission_by_cell(rows, method: str):

    cells: dict[tuple, dict[int, float]] = {}
    for r in rows:
        if r["method"] != method:
            continue
        key = (r["seed"], r["topology"])
        admitted = r.get("admitted")
        if admitted is None:
            admitted = r.get("satisfied")
        cells.setdefault(key, {})[int(r["request_idx"])] = (
            1.0 if bool(admitted) else 0.0)
    return cells


def _paired_groups(rows, method_a: str, method_b: str):

    a_cells, b_cells = _admission_by_cell(rows, method_a), _admission_by_cell(rows, method_b)
    groups_a, groups_b = [], []
    for key in sorted(set(a_cells) & set(b_cells)):
        shared = sorted(set(a_cells[key]) & set(b_cells[key]))
        if not shared:
            continue
        groups_a.append([a_cells[key][i] for i in shared])
        groups_b.append([b_cells[key][i] for i in shared])
    return groups_a, groups_b


def decomposition_lines(total: float, enumeration: float, policy: float,
                       full: str, control: str, reference: str) -> tuple[bool, list[str]]:

    decomposable = total > 1e-12

    def share(x: float) -> str:
        return f"{x / total:>6.1%}" if decomposable else "   n/a"

    lines = [
        f"{'term':<34}{'delta':>10}{'share':>10}",
        "-" * 54,
        f"{'total (' + full + ')':<34}{total:>10.4f}"
        f"{('100.0%' if decomposable else 'n/a'):>10}",
        f"{'  candidate enumeration (' + control + ')':<34}"
        f"{enumeration:>10.4f}{share(enumeration):>10}",
        f"{'  the learned choice':<34}{policy:>10.4f}{share(policy):>10}",
    ]
    if not decomposable:
        lines.append(
            f"\n  verdict: THERE IS NO MARGIN TO DECOMPOSE -- {full} is "
            f"{-total:.4f} WORSE\n           than {reference} in admission, so "
            f"neither term is a share of a gain.\n           Report the blocking "
            f"table; the decomposition does not apply.")
    else:
        lines.append("\n  verdict: " + (
            "the learned choice carries the margin" if policy > total / 2 else
            "MOST OF THE MARGIN IS CANDIDATE ENUMERATION, NOT LEARNING"))
        if policy <= total / 2:
            lines.append(
                "  -> Draft Section 6.2 fixes the consequence in advance: the "
                "honest\n     description is a candidate-generation result "
                "with a learned\n     tie-breaker, and the title, abstract and "
                "contributions change.")
    return decomposable, lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/e4_online.yaml")
    ap.add_argument("--out", default="runs/e4")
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


        label = spec.get("as") if isinstance(spec, dict) else None
        spec = ({k: v for k, v in spec.items() if k != "as"}
                if isinstance(spec, dict) else spec)
        solver = build_solver(spec)
        key = label or (spec if isinstance(spec, str) else spec.get("name"))
        if key in solvers:
            raise KeyError(f"two solvers share the label {key!r}; give one an "
                           f"`as:` label so both appear in the results")
        solvers[key] = solver

    seeds = seeds_for(cfg)
    load = cfg.get_path("data.poisson_load")
    manifest = RunManifest(
        experiment=cfg.get("experiment", "e4_online"), config_hash=cfg.hash,
        config=cfg.to_dict(),
        seeds={"base": int(cfg.get_path("data.seed", 0)), "run": seeds},
    )
    sets.write(args.out)

    print(f"config hash : {cfg.hash}")
    print(f"offered load: {load} req/s, mean holding "
          f"{cfg.get_path('data.mean_duration')} s")
    print(f"methods     : {', '.join(solvers)}\nseeds       : {len(seeds)}\n")

    report = (None if args.quiet else (lambda msg: print(f"  ... {msg}", flush=True)))
    log_path = run_online(episodes, solvers, args.out, seeds=seeds, manifest=manifest,
                          load_offered=load, progress=report,
                          requests_for=sets.requests_for)

    frame = runlog.read(log_path)
    rows = frame.to_dict("records")
    topologies = sorted({r["topology"] for r in rows})

    blocking = {m: metrics.blocking_rate(rows, m) for m in solvers}
    avoidable = {m: metrics.avoidable_blocking(rows, m) for m in solvers}
    best = min(blocking, key=blocking.get)

    print(f"\nlog         : {log_path}")
    print(f"\n{'method':<22}{'blocking':>10}{'vs best':>10}{'avoidable':>12}")
    print("-" * 54)
    for method, value in sorted(blocking.items(), key=lambda kv: kv[1]):
        delta = "best" if method == best else f"{(value / blocking[best] - 1):+.1%}"
        print(f"{method:<22}{value:>10.4f}{delta:>10}{avoidable[method]:>12.4f}")
    print("\nblocking: share of all offered requests not admitted (common denominator).")
    print("avoidable: among those the oracle called feasible on arrival -- a diagnostic;"
          "\n           its denominator is method-dependent, so do not rank on it.")

    out = {"blocking": blocking, "avoidable_blocking": avoidable,
           "best_baseline": best, "load": load, "paired": {}}

    print(f"\nPaired against the best baseline ({best}), common random numbers:")
    for method in solvers:
        if method == best:
            continue
        groups, base_groups = _paired_groups(rows, method, best)
        if not groups:
            print(f"  {method:<22} no paired requests in common -- skipped")
            continue
        interval = stats.paired_difference(
            groups, base_groups,
            resamples=int(cfg.get_path("eval.bootstrap_resamples", 10000)),
            level=float(cfg.get_path("eval.confidence", 0.95)))
        flat_a = [v for g in groups for v in g]
        flat_b = [v for g in base_groups for v in g]
        test = stats.mcnemar([v > 0.5 for v in flat_a], [v > 0.5 for v in flat_b])
        out["paired"][method] = {
            "admission_delta": interval.point, "low": interval.low,
            "high": interval.high, "excludes_zero": interval.excludes_zero,
            "mcnemar_p": test.p_value, "mcnemar_b": test.b, "mcnemar_c": test.c,
        }
        verdict = "SIGNIFICANT" if interval.excludes_zero else "not significant"
        print(f"  {method:<22} admission {interval}  {verdict}")
        print(f"  {'':<22} McNemar {test}")

    if out["paired"]:
        holm = stats.holm({m: v["mcnemar_p"] for m, v in out["paired"].items()},
                          alpha=1.0 - float(cfg.get_path("eval.confidence", 0.95)))
        for method, entry in holm.items():
            out["paired"][method]["holm"] = entry
        print("\nHolm-corrected across the family:")
        for method, entry in sorted(holm.items(), key=lambda kv: kv[1]["rank"]):
            print(f"  {method:<22} p={entry['p']:.4g} <= {entry['threshold']:.4g}? "
                  f"{'reject H0' if entry['reject'] else 'retain H0'}")


    spec = cfg.get("decompose") or {}
    full, control = spec.get("full"), spec.get("control")
    reference = spec.get("baseline")
    if full in blocking and control in blocking:
        if reference not in blocking:
            reference = min((m for m in blocking if m not in (full, control)),
                            key=blocking.get, default=None)
        if reference is not None:
            total = blocking[reference] - blocking[full]
            enumeration = blocking[reference] - blocking[control]
            policy = blocking[control] - blocking[full]

            def interval(better, worse):
                g_b, g_w = _paired_groups(rows, better, worse)
                if not g_b:
                    return None
                return stats.paired_difference(
                    g_b, g_w,
                    resamples=int(cfg.get_path("eval.bootstrap_resamples", 10000)),
                    level=float(cfg.get_path("eval.confidence", 0.95)))

            ci_enum, ci_pol = interval(control, reference), interval(full, control)
            print(f"\n{'=' * 64}\nMargin decomposition at load {load}, "
                  f"against {reference}")
            decomposable, lines = decomposition_lines(
                total, enumeration, policy, full, control, reference)
            for line in lines[:5]:
                print(line)
            if ci_enum is not None:
                print(f"\n  admission gained by enumeration alone : {ci_enum}")
            if ci_pol is not None:
                print(f"  admission gained by the policy on top : {ci_pol}")
            for line in lines[5:]:
                print(line)
            out["decomposition"] = {
                "reference": reference, "full": full, "control": control,
                "total": total, "enumeration": enumeration, "policy": policy,
                "decomposable": decomposable,
                "enumeration_share": (enumeration / total) if decomposable else None,
                "policy_share": (policy / total) if decomposable else None,
                "enumeration_ci": (None if ci_enum is None else
                                   [ci_enum.low, ci_enum.high]),
                "policy_ci": (None if ci_pol is None else [ci_pol.low, ci_pol.high]),
            }

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
