from __future__ import annotations

import os
from typing import Iterable

from . import oracle as oracle_mod
from .datasets import Episode, seed as derive_seed
from .graph import SparseGraph
from .provenance import RunManifest
from .qos import Request, evaluate_path
from .runlog import RequestLog, record_from
from .solvers.base import Decision, Solver
from .timing import Stopwatch, warm_up


def _reset(solver: Solver, graph: SparseGraph) -> None:
    hook = getattr(solver, "reset", None)
    if callable(hook):
        hook(graph)


def _set_replica(solver: Solver, replica: int) -> None:

    hook = getattr(solver, "set_replica", None)
    if callable(hook):
        hook(replica)


def _safe_eval(graph: SparseGraph, decision: Decision, request: Request):

    if decision is None or decision.path is None:
        return None, None
    try:
        return evaluate_path(graph, decision.path, request), None
    except ValueError as exc:
        return None, str(exc)


def run_oneshot(episodes: Iterable[Episode], solvers: dict[str, Solver], out_dir: str,
                seeds: Iterable[int] = (0,), manifest: RunManifest | None = None,
                warmup_rounds: int = 20, progress=None, requests_for=None) -> str:

    os.makedirs(out_dir, exist_ok=True)
    if manifest is not None:
        manifest.write(out_dir)
    if requests_for is None:
        def requests_for(episode, replica):
            return episode.requests

    with RequestLog(out_dir) as log:
        for episode in episodes:
            graph = episode.graph
            graph.reset_reservations()
            adj = graph.adjacency()

            for replica, seed in enumerate(seeds):
                requests = requests_for(episode, replica)
                table = oracle_mod.feasibility_table(graph, requests)
                for name, solver in solvers.items():
                    _set_replica(solver, replica)
                    _reset(solver, graph)
                    if requests:
                        first = requests[0]
                        warm_up(lambda: solver.route(graph, first, adj), warmup_rounds)

                    for request in requests:
                        with Stopwatch() as watch:
                            decision = solver.route(graph, request, adj)
                        evaluation, error = _safe_eval(graph, decision, request)
                        row = record_from(
                            request, decision, evaluation, table[request.idx],
                            method=name, seed=seed, split=episode.split,
                            topology=graph.name, route_time_ns=watch.elapsed_ns,
                        )
                        if error:
                            row.violations = f"ERROR:{error}"
                        log.append(row)
                    if progress:
                        progress(f"{episode.key} seed={seed} {name}")
    if manifest is not None:
        manifest.finish(out_dir, log=log.path)
    return log.path


def run_online(episodes: Iterable[Episode], solvers: dict[str, Solver], out_dir: str,
               seeds: Iterable[int] = (0,), manifest: RunManifest | None = None,
               load_offered: float | None = None, progress=None,
               requests_for=None) -> str:

    os.makedirs(out_dir, exist_ok=True)
    if manifest is not None:
        manifest.write(out_dir)
    if requests_for is None:
        def requests_for(episode, replica):
            return episode.requests

    with RequestLog(out_dir) as log:
        for episode in episodes:
            for replica, seed in enumerate(seeds):
                trace = sorted(requests_for(episode, replica),
                               key=lambda r: r.arrival)
                for name, solver in solvers.items():
                    graph = episode.graph.copy()
                    graph.reset_reservations()
                    _set_replica(solver, replica)
                    _reset(solver, graph)

                    holding: list[tuple[float, list[int], float]] = []

                    for request in trace:
                        now = request.arrival
                        still = []
                        for release_at, rows, amount in holding:
                            if release_at <= now:
                                graph.release(rows, amount)
                            else:
                                still.append((release_at, rows, amount))
                        holding = still

                        adj = graph.adjacency()
                        verdict = oracle_mod.solve_request(graph, request, adj=adj)

                        with Stopwatch() as watch:
                            decision = solver.route(graph, request, adj)
                        evaluation, error = _safe_eval(graph, decision, request)

                        admitted = bool(evaluation is not None and evaluation.satisfied)
                        if admitted and request.bandwidth > 0:
                            graph.reserve(evaluation.rows, request.bandwidth)
                            holding.append((now + request.duration, evaluation.rows,
                                            request.bandwidth))

                        row = record_from(
                            request, decision, evaluation, verdict,
                            method=name, seed=seed, split=episode.split,
                            topology=graph.name, route_time_ns=watch.elapsed_ns,
                            admitted=admitted,
                            blocked=bool(verdict.feasible and not admitted),
                            load_offered=load_offered,
                        )
                        if error:
                            row.violations = f"ERROR:{error}"
                        log.append(row)
                    if progress:
                        progress(f"{episode.key} seed={seed} {name} (online)")
    if manifest is not None:
        manifest.finish(out_dir, log=log.path)
    return log.path


def seeds_for(config, count: int | None = None) -> list[int]:

    base = int(config.get_path("data.seed", 0))
    n = int(count if count is not None else config.get_path("eval.seeds", 10))
    return [derive_seed(base, "run", i) % (2 ** 31) for i in range(n)]
