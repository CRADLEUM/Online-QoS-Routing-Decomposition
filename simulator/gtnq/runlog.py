from __future__ import annotations

import csv
import os
from dataclasses import asdict, dataclass, fields

FIELDS = (

    "method", "seed", "split", "topology", "request_idx",

    "src", "dst", "qos_class", "d_max", "b_min", "l_max", "bandwidth",
    "arrival", "duration",

    "oracle_feasible", "oracle_delay",

    "routed", "rejected", "path", "hops",

    "path_delay", "path_bottleneck_bw", "path_loss",

    "sat_delay", "sat_bw", "sat_loss", "satisfied", "violations",

    "reject_correct", "delay_gap",

    "encoder_calls", "expanded", "route_time_ns",

    "blocked", "admitted", "load_offered",
)


@dataclass
class RequestRecord:


    method: str
    seed: int
    split: str
    topology: str
    request_idx: int
    src: int | None = None
    dst: int | None = None
    qos_class: str | None = None
    d_max: float | None = None
    b_min: float | None = None
    l_max: float | None = None
    bandwidth: float | None = None
    arrival: float | None = None
    duration: float | None = None
    oracle_feasible: bool | None = None
    oracle_delay: float | None = None
    routed: bool | None = None
    rejected: bool | None = None
    path: str | None = None
    hops: int | None = None
    path_delay: float | None = None
    path_bottleneck_bw: float | None = None
    path_loss: float | None = None
    sat_delay: bool | None = None
    sat_bw: bool | None = None
    sat_loss: bool | None = None
    satisfied: bool | None = None
    violations: str | None = None
    reject_correct: bool | None = None
    delay_gap: float | None = None
    encoder_calls: int | None = None
    expanded: int | None = None
    route_time_ns: int | None = None
    blocked: bool | None = None
    admitted: bool | None = None
    load_offered: float | None = None

    def as_row(self) -> dict:
        return asdict(self)


class RequestLog:


    def __init__(self, directory: str, filename: str = "requests",
                 prefer_parquet: bool = True, flush_every: int = 2000):
        self.directory = directory
        self.filename = filename
        self.flush_every = int(flush_every)
        self._rows: list[dict] = []
        self._csv_handle = None
        self._csv_writer = None
        os.makedirs(directory, exist_ok=True)
        self.parquet = False
        if prefer_parquet:
            try:
                import pyarrow
                self.parquet = True
            except ImportError:
                self.parquet = False
        self.path = os.path.join(
            directory, f"{filename}.parquet" if self.parquet else f"{filename}.csv"
        )

    def __enter__(self) -> "RequestLog":
        if not self.parquet:
            self._csv_handle = open(self.path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(self._csv_handle, fieldnames=list(FIELDS),
                                              extrasaction="ignore")
            self._csv_writer.writeheader()
        return self

    def append(self, record: RequestRecord | dict) -> None:
        row = record.as_row() if isinstance(record, RequestRecord) else dict(record)
        self._rows.append(row)
        if len(self._rows) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self._rows:
            return
        if self.parquet:
            return
        self._csv_writer.writerows(self._rows)
        self._csv_handle.flush()
        self._rows.clear()

    def close(self) -> None:
        if self.parquet:
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pylist(
                self._rows, schema=None) if self._rows else pa.table(
                {k: pa.array([], type=pa.string()) for k in FIELDS})
            pq.write_table(table, self.path)
            self._rows.clear()
        else:
            self.flush()
            if self._csv_handle:
                self._csv_handle.close()

    def __exit__(self, *exc) -> None:
        self.close()


def read(path: str):

    import pandas as pd
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def record_from(request, decision, evaluation, oracle, *, method: str, seed: int,
                split: str, topology: str, route_time_ns: int | None = None,
                **extra) -> RequestRecord:

    routed = decision is not None and decision.path is not None
    satisfied = bool(evaluation.satisfied) if evaluation is not None else False
    feasible = bool(oracle.feasible) if oracle is not None else None

    reject_correct = None
    if decision is not None and decision.rejected and feasible is not None:
        reject_correct = not feasible

    delay_gap = None
    if (satisfied and evaluation is not None and oracle is not None
            and oracle.delay is not None and oracle.delay > 0):
        delay_gap = evaluation.delay / oracle.delay - 1.0

    return RequestRecord(
        method=method, seed=seed, split=split, topology=topology,
        request_idx=request.idx, src=request.src, dst=request.dst,
        qos_class=request.qos.name, d_max=request.d_max, b_min=request.b_min,
        l_max=request.l_max, bandwidth=request.bandwidth, arrival=request.arrival,
        duration=(None if request.duration == float("inf") else request.duration),
        oracle_feasible=feasible,
        oracle_delay=(oracle.delay if oracle is not None else None),
        routed=routed, rejected=bool(decision.rejected) if decision else None,
        path=("-".join(map(str, decision.path)) if routed else None),
        hops=(evaluation.hops if evaluation is not None else None),
        path_delay=(evaluation.delay if evaluation is not None else None),
        path_bottleneck_bw=(evaluation.bottleneck_bw if evaluation is not None else None),
        path_loss=(evaluation.loss if evaluation is not None else None),
        sat_delay=(evaluation.feasible_delay if evaluation is not None else None),
        sat_bw=(evaluation.feasible_bw if evaluation is not None else None),
        sat_loss=(evaluation.feasible_loss if evaluation is not None else None),
        satisfied=satisfied,
        violations=("|".join(evaluation.violations) if evaluation is not None else None),
        reject_correct=reject_correct, delay_gap=delay_gap,
        encoder_calls=(decision.encoder_calls if decision else None),
        expanded=(decision.expanded if decision else None),
        route_time_ns=route_time_ns, **extra,
    )
