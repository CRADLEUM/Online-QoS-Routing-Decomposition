from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Summary:


    method: str
    n: int
    feasible: int
    satisfied: int
    routed: int
    rejected: int
    reject_correct: int
    reject_wrong: int
    violated_installs: int
    mean_delay_gap: float | None
    median_route_time_ns: float | None

    @property
    def f_over_n(self) -> float:
        return self.feasible / self.n if self.n else 0.0

    @property
    def s_over_f(self) -> float:
        return self.satisfied / self.feasible if self.feasible else 0.0

    @property
    def s_over_n(self) -> float:
        return self.satisfied / self.n if self.n else 0.0

    @property
    def reject_precision(self) -> float:
        total = self.reject_correct + self.reject_wrong
        return self.reject_correct / total if total else 0.0

    def as_dict(self) -> dict:
        return {
            "method": self.method, "n": self.n, "feasible": self.feasible,
            "satisfied": self.satisfied, "routed": self.routed,
            "rejected": self.rejected, "F/N": round(self.f_over_n, 6),
            "S/F": round(self.s_over_f, 6), "S/N": round(self.s_over_n, 6),
            "reject_precision": round(self.reject_precision, 6),
            "violated_installs": self.violated_installs,
            "mean_delay_gap": (None if self.mean_delay_gap is None
                               else round(self.mean_delay_gap, 6)),
            "median_route_time_ns": self.median_route_time_ns,
        }


def _truthy(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def summarise(rows, method: str | None = None) -> Summary:

    rows = [r for r in rows if method is None or r.get("method") == method]
    if not rows:
        return Summary(method or "?", 0, 0, 0, 0, 0, 0, 0, 0, None, None)

    gaps = [float(r["delay_gap"]) for r in rows
            if r.get("delay_gap") not in (None, "", "nan")]
    times = sorted(int(r["route_time_ns"]) for r in rows
                   if r.get("route_time_ns") not in (None, "", "nan"))
    satisfied = sum(_truthy(r.get("satisfied")) for r in rows)
    routed = sum(_truthy(r.get("routed")) for r in rows)

    return Summary(
        method=method or rows[0].get("method", "?"),
        n=len(rows),
        feasible=sum(_truthy(r.get("oracle_feasible")) for r in rows),
        satisfied=satisfied,
        routed=routed,
        rejected=sum(_truthy(r.get("rejected")) for r in rows),
        reject_correct=sum(_truthy(r.get("rejected")) and _truthy(r.get("reject_correct"))
                           for r in rows),
        reject_wrong=sum(_truthy(r.get("rejected"))
                         and not _truthy(r.get("reject_correct")) for r in rows),

        violated_installs=sum(_truthy(r.get("routed")) and not _truthy(r.get("satisfied"))
                              for r in rows),
        mean_delay_gap=(sum(gaps) / len(gaps) if gaps else None),
        median_route_time_ns=(times[len(times) // 2] if times else None),
    )


def by_method(rows) -> dict[str, Summary]:
    rows = list(rows)
    methods = sorted({r.get("method") for r in rows if r.get("method")})
    return {m: summarise(rows, m) for m in methods}


def blocking_rate(rows, method: str | None = None,
                  only_feasible: bool = False) -> float:

    rows = [r for r in rows if method is None or r.get("method") == method]
    if only_feasible:
        rows = [r for r in rows if _truthy(r.get("oracle_feasible"))]
    if not rows:
        return 0.0
    return sum(not _truthy(r.get("admitted") if r.get("admitted") is not None
                           else r.get("satisfied")) for r in rows) / len(rows)


def avoidable_blocking(rows, method: str | None = None) -> float:

    return blocking_rate(rows, method, only_feasible=True)


def comparison_table(rows) -> list[dict]:

    table = [s.as_dict() for s in by_method(rows).values()]
    table.sort(key=lambda r: r["S/F"], reverse=True)
    return table
