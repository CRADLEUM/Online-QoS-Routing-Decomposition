from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..graph import SparseGraph
from ..qos import Request


@dataclass
class Decision:


    path: list[int] | None
    rejected: bool = False
    encoder_calls: int = 0
    expanded: int = 0
    note: str = ""


@runtime_checkable
class Solver(Protocol):
    name: str

    def route(self, graph: SparseGraph, request: Request, adj=None) -> Decision:

        ...

    def reset(self, graph: SparseGraph) -> None:
        pass


REGISTRY: dict[str, type] = {}


def register(cls=None, *, name: str | None = None):

    def wrap(klass):
        REGISTRY[name or klass.name] = klass
        return klass
    return wrap(cls) if cls is not None else wrap


LAZY = {"gtn": "gtnq.agent.policy"}


def build(spec) -> Solver:

    if isinstance(spec, str):
        spec = {"name": spec}
    spec = dict(spec)
    name = spec.pop("name")
    if name not in REGISTRY and name in LAZY:
        try:
            __import__(LAZY[name])
        except ImportError as exc:
            raise ImportError(
                f"solver {name!r} needs an optional dependency: {exc}. "
                f"Install torch (see requirements.txt) or drop {name!r} from the "
                f"config -- the classical baselines do not need it."
            ) from exc
    if name not in REGISTRY:
        raise KeyError(f"unknown solver {name!r}; have "
                       f"{sorted(set(REGISTRY) | set(LAZY))}")
    return REGISTRY[name](**spec)
