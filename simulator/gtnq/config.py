from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Mapping


class Config(dict):


    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node: Any = self
        for part in parts[:-1]:
            node = node.setdefault(part, Config())
        node[parts[-1]] = value

    @property
    def hash(self) -> str:

        blob = json.dumps(_plain(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return _plain(self)


def _plain(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def _wrap(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def _coerce(text: str) -> Any:

    import yaml

    if text.strip().lower() in ("none", "null", "~", ""):
        return None
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        return text
    return text if value is None else value


def load(path: str | os.PathLike, overrides: list[str] | None = None) -> Config:

    import yaml

    path = os.fspath(path)
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    parent = raw.pop("base", None)
    if parent:
        base_path = os.path.join(os.path.dirname(path), parent)
        merged = _plain(load(base_path))
        raw = _deep_merge(merged, raw)

    cfg = _wrap(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        key, value = item.split("=", 1)
        cfg.set_path(key.strip(), _coerce(value))
    return cfg


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], dict(v))
        else:
            out[k] = v
    return out
