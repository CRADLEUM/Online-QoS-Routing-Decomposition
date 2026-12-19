from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field


def git_commit(cwd: str | None = None) -> str:

    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd or os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True, text=True, timeout=10, check=False,
        )
        if out.returncode == 0:
            head = out.stdout.strip()
            dirty = subprocess.run(
                ["git", "status", "--porcelain"], cwd=cwd, capture_output=True,
                text=True, timeout=10, check=False,
            ).stdout.strip()
            return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return "unversioned"


def package_versions() -> dict[str, str]:
    names = ("numpy", "scipy", "pandas", "torch", "networkx", "yaml", "pyarrow")
    out: dict[str, str] = {"python": platform.python_version()}
    for name in names:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name] = "absent"
    return out


@dataclass
class RunManifest:


    experiment: str
    config_hash: str
    config: dict
    seeds: dict[str, int] = field(default_factory=dict)
    git_commit: str = field(default_factory=git_commit)
    versions: dict[str, str] = field(default_factory=package_versions)
    host: str = field(default_factory=platform.node)
    cpu: str = field(default_factory=platform.processor)
    argv: list[str] = field(default_factory=lambda: list(sys.argv))
    started_utc: str = field(
        default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    finished_utc: str | None = None
    notes: dict = field(default_factory=dict)

    def write(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "manifest.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2, sort_keys=True, default=str)
        return path

    def finish(self, directory: str, **notes) -> str:
        self.finished_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.notes.update(notes)
        return self.write(directory)
