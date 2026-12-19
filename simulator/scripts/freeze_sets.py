from __future__ import annotations

import argparse
import json

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from gtnq import config as config_mod
from gtnq.datasets import FrozenSets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out", default="runs/frozen")
    ap.add_argument("--set", action="append", default=[], metavar="key.sub=value")
    args = ap.parse_args()

    cfg = config_mod.load(args.config, args.set)
    sets = FrozenSets(cfg["data"])
    path = sets.write(args.out)
    summary = sets.describe()

    print(f"config hash : {cfg.hash}")
    print(f"written     : {path}\n")
    for split, entries in sorted(summary["splits"].items()):
        print(f"[{split}]")
        for e in entries:
            print(f"  {e['name']:<14} family={e['family']:<16} "
                  f"n={e['nodes']:<5} links={e['links']:<5} "
                  f"deg={e['mean_degree']:<5} reqs={e['requests']:<5} "
                  f"checksum={e['request_checksum']}")
    print("\nCommit frozen_sets.json.  Any later mismatch means the sets changed.")
    print(json.dumps({"config_hash": cfg.hash}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
