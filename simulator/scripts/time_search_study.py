import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse, gc, json, platform, sys, time
from pathlib import Path
SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM / "scripts")]
import numpy as np
from run_search_study import make
from gtnq.graph import SparseGraph
from gtnq.qos import QoSClass, Request, evaluate_path
from gtnq.solvers.online import CongestionAwareCandidates

STATES = SIM.parent / "runs/timing_states"
CASES = ["usnet_load_0.6", "wax200", "ba200", "ba500", "wax500", "cogentco", "kdl"]
METHODS = ["pruned", "first", "rule_8_8", "rule_32_8", "rule_32_32", "rule_64_64", "rule_128_128", "plain", "two_step",
           "exact_delay", "exact_inv", "gtn_treatment", "gtn_ba", "rule_plain"]


def read(folder, case):
    with np.load(folder / "graph.npz") as z:
        g = SparseGraph(int(z["n"]), z["edge_index"], z["edge_attr"], z["link_id"], case)
    q = json.loads((folder / "request_provenance.json").read_text())["request"]
    return g, Request(**{**q, "qos": QoSClass(**q["qos"])})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--cpu", type=int, required=True)
    a = ap.parse_args()
    os.sched_setaffinity(0, {a.cpu})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter_ns
    for case in CASES:
        for s in range(10):
            dst = out / f"{case}__{s}.json"
            if dst.exists():
                continue
            load0 = os.getloadavg()[0]
            solvers = {m: CongestionAwareCandidates(k=32, candidates=8) if m == "rule_plain" else make(m, s) for m in METHODS}
            folders = sorted((STATES / case / f"seed{s}").glob("state*"))
            assert len(folders) == 10
            g, r = read(folders[0], case); adj = g.adjacency()
            for m, x in solvers.items():
                if hasattr(x, "reset"):
                    x.reset(g)
                for _ in range(10):
                    x.route(g, r, adj)
            rows = []
            for i, folder in enumerate(folders):
                g, r = read(folder, case); adj = g.adjacency()
                times, paths = {m: [] for m in METHODS}, {}
                for rep in range(3):
                    k = (s + i + rep) % len(METHODS)
                    for m in METHODS[k:] + METHODS[:k]:
                        gc.collect(0)
                        t = clock(); d = solvers[m].route(g, r, adj); t = clock() - t
                        times[m].append(t / 1e3)
                        if d.path is not None:
                            assert evaluate_path(g, d.path, r).satisfied
                        paths[m] = d.path
                assert paths["rule_plain"] == paths["rule_32_8"]
                rows.append(dict(state=folder.name, us=times, found={m: p is not None for m, p in paths.items()}))
            dst.write_text(json.dumps(dict(case=case, stream=s, load_before=load0, load_after=os.getloadavg()[0], rows=rows)) + "\n")
        print(time.strftime("%H:%M:%S"), case, flush=True)
    (out / "machine.json").write_text(json.dumps(dict(cpu=platform.processor(), python=platform.python_version(),
                                                      numpy=np.__version__, logical_cpu=a.cpu, threads=1), indent=1) + "\n")
