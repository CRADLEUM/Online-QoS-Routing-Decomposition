import argparse
import json
import os
import re
import sys
from multiprocessing import get_context
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
SIM = Path(__file__).resolve().parents[1]
ROOT = SIM.parent
sys.path.insert(0, str(SIM))
NSFNET = ROOT / "runs/causal_control"
SYNTHETIC = ROOT / "runs/lofo"
ARMS = {
    "control": (5, None), "treatment": (10, None), "noshape": (5, None),
    "trainba": (10, "[{kind: barabasi_albert, n: 50, m: 2, name: lofo_ba50v}]"),
    "trainwax": (10, "[{kind: waxman, n: 50, beta: 0.16, name: lofo_wax50v}]")}


def files(arm, seed):
    if ARMS[arm][1]:
        log = (SYNTHETIC / arm / f"s{seed}.log").read_text()
        return SYNTHETIC / arm / f"s{seed}/best.pt", [(int(e), float(b)) for e, b in re.findall(r"ep\s+(\d+)\s.*blocking=([\d.]+)", log)]
    folder = NSFNET / arm / f"seed{seed}"
    return folder / "best.pt", [(h["episode"], round(h["blocking"], 4)) for h in json.loads((folder / "history.json").read_text())["history"]]


def validate(job):
    arm, seed = job
    import torch
    torch.set_num_threads(1)
    from gtnq import config
    from gtnq.agent.policy import GTNAgent
    from gtnq.agent.train import TrainConfig, Trainer
    from gtnq.datasets import FrozenSets
    cfg = config.load(str(SIM / "configs/agent.yaml"), [f"data.splits.val={ARMS[arm][1]}"] if ARMS[arm][1] else [])
    episodes = []
    for load in cfg.get_path("train.loads"):
        for e in FrozenSets({**cfg["data"], "poisson_load": float(load)}).split("val"):
            e.graph.name = f"{e.graph.name}@L{float(load):g}"
            episodes.append(e)
    path, log = files(arm, seed)
    agent = GTNAgent()
    agent.load(str(path))
    settings = {k: v for k, v in dict(cfg.get_path("train")).items() if k in TrainConfig.__dataclass_fields__}
    trainer = Trainer(agent.cfg, TrainConfig(**settings), episodes, episodes)
    trainer.online.load_state_dict(agent.net.state_dict())
    return arm, seed, round(trainer.validate()["blocking"], 4), log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(arm, seed) for arm, (n, _) in ARMS.items() for seed in range(n)]
    count = {"same": 0, "lower than the log": 0, "HIGHER THAN THE LOG": 0}
    with get_context("spawn").Pool(a.workers) as pool:
        for arm, seed, now, log in pool.imap(validate, jobs):
            best = min(b for _, b in log)
            word = "same" if now == best else "lower than the log" if now < best else "HIGHER THAN THE LOG"
            count[word] += 1
            print(f"{arm:9s} seed {seed}: {now:.4f} now, {best:.4f} lowest in the log, which ends at episode {log[-1][0]}: {word}")
    print("; ".join(f"{k}: {v}" for k, v in count.items()))
    sys.exit(bool(count["HIGHER THAN THE LOG"]))
