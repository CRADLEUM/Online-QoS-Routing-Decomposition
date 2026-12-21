import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(os.path.dirname(os.path.dirname(HERE)), "simulator")
sys.path.insert(0, SIM)
from gtnq import config as config_mod
from gtnq.runner import seeds_for

cfg = config_mod.load(os.path.join(SIM, "configs/e4_online.yaml"), [])
order = list(seeds_for(cfg))[:5]
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "eval_ablation")
for L in ["0.3", "0.6", "1", "1.5", "2"]:
    df = pd.read_parquet(os.path.join(ROOT, f"load_{L}", "requests.parquet"),
                         columns=["method", "seed", "satisfied"])
    b = (1 - df.groupby(["method", "seed"]).satisfied.mean().unstack(0)).loc[order]
    b.index = [f"eval seed {k}" for k in range(5)]
    n = b["gtn_noshape"]
    print(f"load {L}: noshape beats yen_filter on {(b['yen_filter'] > n).sum()}/5, "
          f"beats treatment on {(b['gtn_treatment'] > n).sum()}/5, beats rule on {(b['min_sum_util'] > n).sum()}/5")
    print(b[["yen_filter", "min_sum_util", "gtn_treatment", "gtn_control", "gtn_noshape"]].round(4).to_string())
