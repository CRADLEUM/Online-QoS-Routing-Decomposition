import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "eval")
for L in ["0.3", "0.6", "1", "1.5", "2"]:
    df = pd.read_parquet(os.path.join(ROOT, f"load_{L}", "requests.parquet"),
                         columns=["method", "seed", "satisfied"])
    b = 1 - df.groupby(["method", "seed"]).satisfied.mean().unstack(0)
    t = b["gtn_treatment"]
    print(f"load {L}: treatment beats yen_filter on {(b['yen_filter'] > t).sum()}/{len(b)} seeds, "
          f"beats min_sum_util on {(b['min_sum_util'] > t).sum()}/{len(b)} seeds")
    if L == "0.6":
        print(b.round(4).to_string())
