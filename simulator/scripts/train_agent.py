from __future__ import annotations

import argparse
import json
import os

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from gtnq import config as config_mod
from gtnq import timing
from gtnq.datasets import FrozenSets, seed as derive_seed
from gtnq.provenance import RunManifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/agent.yaml")
    ap.add_argument("--out", default="runs/train")
    ap.add_argument("--seeds", type=int, default=1,
                    help="number of training seeds; E9 asks for at least 10")
    ap.add_argument("--seed-index", type=int, default=0, metavar="K",
                    help="index of the FIRST training seed (default 0). Seeds are "
                         "derived from data.seed, so running ten processes with "
                         "--seeds 1 --seed-index 0..9 gives exactly the same ten "
                         "models as one process with --seeds 10, but in parallel. "
                         "Without this every parallel process would train the "
                         "identical model and the 'ten seeds' would be one seed.")
    ap.add_argument("--set", action="append", default=[], metavar="key.sub=value")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = config_mod.load(args.config, args.set)
    timing.pin_threads(int(cfg.get_path("timing.torch_threads", 1)))


    from gtnq.agent.encoder import EncoderConfig
    from gtnq.agent.policy import PolicyConfig, QNetwork, parameter_count
    from gtnq.agent.train import TrainConfig, Trainer


    loads = cfg.get_path("train.loads") or [cfg.get_path("data.poisson_load")]
    loads = [float(x) for x in loads]
    sets_by_load, train_eps, val_eps = {}, [], []
    for load in loads:
        data = dict(cfg["data"])
        data["poisson_load"] = load
        fs = FrozenSets(data)
        sets_by_load[load] = fs
        for split, bucket in (("train", train_eps), ("val", val_eps)):
            for ep in fs.split(split):
                if len(loads) > 1:
                    ep.graph.name = f"{ep.graph.name}@L{load:g}"
                bucket.append(ep)
    sets = sets_by_load[loads[0]]
    class_names = tuple(c["name"] for c in cfg.get_path("data.classes"))

    enc_block = dict(cfg.get_path("policy.encoder") or {})
    pol_block = {k: v for k, v in (cfg.get_path("policy") or {}).items()
                 if k != "encoder"}
    encoder_cfg = EncoderConfig(**{k: v for k, v in enc_block.items()
                                   if k in EncoderConfig.__dataclass_fields__})
    policy_cfg = PolicyConfig(encoder=encoder_cfg, classes=class_names,
                              **{k: v for k, v in pol_block.items()
                                 if k in PolicyConfig.__dataclass_fields__})

    train_block = dict(cfg.get_path("train") or {})
    base_seed = int(cfg.get_path("data.seed", 0))

    print(f"config hash : {cfg.hash}")
    print(f"parameters  : {parameter_count(QNetwork(policy_cfg))} "
          f"(independent of |V| and |E|)")
    print(f"loads       : {loads}")
    print(f"train       : {[e.key for e in train_eps]}")
    print(f"validate    : {[e.key for e in val_eps]}")
    print(f"ablations   : edge_bias={encoder_cfg.use_edge_bias} "
          f"global_attn={encoder_cfg.use_global_attention} "
          f"kind={encoder_cfg.attention_kind} "
          f"residual={policy_cfg.use_residual} reject={policy_cfg.use_reject} "
          f"encoder={policy_cfg.use_graph_encoder}")

    summary = []
    for offset in range(args.seeds):
        i = args.seed_index + offset
        seed = derive_seed(base_seed, "train", i) % (2 ** 31)
        out_dir = os.path.join(args.out, f"seed{i}") if args.seeds > 1 else args.out
        train_cfg = TrainConfig(**{k: v for k, v in train_block.items()
                                   if k in TrainConfig.__dataclass_fields__})
        train_cfg.seed = seed

        manifest = RunManifest(experiment=cfg.get("experiment", "agent_train"),
                               config_hash=cfg.hash, config=cfg.to_dict(),
                               seeds={"base": base_seed, "train": seed})
        os.makedirs(out_dir, exist_ok=True)
        manifest.write(out_dir)
        sets.write(out_dir)

        print(f"\n=== seed {i} ({seed}) -> {out_dir} ===")
        trainer = Trainer(policy_cfg, train_cfg, train_eps, val_eps)
        report = None if args.quiet else (lambda m: print(f"  {m}", flush=True))
        best_path = trainer.run(out_dir, progress=report)

        final = trainer.history[-1] if trainer.history else {}
        manifest.finish(out_dir, best_checkpoint=best_path, final=final)
        summary.append({"seed_index": i, "seed": seed, "checkpoint": best_path,
                        **{k: final.get(k) for k in ("S/F", "blocking", "episode")}})

    with open(os.path.join(args.out, "seeds.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote {os.path.join(args.out, 'seeds.json')}")
    print("\nEvaluate with:  --set \"solvers=[{name: gtn, checkpoint: "
          f"{summary[0]['checkpoint']}}}]\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
