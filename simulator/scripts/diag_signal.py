from __future__ import annotations
import argparse, os, sys, json

SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SIM)

import numpy as np
import torch
from scipy import stats as sps

from gtnq import config as config_mod, oracle as oracle_mod
from gtnq.datasets import FrozenSets
from gtnq.qos import evaluate_path
from gtnq.runner import seeds_for
from gtnq.agent.policy import GTNAgent
from gtnq.agent.train import TrainConfig, reward_for
from gtnq.agent.features import build_tensors, candidate_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(SIM, "configs/e4_online.yaml"))
    ap.add_argument("--agent-config", default=os.path.join(SIM, "configs/agent.yaml"))
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--topology", default="usnet")
    ap.add_argument("--load", type=float, default=0.6)
    ap.add_argument("--requests", type=int, default=600)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = config_mod.load(args.config, [
        f"data.poisson_load={args.load}",
        f"data.requests_per_topology={args.requests}"])
    acfg = config_mod.load(args.agent_config)
    tcfg = TrainConfig(**{k: v for k, v in dict(acfg["train"]).items()
                          if k in TrainConfig.__dataclass_fields__})

    sets = FrozenSets(cfg["data"])
    episode = [e for e in sets.split(args.split) if args.topology in e.graph.name][0]
    seeds = seeds_for(cfg, len(args.checkpoints))

    print(f"topology   : {episode.graph.name}")
    print(f"load       : {args.load} req/s, {args.requests} requests per model")
    print(f"models     : {len(args.checkpoints)} trained checkpoints")
    print(f"reward cfg : class_weight={dict(tcfg.class_weight)} "
          f"delay_shaping={tcfg.delay_shaping} gamma={tcfg.gamma}\n")

    rew_within, rew_across, rew_argmin0 = [], [], []
    q_within, q_across, q_mean, q_rho, q_choice0 = [], [], [], [], []
    q_reject_taken = []
    per_model = []

    for mi, ckpt in enumerate(args.checkpoints):
        agent = GTNAgent(checkpoint=ckpt, candidates=int(acfg["policy"]["candidates"]),
                         device="cpu")
        agent.epsilon = 0.0
        trace = sorted(sets.requests_for(episode, mi), key=lambda r: r.arrival)
        graph = episode.graph.copy()
        graph.reset_reservations()
        holding = []
        m_rw, m_ra, m_a0 = [], [], []
        m_qw, m_qm, m_rho, m_c0, m_rej = [], [], [], [], 0
        n_dec = 0

        for request in trace:
            now = request.arrival
            keep = []
            for rel, rows, amt in holding:
                if rel <= now:
                    graph.release(rows, amt)
                else:
                    keep.append((rel, rows, amt))
            holding = keep
            adj = graph.adjacency()

            paths = agent.candidate_paths(graph, request, adj)
            if len(paths) < 2:
                continue
            n_dec += 1


            rewards = np.array([reward_for(request, p, graph, tcfg, True)
                                for p in paths], dtype=float)
            m_rw.append(float(rewards.max() - rewards.min()))
            m_ra.append(float(rewards.mean()))
            m_a0.append(float(int(np.argmax(rewards)) == 0))


            with torch.no_grad():
                tensors = build_tensors(graph, request, agent.cfg.class_index,
                                        adj=adj, device=agent.device)
                rows_f, res_f = [], []
                for p in paths:
                    r, res = candidate_features(graph, request, p, device=agent.device)
                    rows_f.append(r)
                    res_f.append(res)
                scores = agent.net.score_candidates(tensors, rows_f, res_f)
            q = scores.detach().cpu().numpy().astype(float)
            q_path = q[:len(paths)]
            if len(q) > len(paths):
                if int(np.argmax(q)) == len(paths):
                    m_rej += 1
            m_qw.append(float(q_path.max() - q_path.min()))
            m_qm.append(float(q_path.mean()))
            if len(q_path) > 2:
                rho = sps.spearmanr(np.arange(len(q_path)), q_path).statistic
                if np.isfinite(rho):
                    m_rho.append(float(rho))
            m_c0.append(float(int(np.argmax(q_path)) == 0))


            dec = agent.route(graph, request, adj)
            if dec.path is not None:
                ev = evaluate_path(graph, dec.path, request)
                if ev.satisfied and request.bandwidth > 0:
                    graph.reserve(ev.rows, request.bandwidth)
                    holding.append((now + request.duration, ev.rows, request.bandwidth))

        rew_within += m_rw; rew_across += m_ra; rew_argmin0 += m_a0
        q_within += m_qw; q_mean += m_qm; q_rho += m_rho; q_choice0 += m_c0
        q_reject_taken.append(m_rej / max(n_dec, 1))
        per_model.append({
            "checkpoint": ckpt, "decisions": n_dec,
            "reward_within_mean": float(np.mean(m_rw)),
            "q_within_mean": float(np.mean(m_qw)),
            "q_across_sd": float(np.std(m_qm, ddof=1)),
            "spearman_q_vs_index": float(np.mean(m_rho)) if m_rho else float("nan"),
            "share_choose_index0": float(np.mean(m_c0)),
        })

    w = np.array(rew_within); a = np.array(rew_across)
    print("=" * 72)
    print("1.  THE REWARD  (equation 12), over "
          f"{len(w)} multi-candidate decisions")
    print("-" * 72)
    print(f"  within-request reward spread  max-min : mean {w.mean():.5f}  "
          f"median {np.median(w):.5f}  max {w.max():.5f}")
    print(f"  across-request reward spread  sd      : {a.std(ddof=1):.5f}  "
          f"(range {a.min():.3f} .. {a.max():.3f})")
    print(f"  ratio within / across                 : "
          f"{w.mean() / max(a.std(ddof=1), 1e-12):.4f}")
    print(f"  share of decisions where the HIGHEST-reward candidate is Yen's "
          f"index 0 : {np.mean(rew_argmin0):.4f}")
    tail = tcfg.default_class_weight / (1.0 - tcfg.gamma)
    print(f"  size of the discounted return the TD target bootstraps "
          f"(~w/(1-gamma)) : {tail:.2f}")
    print(f"  within-request signal as a share of that return           : "
          f"{w.mean() / tail * 100:.3f}%")

    qw = np.array(q_within); qm = np.array(q_mean)
    print()
    print("=" * 72)
    print("2.  THE TRAINED Q VALUES")
    print("-" * 72)
    print(f"  within-request Q spread  max-min : mean {qw.mean():.5f}  "
          f"median {np.median(qw):.5f}")
    print(f"  across-request Q spread  sd of per-request mean Q : {qm.std(ddof=1):.5f}")
    print(f"  ratio within / across            : "
          f"{qw.mean() / max(qm.std(ddof=1), 1e-12):.4f}")
    print(f"  Spearman(candidate index, Q), mean over decisions  : "
          f"{np.mean(q_rho):+.4f}   (-1 = exactly Yen's order)")
    print(f"  share of decisions whose argmax IS Yen's index 0   : "
          f"{np.mean(q_choice0):.4f}")
    print(f"  share of decisions taking the reject action        : "
          f"{np.mean(q_reject_taken):.4f}")
    print()
    print(f"{'model':<6}{'dec':>6}{'rew spread':>12}{'Q spread':>11}"
          f"{'Q across sd':>13}{'rho(idx,Q)':>12}{'argmax=0':>10}")
    for i, r in enumerate(per_model):
        print(f"s{i:<5}{r['decisions']:>6}{r['reward_within_mean']:>12.5f}"
              f"{r['q_within_mean']:>11.5f}{r['q_across_sd']:>13.5f}"
              f"{r['spearman_q_vs_index']:>12.4f}{r['share_choose_index0']:>10.4f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"per_model": per_model,
                       "reward_within_mean": float(w.mean()),
                       "reward_across_sd": float(a.std(ddof=1)),
                       "q_within_mean": float(qw.mean()),
                       "q_across_sd": float(qm.std(ddof=1)),
                       "spearman_q_vs_index": float(np.mean(q_rho)),
                       "share_argmax_index0": float(np.mean(q_choice0))}, fh, indent=2)


if __name__ == "__main__":
    main()
