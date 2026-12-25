from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
import numpy as np
import scipy
from scipy.stats import spearmanr
import torch
import yaml
import pandas as pd
try:
    import pyarrow
except ImportError:
    pyarrow = None

from gtnq import config as config_mod, oracle as oracle_mod
from gtnq.agent.features import build_tensors, candidate_features
from gtnq.agent.policy import GTNAgent
from gtnq.agent.train import TrainConfig, reward_for
from gtnq.datasets import FrozenSets
from gtnq.graph import A_BW_FREE, A_BW_CAP, ATTR_NAMES
from gtnq.qos import evaluate_path
from gtnq.runner import run_online, seeds_for
from gtnq.runlog import read as read_request_log

ARM_LABELS = {
    'control': 'reproduced_original_code_control_new_diagnostic',
    'treatment': 'bundled_retraining_new_diagnostic',
    'noshape': 'no_pressure_retraining_new_diagnostic',
}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def release_due(graph, holding, now):
    keep, released = [], []
    for item in holding:
        release_at, rows, amount, request_idx = item
        if release_at <= now:
            graph.release(rows, amount)
            released.append({'request_idx': request_idx, 'release_at': release_at,
                             'rows': rows, 'bandwidth': amount})
        else:
            keep.append(item)
    return keep, released


def distribution(values):
    a = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if not len(a):
        return {'n': 0}
    return {'n': int(len(a)), 'mean': float(a.mean()),
            'sd': float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            'min': float(a.min()), 'p05': float(np.quantile(a, .05)),
            'median': float(np.median(a)), 'p95': float(np.quantile(a, .95)),
            'max': float(a.max())}


def rank_correlation(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    value = float(spearmanr(x, y).statistic)
    return value if math.isfinite(value) else None


def request_dict(request):
    return {'idx': int(request.idx), 'src': int(request.src), 'dst': int(request.dst),
            'qos_class': request.qos.name, 'd_max': request.d_max,
            'b_min': request.b_min, 'l_max': request.l_max,
            'bandwidth': request.bandwidth, 'arrival': request.arrival,
            'duration_simulator_latent': request.duration}


@torch.no_grad()
def score_paths(agent, graph, request, paths, adj):
    if not paths:
        return []
    tensors = build_tensors(graph, request, agent.cfg.class_index,
                            adj=adj, device=agent.device)
    rows, residuals = [], []
    for path in paths:
        r, res = candidate_features(graph, request, path, device=agent.device)
        rows.append(r)
        residuals.append(res)
    q = agent.net.score_candidates(tensors, rows, residuals).cpu().numpy().astype(float)
    if not np.all(np.isfinite(q)):
        raise ValueError('Nonfinite frozen-checkpoint Q prediction')
    return q.tolist()


def add_return_proxies(records, train_cfg):
    decisions = [i for i, row in enumerate(records) if row['candidate_count'] > 0]
    gamma = float(train_cfg.gamma)
    running_return = 0.0
    for j in range(len(decisions) - 1, -1, -1):
        pos = decisions[j]
        row = records[pos]
        nxt = decisions[j + 1] if j + 1 < len(decisions) else len(records)
        aggregate = float(row['selected_immediate_reward'])
        if train_cfg.credit_blocked_arrivals:
            for k in range(pos + 1, nxt):
                aggregate += (gamma ** (k - pos)) * records[k]['blocked_arrival_credit_reward']
            discount = gamma ** (nxt - pos)
        else:
            discount = gamma
        next_q = max(records[nxt]['q_all_actions']) if nxt < len(records) else 0.0
        target_proxy = aggregate + (discount * next_q if nxt < len(records) else 0.0)
        running_return = aggregate + (discount * running_return if nxt < len(records) else 0.0)
        row['return_proxy'] = {
            'kind': 'frozen_online_self_bootstrap_not_training_Double_DQN_target',
            'next_decision_position': nxt if nxt < len(records) else None,
            'inter_decision_arrival_gap': nxt - pos,
            'aggregated_reward': aggregate, 'discount': discount,
            'next_online_greedy_q': next_q if nxt < len(records) else None,
            'online_self_bootstrap_target': target_proxy,
            'online_self_bootstrap_residual': target_proxy - row['selected_q'],
            'finite_trace_discounted_return': running_return,
            'terminal_at_evaluation_trace_end': nxt == len(records),
        }
        if row['diagnostic'] is not None:
            row['diagnostic'].update({
                'selected_q': row['selected_q'],
                'online_self_bootstrap_target': target_proxy,
                'online_self_bootstrap_residual': target_proxy - row['selected_q'],
                'finite_trace_discounted_return': running_return,
            })


def replay(agent, episode, trace, train_cfg, arm_label, replica, run_seed):
    graph = episode.graph.copy()
    graph.reset_reservations()
    empty = episode.graph.copy()
    empty.reset_reservations()
    empty_adj = empty.adjacency()
    base_reward_cfg = replace(train_cfg, pressure_shaping=0.0)
    holding, records = [], []
    for pos, request in enumerate(trace):
        holding, released = release_due(graph, holding, request.arrival)
        adj = graph.adjacency()
        residual = graph.edge_attr[:, A_BW_FREE].copy()
        verdict = oracle_mod.solve_request(graph, request, adj=adj)
        static_feasible = bool(oracle_mod.solve_request(empty, request, adj=empty_adj).feasible)
        paths = agent.candidate_paths(graph, request, adj)
        q = score_paths(agent, graph, request, paths, adj)
        evals = [evaluate_path(graph, path, request) for path in paths]
        if not all(ev.satisfied for ev in evals):
            raise AssertionError('Candidate generator returned an infeasible path')
        rewards = [reward_for(request, path, graph, train_cfg, True) for path in paths]
        base_rewards = [reward_for(request, path, graph, base_reward_cfg, True) for path in paths]
        chosen_index = int(np.argmax(q)) if q else None
        chosen_path = (paths[chosen_index] if chosen_index is not None
                       and chosen_index < len(paths) else None)
        admitted = chosen_path is not None
        chosen_reward = reward_for(request, chosen_path, graph, train_cfg, bool(verdict.feasible))
        candidates = []
        for i, (path, ev, rew, base_rew) in enumerate(zip(paths, evals, rewards, base_rewards)):
            candidates.append({'index': i, 'path': list(map(int, path)), 'edge_rows': ev.rows,
                               'delay': ev.delay, 'loss': ev.loss, 'hops': ev.hops,
                               'bottleneck_residual': ev.bottleneck_bw,
                               'sum_pressure': float(np.sum(request.bandwidth / graph.edge_attr[ev.rows, A_BW_FREE])),
                               'immediate_reward': float(rew),
                               'original_delay_only_reward': float(base_rew), 'q': float(q[i])})
        diagnostic = None
        if len(paths) >= 2:
            q_paths = q[:len(paths)]
            diagnostic = {
                'candidate_count': len(paths),
                'reward_range': float(np.ptp(rewards)),
                'reward_candidate_mean': float(np.mean(rewards)),
                'original_reward_range': float(np.ptp(base_rewards)),
                'original_reward_candidate_mean': float(np.mean(base_rewards)),
                'first_is_reward_argmax': int(np.argmax(rewards) == 0),
                'first_is_original_reward_argmax': int(np.argmax(base_rewards) == 0),
                'q_path_range': float(np.ptp(q_paths)),
                'q_path_mean': float(np.mean(q_paths)),
                'spearman_index_q': rank_correlation(np.arange(len(paths)), q_paths),
                'spearman_reward_q': rank_correlation(rewards, q_paths),
                'first_is_path_q_argmax': int(np.argmax(q_paths) == 0),
                'chosen_first': int(chosen_index == 0),
                'voluntary_reject': int(chosen_path is None),
                'uniform_first_probability': 1.0 / len(paths),
            }
        row = {
            'arm': arm_label, 'replica': replica, 'run_seed': run_seed,
            'position': pos, 'request': request_dict(request),
            'oracle_feasible': bool(verdict.feasible), 'oracle_delay': verdict.delay,
            'empty_network_feasible': static_feasible,
            'released_before_arrival': released, 'active_before_decision': len(holding),
            'residual_before': residual.tolist(), 'candidate_count': len(paths),
            'candidates': candidates, 'q_all_actions': q,
            'reject_q': q[-1] if paths and agent.cfg.use_reject else None,
            'selected_index': chosen_index, 'selected_path': chosen_path,
            'selected_q': q[chosen_index] if chosen_index is not None else None,
            'selected_immediate_reward': chosen_reward,
            'blocked_arrival_credit_reward': (-train_cfg.reject_penalty_feasible
                                               if not paths and static_feasible else 0.0),
            'admitted': admitted, 'diagnostic': diagnostic,
            'return_proxy': None,
        }
        if admitted and request.bandwidth > 0:
            ev = evals[chosen_index]
            graph.reserve(ev.rows, request.bandwidth)
            holding.append((request.arrival + request.duration, ev.rows,
                            request.bandwidth, int(request.idx)))
        row['residual_after'] = graph.edge_attr[:, A_BW_FREE].tolist()
        if np.any(graph.edge_attr[:, A_BW_FREE] < -1e-8):
            raise AssertionError('Negative residual capacity after valid admission')
        if np.any(graph.edge_attr[:, A_BW_FREE] - graph.edge_attr[:, A_BW_CAP] > 1e-8):
            raise AssertionError('Released capacity exceeds physical capacity')
        records.append(row)
    add_return_proxies(records, train_cfg)
    return records


def verify_against_runner(checkpoint, episode, trace, rows, seed, destination):
    agent = GTNAgent(checkpoint=str(checkpoint), candidates=8, device='cpu', epsilon=0.0)
    agent.net.eval()
    path = run_online([episode], {'normal_runner': agent}, str(destination),
                      seeds=[seed], load_offered=None,
                      requests_for=lambda _episode, _replica: trace)
    normal = read_request_log(path)
    if len(normal) != len(rows):
        raise AssertionError('Normal runner and diagnostic arrival counts differ')
    for standard, detailed in zip(normal.to_dict('records'), rows):
        got = detailed['selected_path']
        want = standard['path']
        want = None if not isinstance(want, str) else [int(v) for v in want.split('-')]
        if got != want or bool(standard['admitted']) != detailed['admitted']:
            raise AssertionError(f"Decision mismatch at position {detailed['position']}: {got} != {want}")
        if bool(standard['oracle_feasible']) != detailed['oracle_feasible']:
            raise AssertionError(f"Feasibility mismatch at position {detailed['position']}")
    return {'requests_compared': len(rows), 'path_mismatches': 0,
            'admission_mismatches': 0, 'feasibility_mismatches': 0,
            'normal_runner_log': str(Path(path).name), 'normal_runner_log_sha256': digest(path)}


def summarize(rows):
    n = len(rows)
    diags = [r['diagnostic'] for r in rows if r['diagnostic'] is not None]
    keys = sorted(set().union(*(d.keys() for d in diags))) if diags else []
    return {'requests': n, 'admitted': sum(r['admitted'] for r in rows),
            'blocking': 1 - sum(r['admitted'] for r in rows) / n,
            'zero_candidate_arrivals': sum(r['candidate_count'] == 0 for r in rows),
            'one_candidate_arrivals': sum(r['candidate_count'] == 1 for r in rows),
            'one_candidate_admissions': sum(r['candidate_count'] == 1 and r['admitted'] for r in rows),
            'multi_candidate_arrivals': len(diags),
            'diagnostic_distributions': {key: distribution([d.get(key) for d in diags]) for key in keys}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=SIM/'configs/e4_online.yaml')
    ap.add_argument('--checkpoints-root', type=Path, default=SIM.parent/'runs/causal_control')
    ap.add_argument('--arms', nargs='+', choices=list(ARM_LABELS), default=['control','treatment'])
    ap.add_argument('--load', type=float, default=.6)
    ap.add_argument('--requests', type=int, default=2000)
    ap.add_argument('--limit-requests', type=int, default=None)
    ap.add_argument('--seed-limit', type=int, default=None)
    ap.add_argument('--topology', default='usnet')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--verify-runner', action='store_true')
    ap.add_argument('--out', type=Path, default=SIM.parent/'runs/earlier_runs/diagnostic')
    args = ap.parse_args()
    if (args.out/'summary.json').exists():
        raise SystemExit(f'Refusing to overwrite completed diagnostic: {args.out}')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cfg = config_mod.load(args.config,[f'data.poisson_load={args.load}',
                                      f'data.requests_per_topology={args.requests}'])
    sets = FrozenSets(cfg['data'])
    episode = next(e for e in sets.split('test') if e.graph.name == args.topology)
    graph_file = args.out/'graph.json'
    dump(graph_file, {'name': episode.graph.name, 'n': episode.graph.n,
                      'attribute_columns': ATTR_NAMES, 'edge_index': episode.graph.edge_index.tolist(),
                      'edge_attr': episode.graph.edge_attr.tolist(), 'link_id': episode.graph.link_id.tolist()})
    sources = [Path(__file__), *[SIM/p for p in ['gtnq/agent/policy.py','gtnq/agent/train.py',
               'gtnq/agent/features.py','gtnq/agent/encoder.py','gtnq/agent/heads.py',
               'gtnq/agent/replay.py','gtnq/graph.py','gtnq/qos.py','gtnq/datasets.py',
               'gtnq/oracle.py','gtnq/runner.py','gtnq/runlog.py','gtnq/config.py',
               'gtnq/solvers/classical.py','gtnq/solvers/base.py','gtnq/timing.py',
               'configs/e4_online.yaml','configs/base.yaml']]]
    source_manifest=[]
    for path in sources:
        rel=path.resolve().relative_to(SIM)
        target=args.out/'source_snapshot'/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        source_manifest.append({'path':str(rel),'sha256':digest(path)})
    manifest = {
        'experiment':'faithful_full_trajectory_signal_diagnostic',
        'status':'running', 'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'argv':sys.argv, 'config':cfg.to_dict(), 'sources':source_manifest,
        'versions':{'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,
                    'scipy':scipy.__version__,'yaml':yaml.__version__,
                    'pandas':pd.__version__,'pyarrow':pyarrow.__version__ if pyarrow else 'absent'},
        'platform':platform.platform(), 'cpu_count':os.cpu_count(),
        'cpu_model':next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), platform.processor()),
        'threads':args.threads,
        'evaluation_burnin_seconds':0, 'original_ten_seed_checkpoints_used':False,
        'limitations':['New diagnostic of available reproduced-control and retrained checkpoints, not recovery of original ten-model diagnostic.',
                       'Online checkpoint Q is observed; the lagged training target network is unavailable.',
                       'Self-bootstrap proxy and finite-trace return are descriptive evaluation quantities, not observed training targets.',
                       'This experiment does not isolate the cause of training failure or success.'],
        'request_duration_is_simulator_latent_not_observation':True,
        'graph_sha256':digest(graph_file), 'runs':[],
    }
    dump(args.out/'manifest.json',manifest)
    all_summaries, pooled = {}, {}
    seeds=seeds_for(cfg,10)
    for arm in args.arms:
        checkpoints=sorted((args.checkpoints_root/arm).glob('seed*/best.pt'),
                           key=lambda p:int(p.parent.name[4:]))
        if args.seed_limit is not None:
            checkpoints=checkpoints[:args.seed_limit]
        if not checkpoints:
            raise FileNotFoundError(f'No {arm} checkpoints in {args.checkpoints_root}')
        arm_summaries, arm_diags=[], []
        for ckpt in checkpoints:
            replica=int(ckpt.parent.name[4:])
            train_manifest=json.loads((ckpt.parent/'manifest.json').read_text())
            train_cfg=TrainConfig(**{k:v for k,v in train_manifest['config']['train'].items()
                                    if k in TrainConfig.__dataclass_fields__})
            trace=sorted(sets.requests_for(episode,replica),key=lambda r:r.arrival)
            if args.limit_requests is not None:
                trace=trace[:args.limit_requests]
            dest=args.out/arm/f'seed{replica}'
            dest.mkdir(parents=True,exist_ok=True)
            trace_file=dest/'trace.json'
            dump(trace_file,[request_dict(r) for r in trace])
            agent=GTNAgent(checkpoint=str(ckpt),candidates=8,device='cpu',epsilon=0.0)
            agent.net.eval()
            started=time.monotonic()
            rows=replay(agent,episode,trace,train_cfg,ARM_LABELS[arm],replica,seeds[replica])
            verification=verify_against_runner(ckpt,episode,trace,rows,seeds[replica],dest/'normal_runner') if args.verify_runner else None
            log_file=dest/'decisions.jsonl.gz'
            with gzip.open(log_file,'wt',encoding='utf-8') as fh:
                for row in rows:
                    fh.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            summary=summarize(rows)
            summary.update({'arm':ARM_LABELS[arm],'replica':replica,'run_seed':seeds[replica],
                            'checkpoint':str(ckpt),'checkpoint_sha256':digest(ckpt),
                            'training_manifest_sha256':digest(ckpt.parent/'manifest.json'),
                            'training_seed':train_manifest.get('seeds',{}).get('train'),
                            'reward_config':asdict(train_cfg), 'policy_config':asdict(agent.cfg),
                            'trace_sha256':digest(trace_file),'decision_log_sha256':digest(log_file),
                            'runner_verification':verification,'elapsed_seconds':time.monotonic()-started})
            dump(dest/'summary.json',summary)
            arm_summaries.append(summary)
            arm_diags.extend(r['diagnostic'] for r in rows if r['diagnostic'] is not None)
            manifest['runs'].append({'arm':arm,'replica':replica,'summary':str((dest/'summary.json').relative_to(args.out)),
                                     'summary_sha256':digest(dest/'summary.json')})
            dump(args.out/'manifest.json',manifest)
            print(f"{arm} seed{replica}: n={len(rows)}, one={summary['one_candidate_arrivals']}, multi={summary['multi_candidate_arrivals']}, blocking={summary['blocking']:.5f}, seconds={summary['elapsed_seconds']:.1f}",flush=True)
        all_summaries[arm]=arm_summaries
        pooled[arm]={'label':ARM_LABELS[arm],'models':len(arm_summaries),
                     'requests':sum(r['requests'] for r in arm_summaries),
                     'blocking_mean_over_models':float(np.mean([r['blocking'] for r in arm_summaries])),
                     'multi_candidate_arrivals':len(arm_diags),
                     'one_candidate_arrivals':sum(r['one_candidate_arrivals'] for r in arm_summaries),
                     'one_candidate_admissions':sum(r['one_candidate_admissions'] for r in arm_summaries),
                     'diagnostic_distributions':{key:distribution([d.get(key) for d in arm_diags])
                                               for key in sorted(set().union(*(d.keys() for d in arm_diags)))}}
    dump(args.out/'summary.json',{'scope':manifest['limitations'],'pooled':pooled,'per_model':all_summaries})
    manifest.update({'status':'complete','finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                     'summary_sha256':digest(args.out/'summary.json')})
    dump(args.out/'manifest.json',manifest)
    print('Completed '+str(args.out),flush=True)


if __name__=='__main__':
    main()
