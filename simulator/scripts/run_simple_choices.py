from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

SIM=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SIM))
import numpy as np
from gtnq import config as config_mod, oracle as oracle_mod
from gtnq.datasets import FrozenSets
from gtnq.graph import A_BW_FREE,A_BW_CAP,ATTR_NAMES
from gtnq.qos import evaluate_path
from gtnq.runner import seeds_for
from gtnq.solvers.classical import YenKShortestFiltered
from gtnq.solvers.online import CongestionAwareCandidates

POLICIES=['first','last','uniform','fewest_hops','max_bottleneck','min_max_pressure','sum_pressure','static_future_feasibility_preview']


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as fh:
        for chunk in iter(lambda:fh.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def request_dict(r):
    return {'idx':int(r.idx),'src':int(r.src),'dst':int(r.dst),'qos_class':r.qos.name,
            'bandwidth':r.bandwidth,'d_max':r.d_max,'b_min':r.b_min,'l_max':r.l_max,
            'arrival':r.arrival,'duration_simulator_latent':r.duration}


def get_candidates(yen,g,r,adj,m):
    paths,seen=[],set()
    for p in yen.enumerate(g,r,adj):
        key=tuple(p)
        if key not in seen:
            seen.add(key)
            paths.append(p)
        if len(paths)>=m:
            break
    return paths


def static_preview(g,r,evs,future):
    scores=[]
    original=g.edge_attr[:,A_BW_FREE].copy()
    for ev in evs:
        trial=g.copy()
        if r.bandwidth>0:
            trial.reserve(ev.rows,r.bandwidth)
        adj=trial.adjacency()
        scores.append(sum(bool(oracle_mod.solve_request(trial,f,adj=adj).feasible) for f in future))
    if not np.array_equal(original,g.edge_attr[:,A_BW_FREE]):
        raise AssertionError('Static preview changed real residual state')
    return scores


def worker(spec):
    policy,replica,cfg_dict,out,window,m,k,limit,verify=spec
    cfg=config_mod.Config(cfg_dict)
    sets=FrozenSets(cfg['data'])
    ep=next(e for e in sets.split('test') if e.graph.name=='usnet')
    trace=sorted(sets.requests_for(ep,replica),key=lambda r:r.arrival)
    if limit is not None:
        trace=trace[:limit]
    seed=seeds_for(cfg,10)[replica]
    rng=np.random.default_rng(seed)
    g=ep.graph.copy()
    g.reset_reservations()
    yen=YenKShortestFiltered(k=k)
    metrics={name:CongestionAwareCandidates(k=k,candidates=m,metric=metric)
             for name,metric in [('max_bottleneck','bottleneck'),('min_max_pressure','max_util'),('sum_pressure','sum_util')]}
    verify_solver=YenKShortestFiltered(k=k) if policy=='first' else metrics.get(policy)
    dest=Path(out)/policy/f'seed{replica}'
    dest.mkdir(parents=True,exist_ok=True)
    log=dest/'decisions.jsonl.gz'
    holding=[]
    admitted=[]
    hist=[0]*m
    counts=[0]*(m+1)
    start=time.monotonic()
    verification_count=0
    with gzip.open(log,'wt',encoding='utf-8') as fh:
        for pos,r in enumerate(trace):
            remaining,released=[],[]
            for release_at,rows,amount,idx in holding:
                if release_at<=r.arrival:
                    g.release(rows,amount)
                    released.append({'request_idx':idx,'release_at':release_at,'rows':rows,'bandwidth':amount})
                else:
                    remaining.append((release_at,rows,amount,idx))
            holding=remaining
            adj=g.adjacency()
            residual=g.edge_attr[:,A_BW_FREE].copy()
            oracle=oracle_mod.solve_request(g,r,adj=adj)
            paths=get_candidates(yen,g,r,adj,m)
            evs=[evaluate_path(g,p,r) for p in paths]
            if not all(ev.satisfied for ev in evs):
                raise AssertionError('Infeasible candidate')
            counts[len(paths)]+=1
            criteria=[]
            if paths:
                if policy=='first':
                    criteria=list(range(len(paths))); choice=0
                elif policy=='last':
                    criteria=list(range(len(paths))); choice=len(paths)-1
                elif policy=='uniform':
                    criteria=[1/len(paths)]*len(paths); choice=int(rng.integers(len(paths)))
                elif policy=='fewest_hops':
                    criteria=[ev.hops for ev in evs]; choice=int(np.argmin(criteria))
                elif policy in metrics:
                    criteria=[metrics[policy]._score(g,r,ev.rows) for ev in evs]
                    choice=int(np.argmin(criteria))
                else:
                    future=trace[pos+1:pos+1+window]
                    criteria=static_preview(g,r,evs,future)
                    choice=int(np.argmax(criteria))
                selected=paths[choice]
                hist[choice]+=1
            else:
                choice=None; selected=None
            if verify and verify_solver is not None:
                normal=verify_solver.route(g,r,adj)
                if normal.path!=selected:
                    raise AssertionError(f'{policy} differs from registered solver at replica{replica} request{r.idx}')
                verification_count+=1
            row={'policy':policy,'replica':replica,'run_seed':seed,'position':pos,
                 'request':request_dict(r),'oracle_feasible':bool(oracle.feasible),
                 'oracle_delay':oracle.delay,'released_before_arrival':released,
                 'active_before_decision':len(holding),'residual_before':residual.tolist(),
                 'candidates':[{'index':i,'path':p,'edge_rows':ev.rows,'delay':ev.delay,
                                'loss':ev.loss,'bottleneck_residual':ev.bottleneck_bw,'hops':ev.hops,
                                'sum_pressure':metrics['sum_pressure']._score(g,r,ev.rows),
                                'criterion_value':criteria[i]}
                               for i,(p,ev) in enumerate(zip(paths,evs))],
                 'candidate_count':len(paths),'selected_index':choice,'selected_path':selected,
                 'admitted':selected is not None,
                 'preview_request_ids':[f.idx for f in trace[pos+1:pos+1+window]] if policy=='static_future_feasibility_preview' else None}
            admitted.append(int(selected is not None))
            if selected is not None and r.bandwidth>0:
                ev=evs[choice]
                g.reserve(ev.rows,r.bandwidth)
                holding.append((r.arrival+r.duration,ev.rows,r.bandwidth,int(r.idx)))
            if np.any(g.edge_attr[:,A_BW_FREE]<-1e-8) or np.any(g.edge_attr[:,A_BW_FREE]-g.edge_attr[:,A_BW_CAP]>1e-8):
                raise AssertionError('Residual capacity invariant failed')
            row['residual_after']=g.edge_attr[:,A_BW_FREE].tolist()
            fh.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    summary={'policy':policy,'replica':replica,'seed':seed,'requests':len(trace),
             'admitted':sum(admitted),'blocking':1-sum(admitted)/len(trace),
             'admitted_by_position':admitted,'choice_index_counts':hist,'candidate_count_histogram':counts,
             'one_candidate_admissions':None,
             'trace_sha256':sha(Path(out)/'traces'/f'seed{replica}.json'),
             'log_sha256':sha(log),'elapsed_seconds':time.monotonic()-start,
             'registered_solver_decisions_verified':verification_count}
    summary['one_candidate_admissions']=counts[1]
    dump(dest/'summary.json',summary)
    return summary


def paired_seed_inference(differences,resamples=200000):
    d=np.asarray(differences,dtype=float)
    rng=np.random.default_rng(20261221)
    boot=d[rng.integers(len(d),size=(resamples,len(d)))].mean(axis=1)
    signs=np.asarray(list(itertools.product((-1,1),repeat=len(d))),dtype=float)
    observed=abs(float(d.mean()))
    p=float(np.mean(np.abs((signs*d).mean(axis=1))>=observed-1e-14))
    return {'delta_admission':float(d.mean()),'ci_low':float(np.quantile(boot,.025)),
            'ci_high':float(np.quantile(boot,.975)),'p_signflip_two_sided':p,
            'seed_differences':d.tolist(),'positive_seeds':int(np.sum(d>0)),
            'zero_seeds':int(np.sum(d==0))}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=SIM/'configs/e4_online.yaml')
    ap.add_argument('--out',type=Path,default=SIM.parent/'runs/earlier_runs/headroom')
    ap.add_argument('--requests',type=int,default=2000)
    ap.add_argument('--limit-requests',type=int,default=None)
    ap.add_argument('--seeds',type=int,default=10)
    ap.add_argument('--load',type=float,default=.6)
    ap.add_argument('--window',type=int,default=12)
    ap.add_argument('--m',type=int,default=8)
    ap.add_argument('--k',type=int,default=32)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--policies',nargs='+',choices=POLICIES,default=POLICIES)
    ap.add_argument('--verify-registered',action='store_true')
    args=ap.parse_args()
    if 'first' not in args.policies:
        raise SystemExit('first policy is required as the paired reference')
    if (args.out/'summary.json').exists():
        raise SystemExit('Refusing to overwrite completed run')
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=config_mod.load(args.config,[f'data.poisson_load={args.load}',f'data.requests_per_topology={args.requests}'])
    sets=FrozenSets(cfg['data'])
    ep=next(e for e in sets.split('test') if e.graph.name=='usnet')
    (args.out/'traces').mkdir(exist_ok=True)
    for replica in range(args.seeds):
        trace=sorted(sets.requests_for(ep,replica),key=lambda r:r.arrival)
        if args.limit_requests is not None: trace=trace[:args.limit_requests]
        dump(args.out/'traces'/f'seed{replica}.json',[request_dict(r) for r in trace])
    dump(args.out/'graph.json',{'name':ep.graph.name,'n':ep.graph.n,'attribute_columns':ATTR_NAMES,
                              'edge_index':ep.graph.edge_index.tolist(),'edge_attr':ep.graph.edge_attr.tolist(),'link_id':ep.graph.link_id.tolist()})
    source_paths=[Path(__file__),*[SIM/p for p in ['gtnq/solvers/classical.py','gtnq/solvers/online.py',
                  'gtnq/solvers/base.py','gtnq/graph.py','gtnq/qos.py','gtnq/oracle.py',
                  'gtnq/datasets.py','gtnq/runner.py','gtnq/config.py','configs/base.yaml','configs/e4_online.yaml']]]
    source_manifest=[]
    for p in source_paths:
        rel=p.resolve().relative_to(SIM)
        dest=args.out/'source_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
        source_manifest.append({'path':str(rel),'sha256':sha(p)})
    manifest={'experiment':'logged_full_trajectory_candidate_headroom','status':'running',
              'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'argv':sys.argv,
              'config':cfg.to_dict(),'sources':source_manifest,'python':sys.version,'numpy':np.__version__,
              'platform':platform.platform(),'workers':args.workers,'policies':args.policies,
              'm':args.m,'k':args.k,'future_window':args.window,'evaluation_burnin_seconds':0,
              'inference':{'unit':'whole paired seed trajectory','bootstrap_replicates':200000,'bootstrap_seed':20261221,
                           'signflip_assumption':'Sign exchangeability of paired seed differences; sensitivity test, not a distribution-free arbitrary-mean test.',
                           'holm_family':'All non-first policies versus first at the single specified load.'},
              'preview_definition':'For each current candidate, reserve the current flow on a graph copy, then independently test each next W request for feasibility on that fixed state. No future departures or admissions are simulated. This is not an optimal clairvoyant policy or an upper bound.',
              'tie_rule':'Earliest candidate for tied scalar scores; uniform arm uses an independent fixed per-seed RNG.',
              'equivalent_metrics_note':'max_bottleneck and min_max_pressure are algebraically equivalent rankings for a fixed positive request. Their implementations are retained as a numerical tie-handling audit, not independent algorithmic evidence.',
              'completed':[]}
    dump(args.out/'manifest.json',manifest)
    specs=[(policy,replica,cfg.to_dict(),str(args.out),args.window,args.m,args.k,args.limit_requests,args.verify_registered)
           for policy in args.policies for replica in range(args.seeds)]
    summaries=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(worker,spec) for spec in specs]
        for job in as_completed(jobs):
            s=job.result()
            summaries.append(s)
            manifest['completed'].append({'policy':s['policy'],'replica':s['replica'],'log_sha256':s['log_sha256']})
            dump(args.out/'manifest.json',manifest)
            print(f"{s['policy']} seed{s['replica']}: blocking={s['blocking']:.5f}, seconds={s['elapsed_seconds']:.1f}",flush=True)
    by_policy={name:sorted([r for r in summaries if r['policy']==name],key=lambda r:r['replica']) for name in args.policies}
    base=by_policy['first']
    contrasts={}
    for name,rows in by_policy.items():
        if name=='first': continue
        diffs=[]
        for row,b in zip(rows,base):
            assert row['trace_sha256']==b['trace_sha256']
            diffs.append(float(np.mean(np.asarray(row['admitted_by_position'])-np.asarray(b['admitted_by_position']))))
        contrasts[name]=paired_seed_inference(diffs)
    ordered=sorted(contrasts,key=lambda name:contrasts[name]['p_signflip_two_sided'])
    prior=0.0
    for rank,name in enumerate(ordered):
        prior=max(prior,min(1.,(len(ordered)-rank)*contrasts[name]['p_signflip_two_sided']))
        contrasts[name]['p_holm']=prior
    summary={'scope':manifest['preview_definition'],'inference':manifest['inference'],
             'policies':{name:{'n_seeds':len(rows),'requests':sum(r['requests'] for r in rows),
                               'blocking':float(np.mean([r['blocking'] for r in rows])),
                               'per_seed_blocking':[r['blocking'] for r in rows],
                               'candidate_count_histogram':np.sum([r['candidate_count_histogram'] for r in rows],axis=0).tolist(),
                               'choice_index_counts':np.sum([r['choice_index_counts'] for r in rows],axis=0).tolist()}
                         for name,rows in by_policy.items()},'contrasts_vs_first':contrasts}
    dump(args.out/'summary.json',summary)
    manifest.update({'status':'complete','finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'summary_sha256':sha(args.out/'summary.json')})
    dump(args.out/'manifest.json',manifest)
    print('Completed '+str(args.out),flush=True)


if __name__=='__main__':
    main()
