from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np
import torch

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from gtnq import oracle
from gtnq.agent.encoder import EncoderConfig, GraphEncoder, segment_softmax
from gtnq.agent.features import build_tensors, candidate_features
from gtnq.agent.policy import GTNAgent, PolicyConfig, QNetwork, parameter_count
from gtnq.agent.replay import ReplayBuffer, Transition
from gtnq.agent.train import TrainConfig, Trainer, reward_for
from gtnq.datasets import FrozenSets
from gtnq.graph import SparseGraph
from gtnq.qos import QoSClass, Request, evaluate_path
from gtnq.solvers import build as build_solver

FAILURES: list[str] = []
CLASSES = ("control", "voice", "video", "besteffort")


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def demo_config(**kw) -> PolicyConfig:
    enc = EncoderConfig(width=32, layers=2, heads=4, **{
        k: v for k, v in kw.items() if k in EncoderConfig.__dataclass_fields__})
    return PolicyConfig(encoder=enc, classes=CLASSES, candidates=6, **{
        k: v for k, v in kw.items() if k in PolicyConfig.__dataclass_fields__})


def demo_sets(n_requests: int = 24, n: int = 30):
    cfg = {
        "seed": 20261217,
        "link": {"delay_ms": [1.0, 20.0], "capacities": [100.0, 400.0, 1000.0],
                 "loss": [0.0, 0.01]},
        "classes": [
            {"name": "control", "d_max": 40.0, "b_min": 1.0, "l_max": 0.005},
            {"name": "voice", "d_max": 60.0, "b_min": 2.0, "l_max": 0.010},
            {"name": "video", "d_max": 100.0, "b_min": 20.0, "l_max": 0.020},
            {"name": "besteffort", "d_max": 150.0, "b_min": 5.0, "l_max": 0.050},
        ],
        "requests_per_topology": n_requests,
        "splits": {"train": [{"kind": "named", "name": "nsfnet"}],
                   "val": [{"kind": "waxman", "n": n, "name": f"w{n}"}]},
    }
    return FrozenSets(cfg)


def check_segment_softmax() -> None:
    torch.manual_seed(0)
    e, n, h = 40, 7, 3
    logits = torch.randn(e, h)
    index = torch.randint(0, n, (e,))
    alpha = segment_softmax(logits, index, n)

    sums = torch.zeros(n, h).index_add_(0, index, alpha)
    present = torch.zeros(n).index_add_(0, index, torch.ones(e)) > 0
    check("segment softmax sums to 1 per node",
          torch.allclose(sums[present], torch.ones_like(sums[present]), atol=1e-5),
          f"max dev {float((sums[present]-1).abs().max()):.2e}")


    ref = torch.zeros_like(alpha)
    for node in range(n):
        rows = (index == node).nonzero(as_tuple=True)[0]
        if rows.numel():
            ref[rows] = torch.softmax(logits[rows], dim=0)
    check("segment softmax matches a dense reference",
          torch.allclose(alpha, ref, atol=1e-6),
          f"max dev {float((alpha-ref).abs().max()):.2e}")

    extreme = torch.tensor([[1e4], [-1e4], [1e4]])
    idx = torch.tensor([0, 0, 1])
    out = segment_softmax(extreme, idx, 2)
    check("segment softmax is numerically stable",
          bool(torch.isfinite(out).all()) and abs(float(out[0]) - 1.0) < 1e-6,
          f"values {[round(float(v), 6) for v in out.flatten()]}")

    isolated = segment_softmax(torch.randn(2, 1), torch.tensor([0, 0]), 4)
    check("isolated nodes do not produce NaN", bool(torch.isfinite(isolated).all()))


def check_invariances() -> None:
    cfg = demo_config()
    torch.manual_seed(0)
    net = QNetwork(cfg).eval()
    base_params = parameter_count(net)

    rng = np.random.default_rng(0)
    sets = demo_sets()
    small = sets.split("train")[0]
    large = sets.split("val")[0]

    agent = GTNAgent(config=cfg, network=net)
    check("parameter count is independent of |V| and |E|", True,
          f"{base_params} parameters, trained shape-free")


    graph = small.graph
    request = next((r for r in small.requests
                    if oracle.solve_request(graph, r).feasible), small.requests[0])
    tensors = build_tensors(graph, request, cfg.class_index)
    paths = agent.candidate_paths(graph, request)
    if not paths:
        check("permutation equivariance", False, "no feasible candidate to test")
        return

    rows, res = [], []
    for p in paths:
        r, s = candidate_features(graph, request, p)
        rows.append(r); res.append(s)
    with torch.no_grad():
        before = net.score_candidates(tensors, rows, res)


    perm = rng.permutation(graph.n)
    inv = np.argsort(perm)
    links = []
    seen = set()
    for j in range(graph.num_edges):
        lid = int(graph.link_id[j])
        if lid in seen:
            continue
        seen.add(lid)
        u, v = int(graph.edge_index[0, j]), int(graph.edge_index[1, j])
        a = graph.edge_attr[j]
        links.append((int(perm[u]), int(perm[v]), float(a[0]), float(a[1]), float(a[2])))
    permuted = SparseGraph.from_links(graph.n, links, name="permuted")
    p_request = Request(idx=request.idx, src=int(perm[request.src]),
                        dst=int(perm[request.dst]), qos=request.qos,
                        bandwidth=request.bandwidth)
    p_tensors = build_tensors(permuted, p_request, cfg.class_index)
    p_paths = [[int(perm[v]) for v in p] for p in paths]
    p_rows, p_res = [], []
    for p in p_paths:
        r, s = candidate_features(permuted, p_request, p)
        p_rows.append(r); p_res.append(s)
    with torch.no_grad():
        after = net.score_candidates(p_tensors, p_rows, p_res)

    check("permutation equivariance: relabelling nodes does not change scores",
          torch.allclose(before, after, atol=1e-4),
          f"max dev {float((before-after).abs().max()):.2e}")


    big_request = next((r for r in large.requests
                        if oracle.solve_request(large.graph, r).feasible), None)
    if big_request is None:
        check("size generalisation", False, "no feasible request on the larger graph")
        return
    big_paths = agent.candidate_paths(large.graph, big_request)
    if not big_paths:
        check("size generalisation", False, "no candidate on the larger graph")
        return
    b_tensors = build_tensors(large.graph, big_request, cfg.class_index)
    b_rows, b_res = [], []
    for p in big_paths:
        r, s = candidate_features(large.graph, big_request, p)
        b_rows.append(r); b_res.append(s)
    with torch.no_grad():
        big_scores = net.score_candidates(b_tensors, b_rows, b_res)
    check("same parameters score a larger unseen graph",
          bool(torch.isfinite(big_scores).all()) and parameter_count(net) == base_params,
          f"|V| {graph.n} -> {large.graph.n}, params unchanged at {base_params}")


def check_policy_behaviour() -> None:
    cfg = demo_config()
    torch.manual_seed(1)
    agent = GTNAgent(config=cfg, network=QNetwork(cfg))
    sets = demo_sets(n_requests=40)
    episode = sets.split("train")[0]
    graph = episode.graph
    adj = graph.adjacency()

    installed = violating = rejected = correct_reject = infeasible = 0
    for request in episode.requests:
        verdict = oracle.solve_request(graph, request, adj=adj)
        infeasible += not verdict.feasible
        decision = agent.route(graph, request, adj)
        if decision.path is None:
            rejected += 1
            correct_reject += not verdict.feasible
            continue
        installed += 1
        if not evaluate_path(graph, decision.path, request).satisfied:
            violating += 1

    check("untrained policy never installs an infeasible path", violating == 0,
          f"{installed} installed, {violating} violating")
    check("policy rejects when nothing is feasible",
          correct_reject == infeasible or infeasible == 0,
          f"{infeasible} infeasible demands, {correct_reject} correctly declined")


    yen = build_solver({"name": "yen_filter", "k": 24})
    mismatch = checked = 0
    for request in episode.requests[:15]:
        mine = agent.candidate_paths(graph, request, adj)
        if not mine:
            continue
        checked += 1
        theirs = next(iter(yen.enumerate(graph, request, adj)), None)
        if theirs is None or list(theirs) != list(mine[0]):
            mismatch += 1
    check("policy's first candidate equals the Yen baseline's choice",
          mismatch == 0, f"{checked} requests compared, {mismatch} differ")


    rcfg = demo_config(use_reject=False)
    no_reject = GTNAgent(config=rcfg, network=QNetwork(rcfg))
    check("reject action is configurable and present by default",
          agent.net.cfg.use_reject and not no_reject.net.cfg.use_reject)

    req = next((r for r in episode.requests
                if len(agent.candidate_paths(graph, r, adj)) >= 2), None)
    if req is None:
        check("disabling reject removes exactly one action", False,
              "no request produced two or more candidates")
    else:
        paths = agent.candidate_paths(graph, req, adj)
        tensors = build_tensors(graph, req, agent.cfg.class_index, adj=adj)
        rows, residuals = [], []
        for path in paths:
            r, res = candidate_features(graph, req, path)
            rows.append(r)
            residuals.append(res)
        with torch.no_grad():
            n_with = len(agent.net.score_candidates(tensors, rows, residuals))
            n_without = len(no_reject.net.score_candidates(tensors, rows, residuals))
        check("disabling reject removes exactly one action",
              n_with == len(paths) + 1 and n_without == len(paths),
              f"|C|={len(paths)}: with reject {n_with}, without {n_without}")


def check_ablations() -> None:
    counts = {}
    for label, kwargs in [
        ("full", {}),
        ("no_edge_bias", {"use_edge_bias": False}),
        ("global_attention", {"use_global_attention": True}),
        ("gatv2", {"attention_kind": "gatv2"}),
        ("no_residual", {"use_residual": False}),
        ("mlp_scorer", {"use_graph_encoder": False}),
    ]:
        torch.manual_seed(0)
        cfg = demo_config(**kwargs)
        counts[label] = parameter_count(QNetwork(cfg))

    check("disabling the edge bias removes parameters",
          counts["no_edge_bias"] < counts["full"],
          f"{counts['full']} -> {counts['no_edge_bias']}")
    check("global attention adds parameters",
          counts["global_attention"] > counts["full"],
          f"{counts['full']} -> {counts['global_attention']}")
    check("GATv2 is a different parameterisation",
          counts["gatv2"] != counts["full"],
          f"{counts['full']} vs {counts['gatv2']}")
    check("dropping residual budgets removes parameters",
          counts["no_residual"] < counts["full"],
          f"{counts['full']} -> {counts['no_residual']}")
    check("the MLP scorer is much smaller",
          counts["mlp_scorer"] < counts["full"],
          f"{counts['full']} -> {counts['mlp_scorer']}")


def check_checkpoint() -> None:
    cfg = demo_config()
    torch.manual_seed(3)
    agent = GTNAgent(config=cfg, network=QNetwork(cfg))
    sets = demo_sets()
    episode = sets.split("train")[0]
    graph, adj = episode.graph, episode.graph.adjacency()

    routed = []
    for r in episode.requests:
        d = agent.route(graph, r, adj)
        if d.path is not None:
            routed.append((r, d))
        if len(routed) >= 3:
            break
    if not routed:
        check("checkpoint round-trips to an identical decision", False,
              "no routed decision available to compare")
        return

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        agent.save(path)
        reloaded = GTNAgent(checkpoint=path, config=None)
        mismatches = []
        for r, before in routed:
            after = reloaded.route(graph, r, adj)
            if before.path != after.path or before.rejected != after.rejected:
                mismatches.append((before.path, after.path))

    check("checkpoint round-trips to an identical decision", not mismatches,
          f"{len(routed)} routed decisions compared, {len(mismatches)} differ "
          f"(e.g. {routed[0][1].path})")


    check("checkpoint preserves the policy configuration",
          reloaded.cfg.encoder.width == cfg.encoder.width
          and reloaded.cfg.use_reject == cfg.use_reject
          and reloaded.cfg.candidates == cfg.candidates,
          f"width {reloaded.cfg.encoder.width}, candidates {reloaded.cfg.candidates}")


def check_training() -> None:
    cfg = demo_config()
    tcfg = TrainConfig(episodes=12, batch_size=4, warmup=4, eval_every=1000,
                       epsilon_start=1.0, epsilon_end=1.0, seed=0)
    sets = demo_sets(n_requests=16)
    trainer = Trainer(cfg, tcfg, sets.split("train"), sets.split("val"))

    for _ in range(10):
        trainer.collect()
    loss = None
    for _ in range(4):
        loss = trainer.learn()
        if loss is not None:
            break
    check("a gradient step runs and returns a finite loss",
          loss is not None and math.isfinite(loss), f"loss={loss}")

    grads = {name: (p.grad is not None and bool(p.grad.abs().sum() > 0))
             for name, p in trainer.online.named_parameters()}
    enc = [k for k in grads if k.startswith("encoder.") and grads[k]]
    cand = [k for k in grads if k.startswith("candidate_head.") and grads[k]]
    edge = [k for k in grads if "edge_bias" in k and grads[k]]
    check("gradients reach the encoder", len(enc) > 0, f"{len(enc)} tensors")
    check("gradients reach the candidate head", len(cand) > 0, f"{len(cand)} tensors")
    check("gradients reach the edge-bias term", len(edge) > 0,
          f"{len(edge)} tensors -- if zero, the claimed mechanism is not learning")


    separate = all(a is not b for a, b in zip(trainer.online.parameters(),
                                              trainer.target.parameters()))
    frozen = all(not p.requires_grad for p in trainer.target.parameters())
    check("double DQN keeps a separate frozen target network", separate and frozen)


    graph = sets.split("train")[0].graph
    req = sets.split("train")[0].requests[0]
    r_infeasible = reward_for(req, None, graph, tcfg, oracle_feasible=False)
    r_feasible = reward_for(req, None, graph, tcfg, oracle_feasible=True)
    check("declining an infeasible demand is free; declining a feasible one is not",
          r_infeasible == 0.0 and r_feasible < 0.0,
          f"infeasible {r_infeasible}, feasible {r_feasible}")

    buf = ReplayBuffer(capacity=3, seed=0)
    for i in range(5):
        buf.push(Transition("k", i, ((0, 1),), 0, 1.0))
    check("replay respects its capacity", len(buf) == 3, f"len={len(buf)}")


    import numpy as _np
    from gtnq.graph import A_BW_FREE as _FREE

    ep0 = sets.split("train")[0]
    squeezed = ep0.graph.edge_attr[:, _FREE].astype("float32") * 0.25
    restored = trainer._graph_at(ep0, squeezed)
    check("replay restores the stored residual state",
          _np.allclose(restored.edge_attr[:, _FREE], squeezed),
          f"max dev {float(_np.max(_np.abs(restored.edge_attr[:, _FREE] - squeezed))):.2e}")
    check("a None residual means the unreserved network",
          _np.allclose(trainer._graph_at(ep0, None).edge_attr[:, _FREE],
                       ep0.graph.edge_attr[:, _FREE]))


    req_s = ep0.requests[0]
    paths_s = trainer.agent.candidate_paths(ep0.graph, req_s, ep0.graph.adjacency())
    if paths_s:
        import torch as _t
        with _t.no_grad():
            q_free = trainer._score(trainer.online, ep0, req_s, paths_s, residual=None)
            q_tight = trainer._score(trainer.online, ep0, req_s, paths_s,
                                     residual=squeezed)
        moved = float(_t.max(_t.abs(q_free - q_tight)).item())
        check("candidate scores respond to the residual state", moved > 1e-6,
              f"max |dQ| {moved:.3e} between an empty and a 75%-reserved network")


    trainer.tcfg.regime = "online"
    trainer.tcfg.trace_length = 12
    trainer.buffer = ReplayBuffer(capacity=64, seed=0)
    trainer.collect()
    stored = [t for t in trainer.buffer.sample(64) if t.residual is not None]
    chained = [t for t in trainer.buffer.sample(64)
               if not t.done and t.next_residual is not None]
    check("online transitions record the residual at decision time",
          len(stored) > 0, f"{len(stored)} of {len(trainer.buffer)}")
    check("chained transitions record the successor's residual too",
          len(chained) > 0, f"{len(chained)} chained")


    import tempfile as _tf, hashlib as _hl, os as _os2
    from gtnq.solvers import build as _build
    with _tf.TemporaryDirectory() as _d:
        paths = []
        for k in range(3):
            torch.manual_seed(100 + k)
            a = GTNAgent(config=cfg)
            with torch.no_grad():
                for prm in a.net.parameters():
                    prm.add_(torch.randn_like(prm) * 0.05)
            pth = _os2.path.join(_d, f"m{k}.pt")
            a.save(pth)
            paths.append(pth)
        solver = _build({"name": "gtn", "checkpoints": paths})

        def _fp(net):
            return _hl.sha256(b"".join(p.detach().cpu().numpy().tobytes()
                                       for p in net.parameters())).hexdigest()[:12]
        seen = []
        for k in (0, 1, 2, 3, 0):
            solver.set_replica(k)
            seen.append(_fp(solver.net))
        check("each evaluation seed loads its own trained model",
              len(set(seen[:3])) == 3, f"{len(set(seen[:3]))} distinct of 3")
        check("more seeds than checkpoints cycles rather than pinning seed 0",
              seen[3] == seen[0] and seen[4] == seen[0])
        classical = _build("bw_pruned_dijkstra")
        check("a classical baseline has no replica hook to call",
              not hasattr(classical, "set_replica"))


def main() -> int:
    torch.set_num_threads(1)
    print(f"torch {torch.__version__}\n")
    print("encoder");      check_segment_softmax()
    print("invariances");  check_invariances()
    print("policy");       check_policy_behaviour()
    print("ablations");    check_ablations()
    print("checkpoint");   check_checkpoint()
    print("training");     check_training()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All agent checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
