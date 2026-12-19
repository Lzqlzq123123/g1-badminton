"""Optimize an offline feedback teacher at a calibrated court material.

Trajectory optimization and local derivative estimation are training-only.
The deployed residual model is fit separately. This module cannot replace
the live state of a moving athlete with the result of an optimization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .g1_cycle import Cycle
from .g1_cycle_balance import assess, candidate, proposals
from .g1_cycle_native import Motor, configure_ground
from .g1_ddp import Model, hit_terms, refine_prior, run
from .g1_skills import equilibrium


def setup(path, key, seconds, friction, threads):
    torch.set_num_threads(1)
    net, docs = Cycle.load(path)
    doc = docs[key]
    p = Motor(net, docs, doc["hand"], lazy=True)
    original = p.book[p.names.index(key)]
    configure_ground(p, seconds, friction)
    sim = Model(p.m, p.mot, threads=threads, contact_segments=True)
    return p, doc, original, sim


def solve(args):
    p, doc, original, sim = setup(args.model, args.key, args.seconds, args.friction, args.threads)
    objective = refine_prior(sim, original, args.effort, 18.0, 1.0, 1.0, 1.0)
    lead = doc["lead"]
    # synthesize() leaves desired normal speed at zero. Keep the loaded
    # swing's actual normal speed in this objective, including jump smashes.
    old = hit_terms(sim, p.d, objective.X[lead], original["hits"][lead])[0]
    objective.hits[lead, -1] += old[-1]
    q, _ = equilibrium(p.m, p.mot, doc["hand"], doc["home"])
    objective.X[0] = np.r_[q, np.zeros(35)]
    args.out.mkdir(parents=True, exist_ok=False)
    params = dict(
        horizon=args.horizon,
        loops=args.loops,
        pieces=args.pieces,
        commit=args.commit,
        use_bridge=True,
        short_search=True,
        carry=True,
        reg=0.37,
        close_gaps=args.close_gaps,
    )
    teacher, history = run(objective, initial_gain=original["K"], log=1, **params)
    metrics = dict(
        key=args.key,
        tau=args.seconds,
        mu=args.friction,
        params=params,
        history=history,
        config=vars(args),
        complete=len(teacher["ctrl"]) == len(original["ctrl"]),
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str, allow_nan=False))
    np.savez_compressed(args.out / "teacher.npz", **teacher)
    if not metrics["complete"]:
        raise ArithmeticError("Incomplete optimized motion")


def modes(sim, b, seed, time, friction):
    """Local Jacobians at nearby support transitions, keeping the plant intact."""
    rng = np.random.default_rng(seed)
    ids = sim.mot.foot_capsules.ravel()
    result = []
    try:
        for j, (z, dt, dm) in enumerate(
            (
                (0.0, 0.0, 0.0),
                (0.00085, 0.0, 0.0),
                (-0.00085, 0.0, 0.0),
                (0.0028, 0.00035, -0.004),
                (-0.0028, -0.00035, 0.004),
            )
        ):
            q = b["q"][:-1].copy()
            v = b["v"][:-1] + b["recoil"]
            sim.m.geom_solref[ids, 0] = time + dt
            sim.m.geom_friction[ids, 0] = friction + dm
            if j:
                q[:, 2] += z
                q[:, 7:] += rng.normal(0.0, 0.002, q[:, 7:].shape)
                v += rng.normal(0.0, 0.032, v.shape)
            F, _ = sim.linearize(q, v, b["ctrl"], b["steps"], pieces=2 if j else 4)
            result.append(F)
            print("Jacobian", j, flush=True)
    finally:
        sim.m.geom_solref[ids, 0] = time
        sim.m.geom_friction[ids, 0] = friction
    return np.stack(result)


def improve(args):
    started = monotonic()
    cfg = json.loads((args.source / "metrics.json").read_text())
    key = cfg["key"]
    p, doc, base, sim = setup(args.model, key, cfg["tau"], cfg["mu"], args.threads)
    with np.load(args.source / "teacher.npz", allow_pickle=False) as data:
        b = dict(data)
    if len(b["ctrl"]) != len(base["ctrl"]):
        raise ValueError("Refusing to train on an incomplete motion")
    b["rest_gain"] = base["rest_gain"]
    args.out.mkdir(parents=True, exist_ok=False)
    dynamics = modes(sim, b, args.seed, cfg["tau"], cfg["mu"])
    best = -np.inf
    results = []
    # Compare the prior feedback, the optimized feedback and a set of
    # risk-sensitive gains on matched perturbed actuator commands.
    for j, params in enumerate([None, *proposals()]):
        K = base["K"] if params is None else candidate(sim, b, None, dynamics, params)
        value = assess(sim, p.d, p.mot, b, doc, K, args.seed + 12141, args.trials)
        results.append(dict(params=params, index=j, **value))
        if value["score"] > best:
            best = value["score"]
            selected = K.copy()
            winner = j
        print(j, value["stand"], value["score"], winner, round(monotonic() - started, 1), flush=True)
    np.savez_compressed(args.out / "feedback.npz", K=selected.astype("f"))
    report = dict(
        key=key,
        mu=cfg["mu"],
        tau=cfg["tau"],
        config=vars(args),
        winner=winner,
        results=results,
        elapsed=monotonic() - started,
    )
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("solve")
    b = sub.add_parser("improve")
    for s in (a, b):
        s.add_argument("--model", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--threads", type=int, default=2)
    a.add_argument("--key", required=True)
    a.add_argument("--seconds", type=float, default=0.02)
    a.add_argument("--friction", type=float, default=0.55)
    a.add_argument("--horizon", type=int, default=52)
    a.add_argument("--loops", type=int, default=3)
    a.add_argument("--pieces", type=int, default=1)
    a.add_argument("--commit", type=int, default=18)
    a.add_argument("--effort", type=float, default=0.20)
    a.add_argument("--close-gaps", type=int, default=0)
    b.add_argument("--source", type=Path, required=True)
    b.add_argument("--seed", type=int, default=51833)
    b.add_argument("--trials", type=int, default=6)
    opt = parser.parse_args()
    (solve if opt.mode == "solve" else improve)(opt)
