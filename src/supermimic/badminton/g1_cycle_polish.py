"""Refit run-up, strike and recovery together with contact and actuator costs.

This is an offline teacher improvement step. Its only inputs from the
original demonstrations are the already-fitted motor cycles. Every trial
starts at the original equilibrium and uses the free-base dynamics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from .g1_cycle_balance import assess, plant
from .g1_ddp import BodyCost, refine_prior, window
from .g1_recovery import DriftCost
from .g1_skills import equilibrium
from .g1_support import install


def refit(src, dest, args):
    b = dict(np.load(src / "control.npz"))
    doc = json.loads((src / "metrics.json").read_text())
    sim, d, w = plant(doc["hand"], args.threads)
    n = len(b["ctrl"])
    a = max(0, doc["lead"] + args.start)
    q, _ = equilibrium(sim.m, w, doc["hand"], doc.get("finish_home", doc["home"]))
    obj = refine_prior(
        sim, b, effort=args.effort, terminal=35.0, racket=args.racket, pose=args.pose, rate=args.rate
    )
    obj.body_cost = BodyCost(sim, args.joint, args.ground, args.self_contact, args.slip, limb=0.012)
    obj.drift_cost = DriftCost(args.drift)
    p = SimpleNamespace(home=q, m=sim.m, mot=w, nom=b["q"], free=n)
    install(SimpleNamespace(p=p, obj=obj, model=sim), args.capture, 22)
    best, history = window(
        obj,
        a,
        obj.X[a],
        b["warm"][a],
        n - a,
        args.loops,
        args.pieces,
        initial_gain=b["K"],
        use_bridge=True,
        short_search=True,
    )
    end = {k: r.copy() for k, r in b.items()}
    end["q"][a:] = best["X"][:, :36]
    end["v"][a:] = best["X"][:, 36:]
    end["ctrl"][a:] = best["U"]
    end["K"][a:] = best["K"]
    end["warm"][a:] = best["warm"]
    scores = assess(sim, d, w, end, doc, end["K"], args.seed, 16)
    lim = sim.m.jnt_range[1:]

    def peak(q):
        return float(np.maximum(q[:, 7:] - lim[:, 1], lim[:, 0] - q[:, 7:]).max())

    doc["polish"] = dict(
        history=history,
        scores=scores,
        begin=a,
        original=str(src),
        excess_before=peak(b["q"]),
        excess_after=peak(end["q"]),
    )
    dest.mkdir(exist_ok=False, parents=True)
    np.savez(dest / "control.npz", **end)
    (dest / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    print(
        src.name,
        history[0],
        history[-1],
        scores,
        round(peak(b["q"]), 3),
        round(peak(end["q"]), 3),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skills", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--loops", type=int, default=11)
    p.add_argument("--pieces", type=int, default=2)
    p.add_argument("--capture", type=float, default=215.0)
    p.add_argument("--effort", type=float, default=0.24)
    p.add_argument("--racket", type=float, default=3.0)
    p.add_argument("--joint", type=float, default=2.9)
    p.add_argument("--ground", type=float, default=1.9)
    p.add_argument("--self-contact", type=float, default=2.5)
    p.add_argument("--slip", type=float, default=0.85)
    p.add_argument("--drift", type=float, default=12.0)
    p.add_argument("--start", type=int, default=-500)
    p.add_argument("--pose", type=float, default=1.0)
    p.add_argument("--rate", type=float, default=0.77)
    p.add_argument("--seed", type=int, default=44285)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    start = monotonic()
    for folder in args.skills:
        refit(folder, args.out / folder.name, args)
        print("elapsed", round(monotonic() - start, 2), flush=True)
