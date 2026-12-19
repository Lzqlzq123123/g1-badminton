"""Improve the landing state handed from a fast prep step to a second motion.

Refit the same support, displacement, and duration. All candidates are shot
forward under full dynamics with unchanged initial state, actuator caps and
reference clock. Only the offline costs see an idealized terminal pose.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from .g1_cycle_balance import plant
from .g1_cycle_step import measure_stop
from .g1_ddp import BodyCost, refine_prior, window
from .g1_skills import equilibrium
from .g1_support import install


def rate_stop(stats):
    """Favor consistent entry into the next run, without losing quiet support."""
    x = np.asarray(stats, dtype=float)
    if x.shape != (2, 6) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Need median and p90 pose, speed and drift error")
    unit = np.array([.025, .105, .065, .045, .14, .20])
    return float((0.35 * x[0] + 0.65 * x[1]) @ (1. / unit))


def polish(src, args):
    start = monotonic()
    doc = json.loads((src / "metrics.json").read_text())
    b = dict(np.load(src / "control.npz"))
    n = len(b["ctrl"])
    if doc["motion"] != "step" or n != doc["lead"] + doc["follow"] or not np.all(b["steps"] == 20):
        raise ValueError("Expected a 100 Hz step")
    sim, _, w = plant(doc["hand"], args.threads)
    end, u = equilibrium(sim.m, w, doc["hand"], doc["finish_home"])
    gain = b["rest_gain"]
    X = np.column_stack([b["q"], b["v"]])
    old, good = measure_stop(sim, X, b["ctrl"], b["K"], end, u, gain)
    base = dict(b, hits=np.zeros((n + 1, 8)), recoil=np.zeros((n, 35)))
    obj = refine_prior(sim, base, effort=.38, terminal=args.terminal, racket=0., pose=1., rate=.88)
    obj.body_cost = BodyCost(sim, 3., 2., 2., .91, limb=.012)
    obj.X[-1] = np.r_[end, np.zeros(35)]
    obj.Q[:2] *= 3.0
    obj.Q[35:38] *= 2.5
    install(SimpleNamespace(p=SimpleNamespace(home=end, m=sim.m, mot=w, nom=b["q"], free=n),
                            obj=obj, model=sim), 480., 14)
    # Warm-start from the unmodified solved motor sequence. In particular
    # the new end point only affects objective values and derivatives.
    seed = SimpleNamespace(X=X, U=b["ctrl"], steps=obj.steps, t=b["t"], recoil=obj.recoil,
                           value=obj.value, quadratic=obj.quadratic, model=sim)
    best, hist = window(seed, 0, X[0], np.zeros(35), n, args.loops, 2, reg=.52,
                        initial_gain=b["K"], short_search=True)
    alt, ok = measure_stop(sim, best["X"], best["U"], best["K"], end, u, gain)
    selected = ok and (not good or rate_stop(alt) < rate_stop(old))
    if selected:
        b.update(q=best["X"][:, :36], v=best["X"][:, 36:], ctrl=best["U"], K=best["K"])
    out = args.out / src.name
    out.mkdir()
    doc.update(metrics=(alt if selected else old).tolist(), accepted=selected or good,
               refit=dict(source=str(src), original=old.tolist(), proposal=alt.tolist(),
                          terminal=args.terminal, loops=args.loops, selected=bool(selected), history=hist))
    np.savez_compressed(out / "control.npz", **b)
    (out / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    return src.name, selected, old[1], alt[1], round(monotonic() - start, 2)


def main(args):
    if min(args.workers, args.threads, args.loops) < 1 or not 1. <= args.terminal <= 3000.:
        raise ValueError("Invalid terminal cost or work budget")
    names = [p.name for p in args.skills]
    if not names or len(names) != len(set(names)):
        raise ValueError("Need distinct input steps")
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for key, selected, old, new, elapsed in pool.map(polish, args.skills, [args] * len(names)):
            print(key, selected, old.round(4), new.round(4), elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--terminal", type=float, default=230.)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--loops", type=int, default=23)
    main(parser.parse_args())
