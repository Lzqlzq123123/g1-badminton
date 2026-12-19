"""Distil a bank of preparatory steps using free-base G1 dynamics.

The landing position in the inverse problem is a cost. In the forward
test the feet and floating base move solely through joint torques, gravity
and ground reaction. Validate the transition into quiet support too.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .g1_cycle_balance import plant
from .g1_ddp import BodyCost, Objective, riccati, window
from .g1_fit import Solver, Target, optimize
from .g1_skills import equilibrium
from .g1_support import install


def prior(ready, hand, shift, take=26, flight=19, brake=26, wait=11, stride=2.5):
    if hand not in ("left", "right") or min(take, brake) < 14 or not 10 <= flight <= 30 or wait < 5:
        raise ValueError("Invalid support times or hand")
    shift = np.asarray(shift, dtype=float)
    if shift.shape != (2,) or not np.linalg.norm(shift) < 1.3:
        raise ValueError("Expected a short planar displacement")
    n = take + flight + brake + wait
    p = Target.constant(ready, n + 1)
    roll = 1 if hand == "left" else -1
    t = p.t
    t0 = take * 0.01
    a = (take + flight) * 0.01
    end = (take + flight + brake) * 0.01
    dt = a - t0
    T = 1.0 / (dt + 0.5 * (t0 - 0.04 + end - a))
    x = T * (
        0.5 * np.clip(t - 0.04, 0.0, t0 - 0.04) ** 2 / (t0 - 0.04)
        + np.clip(t - t0, 0.0, dt)
        + np.clip(t - a, 0.0, end - a)
        - 0.5 * np.clip(t - a, 0.0, end - a) ** 2 / (end - a)
    )
    p.q[:, :2] += x[:, None] * shift
    h = 0.014
    z = CubicHermiteSpline(
        [0.0, 0.035, 0.55 * t0, t0, a, a + 0.45 * (end - a), end, t[-1]],
        [0.0, 0.0, -0.067, h, h, -0.07, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.905 * dt, -4.905 * dt, 0.0, 0.0, 0.0],
    )(t)
    phase = np.clip((t - t0) / dt, 0.0, 1.0)
    air = np.sin(phase * np.pi) ** 2
    p.q[:, 2] += z
    p.on[take + 1 : take + flight] = 0.0
    p.stride = stride
    p.clearance = np.broadcast_to((air * 0.079)[:, None], p.on.shape).copy()
    p.clearance[p.on > 0.5] = 0.0
    dx = (x - 0.5 + 0.5 * np.cos(phase * np.pi))[:, None] * shift * roll
    bend = -6.0 * (z - air * 0.090 + np.sum(dx**2, axis=1) * 0.67)
    for j in (7, 13):
        p.q[:, j] += 1.55 * dx[:, 0] - 0.52 * bend
        p.q[:, j + 1] -= dx[:, 1] * 1.55
        p.q[:, j + 3] += bend
        p.q[:, j + 4] -= 1.55 * dx[:, 0] + 0.48 * bend
        p.q[:, j + 5] += dx[:, 1] * 1.55
    p.v[1:-1, 6:] = (p.q[2:, 7:] - p.q[:-2, 7:]) / 0.02
    p.v[1:-1, :3] = (p.q[2:, :3] - p.q[:-2, :3]) / 0.02
    return p


def fit(hand, shift, folder, loops=14, threads=2, take=26, flight=19, brake=26, wait=11, stride=2.5):
    start = monotonic()
    sim, d, w = plant(hand, threads)
    m = sim.m
    q, u = equilibrium(m, w, hand, [-3.65 if hand == "left" else 3.65, -0.48])
    p = prior(q, hand, shift, take, flight, brake, wait, stride)
    n = len(p.t) - 1
    end = p.q[-1].copy()
    r, h = optimize(
        Solver(m, w, threads),
        p,
        50,
        (0.05, 0.19, 0.58, 1.35, 2.35),
        verbose=50,
        pinned=3,
        terminal=5,
        release=0.42,
        fix_load=False,
    )
    obj = Objective(
        sim,
        dict(r, t=p.t, hits=p.hits),
        effort=0.26,
        terminal=40.0,
        racket=0.0,
        recoil=False,
        pose=1.4,
        rate=1.24,
    )
    obj.body_cost = BodyCost(sim, 2.0, 1.6, 2.0, 0.7, limb=0.012)
    obj.X[0] = np.r_[q, np.zeros(35)]
    obj.X[-5:] = np.r_[end, np.zeros(35)]
    obj.U[-4:] = u
    player = SimpleNamespace(home=end, m=m, mot=w, nom=p.q, free=n)
    install(SimpleNamespace(p=player, obj=obj, model=sim), 320.0, 16)
    best, hist = window(obj, 0, obj.X[0], np.zeros(35), n, loops, 2, reg=0.58, short_search=True)
    X, U, K = best["X"], best["U"], best["K"]
    F, _ = sim.linearize(q[None], np.zeros((1, 35)), u[None], np.array([20]))
    H = np.diag(np.r_[obj.Q, obj.R])
    gain = riccati(np.repeat(F, 64, axis=0), np.zeros((64, 70)), np.tile(H, (65, 1, 1)), np.zeros((65, 99)))[
        0
    ][0]
    metrics, accept = measure_stop(sim, X, U, K, end, u, gain)
    doc = dict(
        home=q[:2].tolist(),
        finish_home=end[:2].tolist(),
        point=end[:3].tolist(),
        lead=take,
        follow=n - take,
        hand=hand,
        incoming=[0.0] * 3,
        outgoing=[0.0] * 3,
        displacement=shift.tolist(),
        metrics=metrics.tolist(),
        accepted=accept,
        motion="step",
        time=monotonic() - start,
        inverse=h,
        history=hist,
    )
    np.savez(
        folder / "control.npz",
        t=p.t,
        q=X[:, :36],
        v=X[:, 36:],
        ctrl=U,
        K=K,
        steps=obj.steps,
        standing=u,
        rest_gain=gain,
    )
    (folder / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    return folder.name, accept, round(doc["time"], 2), metrics[1]


def measure_stop(sim, X, U, K, end, u, gain):
    """Measure ten complete arrivals, including 430 ms of quiet support."""
    n = len(U)
    # Measure how well subsequent swings can start at the new stance.
    # Include an undisturbed trial, then independent horizontal and joint noise.
    tail = 43
    xref = np.vstack([X[:-1], np.tile(np.r_[end, np.zeros(35)], (tail + 1, 1))])
    uref = np.vstack([U, np.tile(u, (tail, 1))])
    fb = np.concatenate([K, np.tile(gain, (tail, 1, 1))])
    rng = np.random.default_rng(5517)
    errors = []
    for j in range(10):
        init = X[0].copy()
        if j:
            init[:2] += 0.014 * rng.uniform(-1.0, 1.0, 2)
            init[36:38] += 0.06 * rng.uniform(-1.0, 1.0, 2)
            init[7:36] += 0.002 * rng.uniform(-1.0, 1.0, 29)
        x = sim.shoot(
            init, np.zeros(35), xref, uref, np.full(len(uref), 20), fb, np.zeros_like(uref), [0.0], cap=0.6
        )[0][0]
        errors.append(
            [
                np.linalg.norm(x[n, :3] - end[:3]),
                np.linalg.norm(x[n, 36:39]),
                np.max(np.linalg.norm(x[:, :3] - xref[:, :3], axis=1)),
                np.linalg.norm(x[-1, :3] - end[:3]),
                np.linalg.norm(x[-1, 36:39]),
                np.linalg.norm(x[n, 7:36] - end[7:]),
            ]
        )
    metrics = np.quantile(errors, [0.5, 0.9], axis=0)
    accept = bool((metrics[1] < [0.074, 0.34, 0.10, 0.058, 0.19, 0.65]).all())
    return metrics, accept


def solve(item):
    name, hand, shift, args = item
    folder = args.out / name
    folder.mkdir(exist_ok=args.resume, parents=True)
    if (folder / "metrics.json").exists() and args.resume:
        d = json.loads((folder / "metrics.json").read_text())
        if (
            not np.allclose(d["displacement"], shift)
            or d["lead"] != args.take
            or d["follow"] != args.flight + args.brake + args.wait
        ):
            raise ValueError("Step geometry changed")
        return name, d["accepted"], d["time"], d["metrics"][1]
    with (folder / "inverse.log").open("w") as log, redirect_stdout(log):
        return fit(
            hand,
            shift,
            folder,
            args.loops,
            args.threads,
            args.take,
            args.flight,
            args.brake,
            args.wait,
            args.stride,
        )


def examples(args):
    """One example per hand and motion. Keep stationary jumps distinct."""
    if min(args.workers, args.threads, args.directions, args.loops) < 1 or not 0.0 <= args.radius < 1.3:
        raise ValueError("Invalid step geometry or optimizer settings")
    jobs = []
    for hand in ("left", "right"):
        if args.ready:
            for take, flight, brake, wait in (
                (18, 13, 18, 9),
                (20, 15, 21, 10),
                (24, 18, 24, 12),
                (16, 11, 18, 7),
            ):
                opts = argparse.Namespace(
                    **dict(vars(args), take=take, flight=flight, brake=brake, wait=wait)
                )
                jobs.append((f"ready{take}_{hand}", hand, np.zeros(2), opts))
            continue
        if not args.radius:
            jobs.append((f"ready{args.take}_{hand}", hand, np.zeros(2), args))
            continue
        for i in range(args.directions):
            a = 2 * np.pi * i / args.directions
            v = args.radius * np.array([np.cos(a), np.sin(a)])
            name = f"step{round(args.radius * 1000):03}d{i:02}_{hand}"
            jobs.append((name, hand, v, args))
    return jobs


def main(args):
    jobs = examples(args)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for key, accepted, elapsed, errors in pool.map(solve, jobs):
            print(key, int(accepted), round(elapsed, 1), np.round(errors, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--loops", type=int, default=18)
    parser.add_argument("--directions", type=int, default=12)
    parser.add_argument("--ready", action="store_true", help="Train the four stationary split-step timings")
    parser.add_argument("--radius", type=float, default=0.51)
    parser.add_argument("--take", type=int, default=26)
    parser.add_argument("--flight", type=int, default=20)
    parser.add_argument("--brake", type=int, default=26)
    parser.add_argument("--wait", type=int, default=10)
    parser.add_argument("--stride", type=float, default=2.5)
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args())
