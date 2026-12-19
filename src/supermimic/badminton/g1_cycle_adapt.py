"""Distil a 3-D change in intercept into a full-body motor correction.

Offline each frozen student is differentiated under contacts. We solve
for the response of approach, impact and recovery together. At deployment
only a linear map and a trust region remain, no future state rollouts, no
reference pose edits and no privileged shuttle velocity.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np


def residual_commands(dx, du, K, law, lead, endpoint):
    """Translate a new nominal motion to offsets of the existing controller.

    The nominal controller already corrects both tracking and swing errors.
    Subtract those contributions so it cannot correct the same change twice.
    Both the observed state and the response to a disturbance remain live.
    """
    n = len(du)
    if (du.shape != (n, 29, 3) or dx.shape != (n + 1, 70, 3)
            or K.shape != (n, 29, 70) or endpoint.shape != (7, 3)
            or law.shape[1:] != (29, 77) or not 0 < len(law) <= lead < n):
        raise ValueError("Invalid response shape or strike time")
    if np.any(dx[0]):
        raise ValueError("A motor law must not shift the initial state")
    commands = du - K @ dx[:-1]
    span = slice(lead - len(law), lead)
    commands[span] -= law[:, :, :70] @ dx[span] + law[:, :, 70:] @ endpoint
    if not np.isfinite(commands).all():
        raise ValueError("Nonfinite response")
    return commands


def displacement(error, trust, gain, threshold=0.):
    """Saturate with one multiplier so the requested direction is preserved."""
    delta = np.asarray(error, dtype=float)
    if (delta.shape != (3,) or trust.shape != (3,) or np.any(trust <= 0)
            or not np.isfinite(np.r_[delta, trust, gain, threshold]).all()
            or not 0 <= gain <= 3 or not 0 <= threshold < 1):
        raise ValueError("Invalid intercept change or trust region")
    length = np.linalg.norm(delta)
    if length <= threshold:
        return np.zeros(3)
    d = delta * (gain * (length - threshold) / length)
    return d / max(1., np.linalg.norm(d / trust))


def apply(table, key, commands, error, gain):
    weights = table[key + "_adjust"]
    if weights.shape != commands.shape + (3,):
        raise ValueError("Switching to a policy with a different duration")
    direction = displacement(error, table[key + "_trust"], gain, table.get("deadzone", 0.))
    commands += weights @ direction
    return direction


def response(sim, plan, law, k, jac, dynamics, approach):
    """Three columns of a regulator with a terminal contact and landing cost."""
    from .g1_approach import profile
    from .g1_ddp import refine_prior, riccati

    n = len(plan["ctrl"])
    obj = refine_prior(sim, plan, effort=.32, terminal=55., racket=0., pose=.82, rate=.87)
    H, _ = obj.quadratic(0, obj.X, obj.U, .15)
    H[-17:, :70, :70] += 5. * np.diag(obj.Q)
    gradient = np.zeros((n + 1, 99, 3))
    # For the XY components distribute part of the motion over the run.
    # No vertical command is prescribed to the base, including for a jump.
    profile_xy, radius = profile(plan["q"][:-1, 2], k, 0)
    if radius > 0.:
        for i in range(2):
            gradient[:-1, i, i] = -approach * obj.Q[i] * profile_xy[:, 0]
            gradient[:-1, i + 35, i] = -approach * obj.Q[i + 35] * profile_xy[:, 1]
    # Target centre displacement without asking for additional face speed.
    weight = np.array([.004, .004, .004, .006, .006, .006, .155]) ** -2
    H[k, :70, :70] += jac.T @ (jac * weight[:, None])
    gradient[k, :70] -= jac[:3].T * weight[:3]
    # Prefer alternatives to driving joints that are already near the limit.
    lo, hi = sim.m.jnt_range[1:].T
    distance = np.minimum(plan["q"][:, 7:] - lo, hi - plan["q"][:, 7:])
    mask = np.arange(6, 35)
    H[:, mask, mask] += 1. / np.clip(2. * distance, .038, .45) ** 2
    dx = np.zeros((n + 1, 70, 3))
    du = np.zeros((n, 29, 3))
    for axis in range(3):
        K, b = riccati(dynamics, np.zeros((n, 70)), H, gradient[:, :, axis])
        for step in range(n):
            du[step, :, axis] = K[step] @ dx[step, :, axis] + b[step]
            dx[step + 1, :, axis] = (
                dynamics[step, :, :70] @ dx[step, :, axis] + dynamics[step, :, 70:] @ du[step, :, axis]
            )
    achieved = jac @ dx[k]
    motor = residual_commands(dx, du, plan["K"], law, k, achieved)
    # The controller adds this term to an existing arm command. Bound both
    # the predicted physical perturbation and the net control cancellation.
    limits = np.array([.27, .27, .17])
    for quantity, cap in (
        (du / sim.span[None, :, None], .45),
        (dx[:, 6:35], .31),
        (dx[:, 3:6], .10),
        (dx[:, 35:38], .90),
        (motor / sim.span[None, :, None], .92),
    ):
        limits = np.minimum(limits, cap / np.maximum(1e-6, np.max(abs(quantity), axis=(0, 1))))
    stats = dict(xyz=np.diag(achieved[:3]).tolist(), root=np.diag(dx[k, :3]).tolist(), trust=limits.tolist())
    return motor.astype(np.float32), limits, stats


def compile_one(key):
    from .g1_cycle_balance import plant
    from .g1_cycle_native import synthesize
    from .g1_cycle_reach import endpoints

    task = _docs[key]
    sim, d, _ = plant(task["hand"], 1)
    plan = synthesize(_net, task, sim.m, d)
    k = task["lead"]
    jac = endpoints(sim, d, plan, k)[1]
    dyn = sim.linearize(plan["q"][:-1], plan["v"][:-1], plan["ctrl"], plan["steps"], pieces=3)[0]
    return key, response(sim, plan, _bank[key + "_law"], k, jac, dyn, _approach)


def compile_all(args):
    global _net, _docs, _bank, _approach
    import torch

    from .g1_cycle import Cycle
    from .g1_cycle_banks import load_laws

    if (args.out.exists() or args.out.with_suffix(".json").exists() or not 0 <= args.deadzone < 1.
            or not 0. <= args.approach <= 1.5):
        raise ValueError("Need a new destination and valid adaptation settings")
    torch.set_num_threads(1)
    _net, _docs = Cycle.load(args.model)
    _bank = load_laws(args.law)
    if _bank.get("combined", False):
        raise ValueError("Requires additive local laws")
    _approach = args.approach
    keys = args.keys or list(_docs)
    start = monotonic()
    archive = {"deadzone": args.deadzone}
    reports = {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for i, (key, (motor, trust, stats)) in enumerate(pool.map(compile_one, keys), 1):
            reports[key] = stats
            archive[key + "_adjust"] = motor
            archive[key + "_trust"] = trust
            if i % 25 == 0 or i == len(keys):
                r = np.array([v["trust"] for v in reports.values()])
                print(i, np.median(r, axis=0).round(4), round(monotonic() - start, 2), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("xb") as dest:
        np.savez_compressed(dest, **archive)
    args.out.with_suffix(".json").write_text(json.dumps(dict(settings=vars(args), skills=reports),
                                                       default=str, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--law", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--deadzone", type=float, default=.055)
    parser.add_argument("--approach", type=float, default=.75)
    compile_all(parser.parse_args())
