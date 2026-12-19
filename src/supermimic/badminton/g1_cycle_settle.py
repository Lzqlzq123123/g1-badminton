"""Refit individual post-impact teachers to brake on a two-foot support.

All trajectories are integrated anew by motor control in the optimizer.
Only the offline distillation examples are changed. The actual landing
still emerges from the measured impulse and free-base dynamics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .g1_cycle_balance import assess, plant
from .g1_ddp import refine_prior, window
from .g1_skills import equilibrium
from .g1_support import install


def anchors(q, v, goal, foot_shifts):
    """Candidate terminal support offsets from a completed simulated landing."""
    goal = np.asarray(goal)
    delta = np.asarray(foot_shifts)
    if (
        q.shape != (36,)
        or v.shape != (35,)
        or goal.shape != (2,)
        or delta.shape != (2, 2)
        or not all(np.all(np.isfinite(x)) for x in (q, v, goal, delta))
    ):
        raise ValueError("Invalid landing state")
    foot = delta.mean(0)
    root = q[:2] - goal
    icp = root + np.sqrt(np.clip(q[2], 0.35, 0.93) / 9.81) * v[:2]
    candidates = np.array(
        [np.zeros(2), foot, root, icp, 0.5 * (foot + icp), 0.5 * (root + icp), 0.7 * foot, 0.8 * icp]
    )
    return candidates / np.maximum(1.0, np.linalg.norm(candidates, axis=1, keepdims=True) / 0.27)


def recalibrate(sim, d, w, b, doc):
    """Choose a landing cost, then refit the last strides from the original prefix."""
    import mujoco

    goal = np.asarray(doc.get("finish_home", doc["home"]))
    q, u = equilibrium(sim.m, w, doc["hand"], goal)

    def soles(pose):
        d.qpos[:] = pose
        mujoco.mj_fwdPosition(sim.m, d)
        return d.geom_xpos[w.foot_capsules, :2].mean(axis=1)

    state = b["q"][-1]
    vel = b["v"][-1]
    deviations = soles(state) - soles(q)
    shifts = anchors(state, vel, goal, deviations)
    centres = goal + shifts
    safe = (
        (np.sign(goal[0]) * centres[:, 0] > 0.48) & (abs(centres[:, 0]) < 7.95) & (abs(centres[:, 1]) < 3.65)
    )
    if not safe.any():
        raise ValueError("No admissible landing area")
    N = 85
    refs = np.tile(np.r_[q, np.zeros(35)], (len(shifts), N + 1, 1))
    refs[:, :, :2] += shifts[:, None, :]
    commands = np.tile(u, (N, 1))
    K = np.tile(b["rest_gain"], (N, 1, 1))
    x, actions, _ = sim.shoot(
        np.r_[state, vel],
        b["warm"][-1],
        refs,
        commands,
        np.full(N, 20),
        K,
        np.zeros_like(commands),
        np.zeros(len(shifts)),
        0.6,
    )
    height = x[:, :, 2].min(1)
    speed = np.linalg.norm(x[:, -20:, 36:39], axis=2).max(1)
    end = np.linalg.norm(x[:, -18:, :2] - centres[:, None, :], axis=2).max(1)
    lean = np.linalg.norm(x[:, -18:, 4:6], axis=2).max(1)
    effort = np.square((actions[:, :24] - commands[:24]) / sim.span).mean((1, 2))
    offset = np.linalg.norm(state[:2] - centres, axis=1)
    score = (
        (speed / 0.20) ** 2
        + (end / 0.06) ** 2
        + (lean / 0.09) ** 2
        + 12.0 * effort
        + (offset / 0.115) ** 2
        + 300.0 * (height < 0.60)
    )
    i = int(np.argmin(np.where(safe, score, np.inf)))
    return dict(
        doc,
        finish_home=centres[i].tolist(),
        support_refit=dict(
            original=goal.tolist(),
            shift=shifts[i].tolist(),
            chosen=i,
            loss=score.tolist(),
            offset=offset.tolist(),
            speed=speed.tolist(),
        ),
    )


def settle(src, out, args):
    b = dict(np.load(src / "control.npz"))
    doc = json.loads((src / "metrics.json").read_text())
    sim, d, w = plant(doc["hand"], args.threads)
    if getattr(args, "fit_support", False):
        doc = recalibrate(sim, d, w, b, doc)
    n = len(b["ctrl"])
    a = max(n - args.adjust, doc["lead"] + 1)
    q, u = equilibrium(sim.m, w, doc["hand"], doc.get("finish_home", doc["home"]))
    total = n + args.extend

    def pad(x, r, stop):
        return np.concatenate([x[:n], np.broadcast_to(r, (stop - n, *r.shape))])

    end = dict(
        q=pad(b["q"], q, total + 1),
        v=pad(b["v"], np.zeros(35), total + 1),
        ctrl=pad(b["ctrl"], u, total),
        steps=np.full(total, 20),
        t=np.arange(total + 1) * 0.01,
        hits=pad(b["hits"], np.zeros(8), total + 1),
        recoil=pad(b["recoil"], np.zeros(35), total),
        K=pad(b["K"], b["rest_gain"], total),
        standing=u,
        rest_gain=b["rest_gain"],
    )
    target = end
    if getattr(args, "center", False):
        # Residual cost from the measured landing to the full neutral pose.
        # The forward solver starts from the last unmodified physical state.
        target = {k: v.copy() for k, v in end.items()}
        first = max(a + 1, n - args.ramp)
        z = np.clip((np.arange(total + 1) - first) / max(1, n - first), 0.0, 1.0)
        weights = z * z * (3.0 - 2.0 * z)
        neutral = q.copy()
        if q[3:7] @ b["q"][-1, 3:7] < 0.0:
            neutral[3:7] *= -1.0
        target["q"][n:] = neutral
        target["q"] += weights[:, None] * (neutral - target["q"])
        target["q"][:, 3:7] /= np.linalg.norm(target["q"][:, 3:7], axis=1, keepdims=True)
        target["v"] *= 1.0 - weights[:, None]
        target["ctrl"] += weights[:-1, None] * (u - target["ctrl"])
    obj = refine_prior(
        sim,
        target,
        effort=args.effort,
        terminal=getattr(args, "terminal", 40.0),
        racket=0.0,
        pose=1.5,
        rate=1.4,
    )
    p = SimpleNamespace(home=q, m=sim.m, mot=w, nom=end["q"], free=total)
    install(SimpleNamespace(p=p, obj=obj, model=sim), args.capture, min(45, args.extend + 10))
    fit = obj
    if getattr(args, "center", False):
        fit = SimpleNamespace(
            X=np.column_stack([end["q"], end["v"]]),
            U=end["ctrl"],
            recoil=obj.recoil,
            t=obj.t,
            steps=obj.steps,
            value=obj.value,
            quadratic=obj.quadratic,
            model=sim,
        )
    best, history = window(
        fit,
        a,
        fit.X[a],
        b["warm"][a],
        total - a,
        args.loops,
        args.pieces,
        initial_gain=end["K"],
        use_bridge=True,
        short_search=fit is obj,
    )
    end["q"][a:] = best["X"][:, :36]
    end["v"][a:] = best["X"][:, 36:]
    end["ctrl"][a:] = best["U"]
    end["K"][a:] = best["K"]
    end["warm"] = np.concatenate([b["warm"][:a], best["warm"]])
    doc = dict(doc, follow=total - doc["lead"])
    scores = assess(sim, d, w, end, doc, end["K"], args.seed, 16)
    doc["braking"] = dict(history=history, scores=scores, begin=a, original=str(src))
    dest = out / src.name
    dest.mkdir(exist_ok=False, parents=True)
    np.savez(dest / "control.npz", **end)
    (dest / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    print(
        src.name,
        history[0],
        history[-1],
        scores,
        np.round(
            [
                np.linalg.norm(end["q"][-1, :2] - q[:2]),
                np.linalg.norm(end["v"][-1, :3]),
                np.linalg.norm(end["q"][-1, 7:] - q[7:]),
            ],
            4,
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skills", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--loops", type=int, default=9)
    p.add_argument("--pieces", type=int, default=2)
    p.add_argument("--capture", type=float, default=350.0)
    p.add_argument("--effort", type=float, default=0.19)
    p.add_argument("--center", action="store_true")
    p.add_argument(
        "--fit-support",
        action="store_true",
        help="Choose a new terminal stance from physical recovery candidates",
    )
    p.add_argument("--terminal", type=float, default=40.0)
    p.add_argument("--ramp", type=int, default=38)
    p.add_argument("--extend", type=int, default=44)
    p.add_argument("--adjust", type=int, default=57)
    p.add_argument("--seed", type=int, default=25341)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    for folder in args.skills:
        settle(folder, args.out, args)
