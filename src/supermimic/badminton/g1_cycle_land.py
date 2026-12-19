"""Improve the student's post-impact feedback on its own state distribution.

Capture free-body states a few ticks after the planned strike, including
misses. Explore phase-specific feedback gains on short MuJoCo branches.
Only the gains are distilled. A branch contributes no hits, running distance
or complete-cycle successes to the benchmark.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch

from .g1_cycle import Cycle
from .g1_cycle_balance import candidate, plant
from .g1_cycle_native import Motor, trial
from .g1_cycle_reach import Response

# Around the learned nominal controller, two alternative stochastic LQR
# laws, horizontal error/capture point, attitude, legs, trunk and arm gains.
SIGMA = np.array([0.29, 0.28, 0.26, 0.067, 0.14, 0.12, 0.13, 0.12, 0.13])
LOW = np.array([-0.48, -0.48, -0.82, -0.25, -0.36, -0.31, -0.37, -0.45, -0.43])
HIGH = np.array([1.0, 1.0, 0.58, 0.25, 0.5, 0.45, 0.48, 0.54, 0.53])


class Snapshot(Exception):
    pass


class Sensor(Response):
    def observe(self, p, j, state):
        if j == self.tick:
            raise Snapshot(np.r_[p.d.qpos, p.d.qvel, p.d.qacc_warmstart], p.nom[j, :2].copy())
        super().observe(p, j, state)


def capture(job):
    name, seed = job
    a = _skills[name]
    p = _players[a.hand]
    rng = np.random.default_rng(seed + 31)
    level = rng.uniform(0.53, 1.68)

    # The capture time includes any waiting period chosen by the scheduler.
    class Tap(Sensor):
        def reset(self, p, i, delay, forecast, desired):
            if p.names[i] != name:
                raise Snapshot(None, None)
            super().reset(p, i, delay, forecast, desired)
            self.tick = delay + a.start

    sensor = Tap.__new__(Tap)
    sensor.__dict__.update(_sensor.__dict__)
    try:
        trial(
            p,
            name,
            seed,
            level,
            starting_noise=rng.uniform(0.005, 0.031),
            adapter=sensor,
            extent=0.62,
            angle=7.0,
            watch=_options.watch,
            reach=_options.reach,
            drag_jitter=_options.drag_jitter,
            initial_speed=_options.initial_speed,
            joint_noise=_options.joint_noise,
        )
    except Snapshot as snap:
        z, anchor = snap.args
        if z is not None:
            # A change of world origin in a scratch branch. Never applied to
            # the physical instance or exported as a deployment operation.
            z[:2] -= anchor - a.ref[0, :2]
            if np.linalg.norm(z[:3] - a.ref[0, :3]) < 0.22 and z[2] > 0.46:
                return z
    return None


def phases(since):
    """Air, impact absorption and braking, with smooth transitions."""
    blend = np.clip((since + 6.0) / 9.0, 0.0, 1.0)
    release = np.clip((since - 17.0) / 16.0, 0.0, 1.0)
    return np.column_stack([1.0 - blend, blend - release, release])


@dataclass
class Skill:
    hand: str
    src: Path
    start: int
    n: int
    ref: np.ndarray
    u: np.ndarray
    gains: np.ndarray
    bank: np.ndarray
    blend: np.ndarray
    limits: np.ndarray

    def law(self, theta):
        w = (self.blend @ theta.reshape(3, -1))[:, :, None, None]
        K = self.gains.copy()
        x = K[: self.n]
        x += w[:, 0] * self.bank[0] + w[:, 1] * self.bank[1]
        x[:, :, 35:37] += x[:, :, :2] * w[:, 3]
        x[:, :, :2] *= 1.0 + w[:, 2]
        x[:, :, 3:6] *= 1.0 + w[:, 4]
        x[:, :, 38:41] *= 1.0 + w[:, 5]
        x[:, :12] *= 1.0 + w[:, 6]
        x[:, 12:15] *= 1.0 + w[:, 7]
        x[:, 15:] *= 1.0 + w[:, 8]
        return K


def load(folder, cache, args):
    b = dict(np.load(folder / "control.npz"))
    doc = json.loads((folder / "metrics.json").read_text())
    hand = doc["hand"]
    sim, d, w = plant(hand)
    p = _players[hand]
    total = len(b["ctrl"])
    point = doc["lead"]
    start = point + args.lag
    n = total - start
    scene = folder.name
    dynamic = np.concatenate([np.load(cache / (scene + ".npy"))[None], np.load(cache / (scene + "_e.npy"))])
    norm = np.abs(dynamic).max((2, 3))
    ii, jj = np.where(norm > 600.0)
    dynamic[ii, jj] = dynamic[norm[:, jj].argmin(0), jj]
    bank = []
    for config in (
        (0.26, 0.69, 0.05, 1.0, 1.0, 2.4, 40.0, 0.0),
        (0.135, 0.94, 0.28, 1.4, 0.75, 3.35, 48.0, 0.0),
    ):
        alt = candidate(sim, b, doc, dynamic, config)
        bank.append((alt - b["K"])[start:])
    land = start
    for j in range(start, total):
        d.qpos[:] = b["q"][j]
        mujoco.mj_fwdPosition(sim.m, d)
        if w.sole_clearance(d).min() < 0.002:
            land = j
            break
    p.reserve(p.names.index(scene), 0, 50)
    ref = np.column_stack([p.nom[start:], p.speed[start:]])
    return Skill(
        hand,
        folder,
        start,
        n,
        ref,
        p.u[start:].copy(),
        p.K[start:].copy(),
        np.stack(bank),
        phases(np.arange(start, total) - land),
        sim.m.jnt_range[1:].copy(),
    )


def rollout(job):
    name, theta, starts = job
    skill = _skills[name]
    sim = plant(skill.hand)[0]
    u = skill.u
    ctrl = skill.law(theta)
    x = []
    for z in starts:
        out = sim.shoot(
            z[:71], z[71:], skill.ref, u, np.full(len(u), 20), ctrl, np.zeros_like(u), np.zeros(1), cap=0.60
        )
        x.append(out[0][0])
    a = np.stack(x)
    dev = np.linalg.norm(a[:, :, :3] - skill.ref[None, :, :3], axis=2)
    xy = dev[:, -1]
    peak = dev.max(1)
    speed = np.linalg.norm(a[:, -11:, 36:39], axis=2).max(1)
    tilt = np.linalg.norm(a[:, -11:, 4:6], axis=2).max(1)
    excess = np.maximum(a[:, :, 7:36] - skill.limits[:, 1], skill.limits[:, 0] - a[:, :, 7:36]).max((1, 2))
    fall = (a[:, :, 2].min(1) < 0.33) | (np.linalg.norm(a[:, :, 4:6], axis=2).max(1) > 0.64)
    stable = (~fall) & (xy < 0.24) & (speed < 0.41) & (tilt < 0.17)
    value = 3.8 * stable - 1.9 * fall + 1.27 / (1.0 + (peak / 0.08) ** 2) + 1.03 / (1.0 + (speed / 0.12) ** 2)
    value += 0.70 / (1.0 + (xy / 0.045) ** 2) + 0.68 / (1.0 + (excess.clip(min=0.0) / 0.045) ** 2)
    value += 0.65 * np.mean(1.0 / (1.0 + np.square(dev / 0.083)), axis=1)
    return np.array([value.mean(), stable.mean(), fall.mean(), np.median(peak), np.median(speed)])


def train(args):
    global _players, _skills, _sensor, _options
    _options = args
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    model, goals = Cycle.load(args.model)
    _players = {hand: Motor(model, goals, hand) for hand in ("left", "right")}
    _sensor = Sensor(args.law)
    _sensor.load_options(args)
    if _sensor.guard is not None and args.lag < 12 - _sensor.guard.lead:
        raise ValueError("Branch must start after the guard pulse ends")
    config = json.loads((args.model.parent / "config.json").read_text())
    folders = {Path(k).name: Path(k) for k in config["skills"]}
    _skills = {k: load(folders[k], args.cache, args) for k in args.keys}
    rng = np.random.default_rng(args.seed)
    t = monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        states = {}
        for i, key in enumerate(args.keys):
            first = args.seed + 32000 * i
            jobs = ((key, j) for j in range(first, first + args.trials))
            batch = np.stack([s for s in pool.map(capture, jobs) if s is not None])
            states[key] = batch
            if len(batch) < args.validation + args.sample:
                raise RuntimeError(f"Too few post-strike states for {key}")
            print(key, len(batch), round(monotonic() - t, 1), flush=True)
        np.savez_compressed(args.out / "samples.npz", **states)
        shape = (len(args.keys), 3, len(SIGMA))
        mean = np.zeros(shape)
        std = np.broadcast_to(SIGMA, shape).copy()
        best = [mean.copy()]
        for it in range(args.generations + 1):
            final = it == args.generations
            if final:
                theta = np.stack(best, axis=1)
            else:
                theta = (
                    rng.normal(size=(shape[0], args.population, *shape[1:])) * std[:, None] + mean[:, None]
                )
                theta = theta.clip(LOW, HIGH)
                theta[:, 0] = 0.0
                theta[:, 1] = mean
                theta[:, 2] = best[-1]
            jobs = []
            for i, key in enumerate(args.keys):
                selected = states[key][: args.validation] if final else states[key][args.validation :]
                if not final:
                    selected = rng.choice(selected, args.sample, replace=False, axis=0)
                jobs.extend((key, x, selected) for x in theta[i])
            stats = np.stack(list(pool.map(rollout, jobs))).reshape(*theta.shape[:2], -1)
            rank = np.argsort(-stats[:, :, 0], axis=1)
            rows = np.arange(shape[0])[:, None]
            elite = theta[rows, rank[:, : args.elites]]
            mean = 0.21 * mean + 0.79 * elite.mean(1)
            std = np.maximum(0.19 * SIGMA, 0.7 * elite.std(1) + 0.22 * std)
            best.append(elite[:, 0])
            record = dict(keys=args.keys, theta=theta.tolist(), results=stats.tolist(), ranking=rank.tolist())
            (args.out / f"g{it:03}.json").write_text(json.dumps(record, allow_nan=False))
            print(
                it,
                round(monotonic() - t, 2),
                np.round(stats[:, 0, 1], 3),
                np.round(stats[rows[:, 0], rank[:, 0], 1], 3),
                flush=True,
            )
        for i, key in enumerate(args.keys):
            a = _skills[key]
            p = args.out / key
            p.mkdir()
            data = dict(np.load(a.src / "control.npz"))
            row = rank[i, 0]
            data["K"][a.start :] = a.law(theta[i, row])[: a.n]
            np.savez(p / "control.npz", **data)
            doc = json.loads((a.src / "metrics.json").read_text())
            doc["landing_policy"] = dict(
                source=str(a.src),
                selected=int(row),
                baseline=stats[i, 0].tolist(),
                validated=stats[i, row].tolist(),
            )
            (p / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+", required=True)
    p.add_argument("--guard", type=Path)
    p.add_argument("--guard-strength", type=float, default=1.0)
    p.add_argument("--wrist", type=Path, action="append")
    p.add_argument("--wrist-strength", type=float, default=0.9)
    p.add_argument("--reflex", type=Path, action="append")
    p.add_argument("--field", type=Path)
    p.add_argument("--field-scale", type=float, default=0.8)
    p.add_argument("--initial-speed", type=float, default=0.0)
    p.add_argument("--joint-noise", type=float, default=0.0)
    p.add_argument("--drag-jitter", type=float, default=0.0)
    p.add_argument("--watch", type=int, default=0)
    p.add_argument("--live", action="store_true")
    p.add_argument("--reach", type=float, default=0.235)
    p.set_defaults(steer=None, inverse=None, field_feedback=0.0, field_deadzone=0.0)
    p.add_argument("--lag", type=int, default=6)
    p.add_argument("--seed", type=int, default=343522)
    p.add_argument("--trials", type=int, default=320)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--population", type=int, default=24)
    p.add_argument("--elites", type=int, default=5)
    p.add_argument("--sample", type=int, default=24)
    p.add_argument("--validation", type=int, default=80)
    p.add_argument("--generations", type=int, default=12)
    train(p.parse_args())
