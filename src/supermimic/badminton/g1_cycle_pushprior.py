"""Characterize a frozen step and stroke in isolation, without a live shuttle.

The ranking network can use the average mechanical margins of an option
before reserving it. Rollouts here start from neutral support and do not
access test states, future observations or point outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np


COLUMNS = (
    "known", "air", "bilateral", "opportunity", "travel", "peak", "flight",
    "effort_balance", "overlap", "face_error", "clearance", "body_z", "tilt", "floor",
)
VERSION = "g1_pushprior_1"


def describe(t, q, v, sole, load, strike, face, goal):
    from .g1_audit import jump, propulsion

    n = len(t)
    if (n < 2 or q.shape != (n, 36) or v.shape != (n, 35)
            or sole.shape != (n, 2) or load.shape != (n, 2)
            or not np.allclose(t, np.arange(n) * .005, atol=1.e-9, rtol=0.)
            or not 0. < strike < t[-1] or not all(
                np.isfinite(a).all() for a in (q, v, sole, load, face, goal)
            ) or load.min() < 0.):
        raise ValueError("Expected a finite 200 Hz G1 approach")
    flight = jump(t, sole, strike)
    push = propulsion(t, load, flight)
    start = flight["takeoff_s"]
    i = int(round(200 * (strike if start is None else start)))
    j = int(round(200 * strike))
    travel = np.linalg.norm(q[i, :2] - q[0, :2])
    peak = np.linalg.norm(v[:i+1, :2], axis=1).max()
    left, right = push["left_ns"] or 0., push["right_ns"] or 0.
    ratio = min(left, right) / max(left + right, 1.e-5)
    contact = np.linalg.norm(face - goal)
    airborne = (flight["flight_s"] >= .2 and sole[j].min() > .05)
    both = bool(push["bilateral"])
    fast = peak >= 2. and travel >= .80
    return np.asarray([
        1., airborne, both, airborne and both and fast, travel, peak, flight["flight_s"],
        ratio, push["support_s"] or 0., contact, sole[j].min(), q[j, 2],
        np.linalg.norm(q[j, 4:6]), max(0., -sole[:j+1].min()),
    ], dtype=np.float32)


def lookup(table, x, ids, step, matched):
    """Column zero means no preparatory step. Never alias an unknown step to it."""
    import torch

    if table.ndim != 3 or len(table) < 1 or table.shape[1] < 1:
        raise ValueError("Expected a non-empty stroke and step table")
    rest = (x[:, 37] == 0.) & (x[:, 29:31] == 0.).all(1)
    slot = torch.where(rest, 0, step + 1)
    seen = (ids >= 0) & (ids < len(table)) & (rest | matched) & (slot < table.shape[1])
    values = table[ids.clamp(0, len(table)-1), slot.clamp(0, table.shape[1]-1)]
    return torch.where(seen[:, None], values, 0.)


def index_table(folder, names, steps):
    """Attach the average profile to an existing stroke vocabulary and step geometry."""
    import torch

    index = json.loads((folder / "index.json").read_text())
    if (index.get("version") != VERSION or index.get("columns") != list(COLUMNS)
            or steps.ndim != 2 or steps.shape[1] != 5 or not torch.isfinite(steps).all()
            or len(set(names)) != len(names)):
        raise ValueError("Invalid push-off catalogue")
    motion = {n: i for i, n in enumerate(names)}
    by_step = {"": 0}
    for name, key in index["geometry"].items():
        if not name or len(key) != 4:
            raise ValueError("Expected a signed step geometry")
        matches = (steps[:, :4] - steps.new_tensor(key)).abs().amax(1) < 1.e-5
        if matches.sum().item() != 1:
            raise ValueError(f"Step geometry missing or ambiguous for {name}")
        by_step[name] = int(matches.long().argmax().item()) + 1
    if len(set(by_step.values())) != len(by_step):
        raise ValueError("Duplicate step geometry")
    table = np.zeros((len(names) + 1, len(steps) + 1, len(COLUMNS)), dtype=np.float32)
    seen = set()
    with (folder / "probes.jsonl").open() as stream:
        for line in stream:
            name, step, rows = json.loads(line)
            z = np.asarray(rows, dtype=np.float64)
            if ((name, step) in seen or step not in by_step or not name
                    or z.ndim != 2 or not 1 <= len(z) <= 12 or z.shape[1] != len(COLUMNS)
                    or not np.isfinite(z).all() or not np.isin(z[:, :4], [0., 1.]).all()
                    or not (z[:, 0] == 1).all() or np.abs(z).max() > 1.e3):
                raise ValueError("Invalid or duplicate mechanical probe")
            seen.add((name, step))
            if name in motion:
                table[motion[name], by_step[step]] = z.mean(0)
    if len(seen) != index["pairs"] or not table[..., 0].any():
        raise ValueError("Missing mechanical probes")
    return torch.from_numpy(table)


def measure(p, index, step, rng):
    """Use the physical student's 100 Hz feedback and motor stops, without an impact."""
    import mujoco
    from .g1_cycle_route import before_stroke

    wait = 8
    delay = wait + (0 if step is None else step.ticks)
    p.translation = np.zeros(2)
    p.reserve(index, delay, 40)
    if step is not None:
        before_stroke(p, index, delay, step)
    if rng is not None:
        p.d.qpos[:2] += rng.uniform(-.012, .012, 2)
        p.d.qvel[:3] += rng.normal(0., .02, 3)
        p.d.qpos[7:] += rng.normal(0., .001, 29)
        p.u[wait:wait+4] += (rng.standard_normal((4, 29)) * .014 * p.limit / p.kp)
    hit = delay + p.docs[index]["lead"]
    # The clock crosses the predicted strike and a short landing window.
    n = hit + 36
    t = np.arange(2*n) * .005
    q, v = np.empty((2*n, 36)), np.empty((2*n, 35))
    sole, force = np.empty((2*n, 2)), np.empty((2*n, 2))
    for k in range(2*n):
        if k % 2 == 0:
            p.control(10*k)
        q[k], v[k] = p.d.qpos, p.d.qvel
        mujoco.mj_step(p.m, p.d)
        if k == 2 * hit:
            face = p.d.site_xpos[p.site].copy()
        sole[k] = p.mot.sole_clearance(p.d)
        force[k] = p.mot.loads(p.d)
        mujoco.mj_step(p.m, p.d, nstep=9)
    return describe(t, q, v, sole, force, hit * .01, face, p.plan["hits"][hit, 1:4])


def one(job):
    name, s, seed, trials = job
    p, idx = _players[name]
    option = _steps.get(s)
    if s and (option is None or not option.name.endswith("_" + p.hand)):
        raise ValueError(f"Invalid step {s} for {name}")
    rng = np.random.default_rng(seed)
    rows = [measure(p, idx, option, None if t == 0 else rng) for t in range(trials)]
    return name, s, np.stack(rows)


def step_key(sign, dx, dy, duration):
    return tuple(np.round(np.asarray([sign, dx, dy, duration], dtype=float), 5))


def collect(args):
    from .g1_cycle import Cycle
    from .g1_cycle_brake import JointBrake
    from .g1_cycle_native import Motor
    from .g1_cycle_rank import held_out
    from .g1_cycle_route import load_steps
    from .g1_cycle_runup import RunUp
    import torch

    if (not 1 <= args.trials <= 12 or not 1 <= args.workers <= 48 or args.limit < 0
            or args.seed < 0 or args.minimum < 1):
        raise ValueError("Invalid push-off study dimensions")
    global _players, _steps
    torch.set_num_threads(1)
    net, docs = Cycle.load(args.model)
    runup = RunUp(args.runup) if args.runup else None
    _players, _steps = {}, {}
    by_geometry = {}
    for hand, rows in load_steps(args.footwork).items():
        p = Motor(net, docs, hand, lazy=True)
        p.runup = runup
        p.joint_brake = JointBrake.motor(p, args.gain, args.lead)
        _players.update({key: (p, i) for i, key in enumerate(p.names)})
        for step in rows:
            key = step_key(1 if hand == "left" else -1, *step.offset, .01 * step.ticks)
            if key in by_geometry:
                raise ValueError(f"Ambiguous step feature key {step.name}")
            by_geometry[key] = step.name
            _steps[step.name] = step
    pairs = Counter()
    # Count popular *proposals*, never use whether they succeeded to select them.
    with np.load(args.proposals, allow_pickle=False) as data:
        x, seed, names = data["x"], data["seeds"], data["names"]
        selected = ((x[:, 5] > 1.42) & (x[:, 13] < -.3)
                    & (np.linalg.norm(x[:, 11:14], axis=1) >= 25.) & ~held_out(seed))
        for key, row in zip(names[selected], x[selected], strict=True):
            step = "" if row[37] == 0 else by_geometry[step_key(*row[[0, 29, 30, 37]])]
            pairs[(str(key), step)] += 1
    jobs = [(name, s) for (name, s), count in pairs.most_common() if count >= args.minimum]
    for path in args.include:
        for name in json.loads(path.read_text()):
            p, idx = _players[name]
            jobs += [(name, "")] + [(name, s) for s in _steps if s.endswith("_" + p.hand)]
    jobs = list(dict.fromkeys(jobs))
    if args.limit:
        jobs = jobs[:args.limit]
    if not jobs:
        raise ValueError("Empty mechanical prior")
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    print("pairs", len(jobs), "steps", len(_steps), "motions", len(_players), flush=True)
    clock = monotonic()
    work = [(k, s, args.seed + i, args.trials) for i, (k, s) in enumerate(jobs)]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        with (args.out / "probes.jsonl").open("x") as out:
            for i, (key, step, records) in enumerate(pool.map(one, work), 1):
                print(json.dumps([key, step, records.tolist()], allow_nan=False), file=out, flush=True)
                if i % 64 == 0 or i == len(work):
                    print(i, len(work), round(monotonic() - clock, 2), flush=True)
    geometry = {name: key for key, name in by_geometry.items()}
    (args.out / "index.json").write_text(json.dumps(
        dict(version=VERSION, columns=COLUMNS, pairs=len(work), geometry=geometry),
        allow_nan=False, indent=2,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--footwork", type=Path, nargs="+", required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--include", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runup", type=Path)
    parser.add_argument("--gain", type=float, default=1.)
    parser.add_argument("--lead", type=float, default=.019)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--minimum", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=820411)
    parser.add_argument("--trials", type=int, default=3)
    collect(parser.parse_args())
