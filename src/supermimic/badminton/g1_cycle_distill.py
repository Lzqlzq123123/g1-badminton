"""Distil late racket corrections for running starts away from the centre.

Generate independent starts, observe the student's own approach and label
the current pose using local teacher rollouts. No branch writes into the
physical robot or changes the observed shuttle.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from . import g1_cycle_sensor as sensing
from .g1_cycle_candidates import settings
from .g1_cycle_match import make
from .g1_cycle_native import Motor, trial
from .g1_cycle_probe import Projection, learn
from .g1_fit import native


class Labeled(Exception):
    pass


class Teacher:
    def __init__(self, args):
        self.keys = set(args.keys)
        self.window = args.window
        self.args = args

    def observe(self, p, response, j, state):
        task = Projection(p, response, j, state, braking=self.args.braking)
        data = learn(
            task,
            self.args.loops,
            reg=self.args.reg,
            damping=self.args.damping,
            limit=self.args.limit,
            brake_weight=self.args.brake_weight,
            speed_slack=self.args.speed_slack,
        )
        raise Labeled(dict(name=response.name, tick=j, **data))


def sample(job):
    key, seed = job
    p = next(s for s in _players if key in s.names)
    rng = np.random.default_rng(seed + 677)
    subset = np.arange(len(p.names)) == p.names.index(key)
    try:
        trial(
            p,
            key,
            seed,
            rng.uniform(0.45, 1.95),
            starting_noise=rng.uniform(0.003, 0.021),
            adapter=p.adapter,
            watch=_watch,
            sensor=_sensor,
            motor_noise=_motor_noise,
            reach=0.34,
            initial_speed=0.037,
            joint_noise=0.0018,
            drag_jitter=0.022,
            extent=0.32,
            angle=5.5,
            subset=subset,
        )
    except Labeled as record:
        return dict(seed=seed, **record.args[0])
    return None


def main(args):
    global _players, _watch, _sensor, _motor_noise
    _watch, _sensor, _motor_noise = args.watch, sensing.Sensor.options(args), args.motor_noise
    if not args.braking and args.brake_weight != 1.0:
        raise ValueError("Braking priority requires --braking")
    if not 0.0 < args.brake_weight <= 16.0 or not 1.0 <= args.speed_slack <= 10.0:
        raise ValueError("Invalid braking priority or speed tolerance")
    if args.loops < 1 or args.trials < 1 or args.chunk < 1:
        raise ValueError("Positive number of trials, chunks and teacher updates required")
    cfg = json.loads(args.config.read_text())["config"]
    cfg.update(
        model=str(args.model),
        law=str(args.law),
        recover=None,
        placement=None,
        footwork=None,
        picker=None,
        policy=args.policy,
        wrist=args.wrist,
    )
    _players, docs = make(settings(cfg), player_class=Motor)
    if not set(args.keys) <= set(docs):
        raise ValueError("Unknown stroke")
    native("g1_cycle_probe")
    for p in _players:
        if any(a.window <= args.window for a in p.adapter.correctors):
            raise ValueError("Supply only preceding student correction stages")
        p.adapter.correctors.append(Teacher(args))
    args.out.mkdir(exist_ok=args.resume, parents=True)
    path = args.out / "config.json"
    record = json.loads(
        json.dumps(
            {k: v for k, v in dict(vars(args), settings=cfg).items() if k not in ("workers", "resume")},
            default=str,
        )
    )
    if args.resume and json.loads(path.read_text()) != record:
        raise ValueError("Different teacher settings")
    path.write_text(json.dumps(record, indent=2))
    items = [
        (key, args.seed + i * len(args.keys) + j)
        for i in range(args.trials)
        for j, key in enumerate(args.keys)
    ]
    started = monotonic()
    print("shots", len(items), flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i in range(0, len(items), args.chunk):
            path = args.out / f"samples_{i:06}.npz"
            if args.resume and path.exists():
                continue
            batch = items[i : i + args.chunk]
            rows = [r for r in pool.map(sample, batch) if r is not None]
            data = {k: np.stack([q[k] for q in rows]) for k in rows[0]} if rows else dict(name=[])
            tmp = path.with_suffix(".part.npz")
            np.savez_compressed(tmp, **data, points=[x[1] for x in batch])
            tmp.replace(path)
            err = (
                [np.median(np.linalg.norm(data[k][:, 3:6] - data["goal"], axis=1)) for k in ("start", "end")]
                if rows
                else []
            )
            print(i + len(batch), len(rows), np.round(err, 3), round(monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+", required=True)
    p.add_argument("--braking", action="store_true")
    p.add_argument("--brake-weight", type=float, default=1.0)
    p.add_argument("--speed-slack", type=float, default=1.0)
    p.add_argument("--policy", type=Path)
    p.add_argument("--motor-noise", type=float, default=0.0)
    p.add_argument("--watch", type=int, default=5)
    sensing.add_options(p)
    p.add_argument("--wrist", type=Path, action="append")
    p.add_argument("--seed", type=int, default=2321752)
    p.add_argument("--trials", type=int, default=192)
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--window", type=int, default=6)
    p.add_argument("--reg", type=float, default=26.0)
    p.add_argument("--damping", type=float, default=130.0)
    p.add_argument("--limit", type=float, default=0.22)
    p.add_argument("--chunk", type=int, default=144)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
