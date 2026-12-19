"""Distil late arm control on states selected from independent court feeds.

Only the deployed controller selects a stroke. A private dynamics teacher
labels that measured state and does not control the physical student.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from .g1_cycle_probe import Projection, learn


class Label(Exception):
    """Stop this roll-out before applying a teacher action."""


class Capture:
    def __init__(self, names, args):
        self.keys = set(names)
        self.window = args.window
        self.args = args

    def observe(self, p, response, j, state):
        a = self.args
        probe = Projection(p, response, j, state, braking=a.braking)
        y = probe.run(np.zeros((1, 14)))[0]
        if abs(y[0]) > 0.04 or y[13] <= 0.5:
            raise Label(None)
        label = learn(
            probe,
            a.loops,
            reg=a.reg,
            damping=a.damping,
            limit=a.limit,
            brake_weight=a.brake_weight,
            speed_slack=a.speed_slack,
        )
        raise Label(dict(name=response.name, tick=j, **label))


def jobs(args):
    # Serve IDs stay disjoint across sides, locations and validation groups.
    return [
        (round_id % 2, args.zones[(round_id // 2) % len(args.zones)], args.seed + round_id)
        for round_id in range(args.trials)
    ]


def sample(item):
    from .g1_cycle_native import trial

    side, zone, seed = item
    p = _players[side]
    cfg = _settings
    rng = np.random.default_rng(seed + 47713)
    try:
        trial(
            p,
            "get71_" + p.hand,
            seed,
            1.0,
            zone=zone,
            watch=cfg.watch,
            sensor=_sensor,
            adapter=p.adapter,
            reach=cfg.reach,
            extent=cfg.extent,
            angle=cfg.yaw,
            motor_noise=cfg.motor_noise,
            drag_jitter=cfg.drag_jitter,
            starting_noise=cfg.start_noise,
            initial_speed=cfg.initial_speed,
            joint_noise=cfg.joint_noise,
            base_depth=rng.uniform(*_args.depth),
            base_y=rng.uniform(*_args.lateral),
        )
    except Label as result:
        row = result.args[0]
        return dict(zone=zone, seed=seed, **row) if row is not None else None
    return None


def collect(args):
    from .g1_cycle_candidates import settings
    from .g1_cycle_match import make
    from .g1_cycle_native import Motor
    from .g1_cycle_sensor import Sensor
    from .g1_fit import native

    global _settings, _players, _sensor, _args
    if min(args.trials, args.chunk, args.workers, args.loops) < 1 or not 2 <= args.window <= 30:
        raise ValueError("Expected positive counts and a 2 to 30 tick window")
    cfg = json.loads(args.config.read_text())["config"]
    if not cfg.get("position_sensor") or not cfg.get("live"):
        raise ValueError("Training requires a live position-only controller")
    cfg.update(recover=None, placement=None, follow=None)
    _settings, _args = settings(cfg), args
    _sensor = Sensor.options(_settings)
    native("g1_cycle_probe")
    _players, _ = make(_settings, player_class=Motor)
    for player in _players:
        # The teacher runs after earlier corrections, before any action
        # at this tick. Do not double-correct a specialized actor.
        player.adapter.correctors.insert(0, Capture(player.names, args))
    args.out.mkdir(exist_ok=args.resume, parents=True)
    record = json.loads(
        json.dumps({k: v for k, v in vars(args).items() if k not in ("workers", "resume")}, default=str)
    )
    record["deployment"] = cfg
    meta = args.out / "config.json"
    if args.resume and json.loads(meta.read_text()) != record:
        raise ValueError("Different collection settings")
    meta.write_text(json.dumps(record, indent=2))
    items = jobs(args)
    counts = Counter()
    t0 = monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for start in range(0, len(items), args.chunk):
            path = args.out / f"samples_{start:06}.npz"
            batch = items[start : start + args.chunk]
            points = [r[2] for r in batch]
            if path.exists():
                with np.load(path) as existing:
                    np.testing.assert_array_equal(existing["points"], points)
                    counts.update(existing["name"].tolist())
                continue
            rows = [row for row in pool.map(sample, batch) if row]
            data = {key: np.stack([r[key] for r in rows]) for key in rows[0]} if rows else dict(name=[])
            counts.update(data["name"])
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, points=points, **data)
            temp.replace(path)
            print(
                start + len(batch),
                len(items),
                sum(counts.values()),
                len(counts),
                round(monotonic() - t0, 2),
                flush=True,
            )
    (args.out / "summary.json").write_text(json.dumps(dict(points=len(items), samples=counts), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--trials", type=int, default=12288)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument(
        "--zones",
        nargs="+",
        default=["deep", "middle", "front", "loft", "loft"],
        choices=["front", "middle", "deep", "loft"],
    )
    p.add_argument("--depth", type=float, nargs=2, default=[2.85, 3.98])
    p.add_argument("--lateral", type=float, nargs=2, default=[-0.78, 0.64])
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--reg", type=float, default=26.0)
    p.add_argument("--limit", type=float, default=0.22)
    p.add_argument("--damping", type=float, default=130.0)
    p.add_argument("--braking", action="store_true")
    p.add_argument("--brake-weight", type=float, default=1.0)
    p.add_argument("--speed-slack", type=float, default=1.0)
    p.add_argument("--resume", action="store_true")
    collect(p.parse_args())
