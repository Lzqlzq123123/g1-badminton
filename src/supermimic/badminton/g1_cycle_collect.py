"""Collect teacher labels on states visited during two-student rallies.

Teacher branches read the measured state. The collector never changes the
commands entering an exchange. Saved rows are grouped by independent point
so a validation split can keep both players on the same side of the split.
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

from .g1_cycle_match import frames, make, point
from .g1_cycle_native import launched
from .g1_cycle_probe import Projection, learn
from .g1_fit import native


class Collector:
    def __init__(self, args):
        self.keys = set(args.targets)
        self.window = args.window
        self.args = args
        self.rows = []

    def observe(self, p, response, j, state):
        probe = Projection(p, response, j, state)
        lab = learn(
            probe, self.args.loops, reg=self.args.reg, damping=self.args.damping, limit=self.args.limit
        )
        self.rows.append(dict(name=response.name, tick=j, **lab))


def sample(job):
    key, seed, style = job
    rng = np.random.default_rng(seed + 42)
    a = _args
    a.play = style
    a.noise = rng.uniform(0.002, 0.017)
    doc = _docs[key]
    side = int(doc["hand"] == "right")
    homes = [p.starts[0] for p in _players]
    homes[side] = doc["home"]
    coordinates = frames(homes, seed, a)
    if coordinates is not None:
        doc = dict(doc, point=coordinates[side].global_position(doc["point"]))
    initial = launched(doc, seed, rng.uniform(0.48, 1.72), 15)
    _capture.rows = []
    _, info = point(_players, initial, homes, seed, a)
    return seed, info["net_crossings"], [dict(seed=seed, **r) for r in _capture.rows]


def main(a):
    global _players, _docs, _args, _capture
    if a.loops < 1 or a.trials < 1 or a.chunk < 1:
        raise ValueError("Positive loop, trial and chunk counts are required")
    a.out.mkdir(exist_ok=a.resume, parents=True)
    cfg = json.loads(json.dumps({k: v for k, v in vars(a).items() if k != "resume"}, default=str))
    path = a.out / "config.json"
    if a.resume:
        if json.loads(path.read_text()) != cfg:
            raise ValueError("Different collection arguments")
    else:
        path.write_text(json.dumps(cfg, indent=2))
    native("g1_cycle_probe")
    _players, _docs = make(a)
    _args = a
    _capture = Collector(a)
    unknown = (set(a.keys) | set(a.targets)) - set(_docs)
    if unknown:
        raise ValueError(unknown)
    for p in _players:
        p.adapter.correctors.append(_capture)
    jobs = [
        (k, a.seed + i * len(a.keys) + j, a.plays[(i + j) % len(a.plays)])
        for i in range(a.trials)
        for j, k in enumerate(a.keys)
    ]
    total = Counter()
    t = monotonic()
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i in range(0, len(jobs), a.chunk):
            path = a.out / f"samples_{i:06}.npz"
            batch = jobs[i : i + a.chunk]
            if path.exists():
                with np.load(path) as done:
                    np.testing.assert_array_equal(done["points"], [x[1] for x in batch])
                    total.update(done["name"].tolist())
                continue
            rows = list(pool.map(sample, batch))
            combined = [item for _, _, labels in rows for item in labels]
            data = {k: np.stack([q[k] for q in combined]) for k in combined[0]} if combined else dict(name=[])
            total.update(data["name"])
            data.update(points=[x[0] for x in rows], crossings=[x[1] for x in rows])
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(path)
            if combined:
                err = [
                    np.median(np.linalg.norm(data[k][:, 3:6] - data["goal"], axis=1))
                    for k in ("start", "end")
                ]
                print(
                    i + len(batch),
                    sum(total.values()),
                    round(monotonic() - t, 1),
                    np.round(err, 3),
                    dict(total),
                    flush=True,
                )
    (a.out / "summary.json").write_text(json.dumps(dict(points=len(jobs), samples=total), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--policy", type=Path)
    p.add_argument("--reflex", action="append", type=Path)
    p.add_argument("--field", type=Path)
    p.add_argument("--field-scale", type=float, default=0.8)
    p.add_argument("--guard", type=Path)
    p.add_argument("--guard-strength", type=float, default=1.0)
    p.add_argument("--lift-reflex", type=Path)
    p.add_argument("--wrist", type=Path, action="append")
    p.add_argument("--wrist-strength", type=float, default=1.0)
    p.add_argument("--settle", type=float, default=0.0)
    p.add_argument("--extent", type=float, default=0.0)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--targets", nargs="+", required=True)
    p.add_argument("--keys", nargs="+", required=True)
    p.add_argument("--plays", nargs="+", default=["tempo", "pressure", "tempo", "return"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--watch", type=int, default=5)
    p.add_argument("--trials", type=int, default=128)
    p.add_argument("--window", type=int, default=6)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--reg", type=float, default=26.0)
    p.add_argument("--limit", type=float, default=0.22)
    p.add_argument("--damping", type=float, default=130.0)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--duration", type=float, default=12.0)
    p.add_argument("--chunk", type=int, default=96)
    p.add_argument("--reach", type=float, default=0.34)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(
        live=True,
        margin=0.0,
        strength=None,
        field_feedback=0.0,
        field_deadzone=0.0,
        steer=None,
        inverse=None,
        blend=1.0,
    )
    main(p.parse_args())
