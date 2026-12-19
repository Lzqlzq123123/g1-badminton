"""Collect starting postures visited in unbroken, two-player exchanges.

Only the start of each booked shot is saved. An independent training launch
will be drawn for this posture. The record never writes to the plant.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .g1_cycle_candidates import settings
from .g1_cycle_match import AthleteStudent, make, point
from .g1_cycle_native import launched


class RecordingStudent(AthleteStudent):
    def initialize(self, *args, **kwargs):
        super().initialize(*args, **kwargs)
        self.rows = []
        self.scheduled = None

    def prepare(self, decision, stroke):
        start = super().prepare(decision, stroke)
        self.scheduled = start, stroke
        return start

    def control(self, k):
        if self.scheduled and k % 20 == 0 and self.scheduled[0] == self.step:
            _, idx = self.scheduled
            self.scheduled = None
            # SupportStarts is tied to a local home. Exclude translated
            # stances whose unshifted shot has a different starting point.
            if not np.any(self.translation):
                self.rows.append(
                    dict(name=self.names[idx], q=self.d.qpos.copy(), v=self.d.qvel.copy(), start=self.step)
                )
        super().control(k)


def exchange(job):
    key, seed = job
    doc = _docs[key]
    homes = [p.starts[0] for p in _players]
    homes[int(doc["hand"] == "right")] = np.array(doc["home"])
    rng = np.random.default_rng(seed * 7)
    _args.noise = rng.uniform(0.002, 0.020)
    gain = rng.uniform(0.4, 3.7)
    for p in _players:
        if p.placement:
            p.placement.gain = gain
    opening = launched(doc, seed, rng.uniform(0.60, 1.51), 15)
    _, info = point(_players, opening, homes, seed, _args)
    rows = [dict(seed=seed, **r) for p in _players for r in p.rows]
    return info["net_crossings"], sorted(rows, key=lambda r: r["start"])


def collect(args):
    global _players, _docs, _args
    cfg = json.loads(args.config.read_text())["config"]
    _args = settings(cfg)
    _players, _docs = make(_args, player_class=RecordingStudent)
    keys = args.keys or _args.keys
    if not keys or not set(keys) <= set(_docs):
        raise ValueError("Unknown opening")
    jobs = [(keys[i % len(keys)], args.seed + i) for i in range(args.trials)]
    args.out.mkdir(exist_ok=args.resume, parents=True)
    record = dict(settings=cfg, keys=keys, seed=args.seed, trials=args.trials, chunk=args.chunk)
    path = args.out / "config.json"
    if args.resume and json.loads(path.read_text()) != record:
        raise ValueError("Incompatible collection")
    path.write_text(json.dumps(record, indent=2))
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for j in range(0, len(jobs), args.chunk):
            path = args.out / f"init_{j:04}.npz"
            if path.exists() and args.resume:
                continue
            batch = list(pool.map(exchange, jobs[j : j + args.chunk]))
            rows = [r for _, z in batch for r in z]
            if not rows:
                raise ValueError("No booked strokes in this batch")
            temp = path.with_suffix(".part.npz")
            np.savez_compressed(temp, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
            temp.replace(path)
            print(j, len(rows), sum(n for n, _ in batch), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Match summary with model paths")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--trials", type=int, default=256)
    p.add_argument("--seed", type=int, default=890021)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    collect(p.parse_args())
