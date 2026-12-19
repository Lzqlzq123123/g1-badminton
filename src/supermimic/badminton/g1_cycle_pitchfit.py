"""Distill a short forward-smash correction from matched route branches.

Select training actions by the nominal plan, independent of measured success.
Re-run each action in closed loop with the depth teacher and retain every
decision, including passes and failures. Save derivative labels separately.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from . import g1_cycle_branches as branches
from .g1_cycle_pitch import VERSION, WIDTH, Teacher


def results(row):
    return np.array(
        [
            row["contact"],
            row["return_stable"],
            row["bilateral_cycle"],
            row["fall"],
            row["max_joint_excess_rad"] > 0.10,
        ],
        dtype=np.int8,
    )


def capture(row):
    seed, zone = row["seed"], row["zone"]
    side = int(row["key"].endswith("_right"))
    p = _players[side]
    policy = branches.Branches(
        _meta[side], seed, _cfg.branches, _cfg.attack_budget, guide=_guides[side]
    )
    p.router = policy
    policy.at = row["rank"]
    watch, sensor = branches.branch_clock(_sensor, _cfg.watch, [row])
    teacher = p.adapter.pitch
    teacher.sample = None
    new = branches.trial(
        p,
        row["key"],
        seed,
        1.0,
        adapter=p.adapter,
        opening=branches.court_feed(p.hand, seed, zone),
        reach=_cfg.reach,
        watch=watch,
        sensor=sensor,
        **_noise,
        extent=_cfg.extent,
        angle=_cfg.yaw,
        motor_noise=_cfg.motor_noise,
        base_depth=_cfg.base_depth,
        base_y=_cfg.base_y,
    )
    if (
        not branches.same_observation(row, new)
        or row["chosen"] != new["chosen"]
        or row.get("step") != new.get("step")
        or not np.array_equal(row["decision_x"], policy.x)
    ):
        raise RuntimeError(f"Mismatched branch {seed}/{policy.at}")
    if (teacher.sample is None or not teacher.sample["active"]) and new.get(
        "outgoing"
    ) != row.get("outgoing"):
        raise RuntimeError(f"Nominal shot mismatch {seed}/{policy.at}")
    if teacher.sample is not None:
        return dict(
            seed=seed,
            rank=policy.at,
            baseline=results(row),
            adjusted=results(new),
            **teacher.sample,
        )


def selected(src, chunks):
    for i in range(chunks):
        filename = src[0] / f"outcomes_{i * src[1]:06}.jsonl.gz"
        with gzip.open(filename, "rt") as h:
            for row in map(json.loads, h):
                vx, _, vz = row["nominal_request"]
                if abs(vx) > 32.0 and vz < 0.0:
                    yield row


def collect(args):
    global _players, _meta, _guides, _cfg, _sensor, _noise
    torch.set_num_threads(1)
    info = json.loads((args.source / "config.json").read_text())
    cfg, options = info["config"], info["collection"]
    _cfg = SimpleNamespace(**options)
    if (
        not _cfg.match_noise
        or not _cfg.compress
        or not _cfg.position_sensor
        or min(args.chunks, args.workers, args.chunk) < 1
        or cfg.get("pitch_policy")
        or cfg.get("pitch_guard")
    ):
        raise ValueError(
            "Expected position-based bootstrap trajectories with matching motor noise"
        )
    _noise = dict(
        starting_noise=cfg["start_noise"],
        initial_speed=cfg["initial_speed"],
        joint_noise=cfg["joint_noise"],
        drag_jitter=cfg["drag_jitter"],
    )
    _sensor = branches.Sensor.options(_cfg)
    cfg["lazy_motions"] = True
    _players, _ = branches.make(branches.settings(cfg), player_class=branches.Motor)
    _guides = [p.router for p in _players]
    _meta = [branches.describe(p.docs) for p in _players]
    for p in _players:
        p.adapter.pitch = Teacher(args.window, collect=True)
    attempts = list(selected((args.source, _cfg.chunk), args.chunks))
    if not attempts or len(set((r["seed"], r["rank"]) for r in attempts)) != len(
        attempts
    ):
        raise ValueError("Need distinct attacking branches")
    settings = dict(
        version=VERSION,
        width=WIDTH,
        window=args.window,
        chunk=args.chunk,
        source=str(args.source),
        source_chunks=args.chunks,
        attempts=len(attempts),
    )
    args.out.mkdir(parents=True, exist_ok=args.resume)
    path = args.out / "config.json"
    if args.resume:
        if json.loads(path.read_text()) != settings:
            raise ValueError("Incompatible depth collection")
    else:
        path.write_text(json.dumps(settings, indent=2))
    t = monotonic()
    seen = actions = 0
    before, after = np.zeros(5, int), np.zeros(5, int)
    print(settings, flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for start in range(0, len(attempts), args.chunk):
            dst = args.out / f"batch_{start:06}.npz"
            end = min(len(attempts), start + args.chunk)
            if not dst.exists():
                samples = [
                    x for x in pool.map(capture, attempts[start:end]) if x is not None
                ]
                if not samples:
                    raise ArithmeticError("No supported arm actions")
                batch = {key: np.stack([s[key] for s in samples]) for key in samples[0]}
                if batch["jac"].shape != (len(samples), 19, 14):
                    raise ValueError("Expected projected contact derivatives")
                temp = dst.with_suffix(".part")
                with temp.open("wb") as h:
                    np.savez_compressed(h, **batch)
                temp.replace(dst)
            with np.load(dst, allow_pickle=False) as z:
                before += z["baseline"].sum(0)
                after += z["adjusted"].sum(0)
                seen += len(z["seed"])
                actions += int(z["active"].sum())
            print(
                end,
                seen,
                actions,
                before.tolist(),
                after.tolist(),
                round(monotonic() - t, 2),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=48)
    parser.add_argument("--resume", action="store_true")
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
