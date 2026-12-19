"""Training-only counterfactual launches for the intercept decision.

For each stroke candidate, draw legal opponent launches. Keep the unmodified
outcome, including unstable landings and misses, as a label for the next
routing model. Evaluation and matches always consider every available shot.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from .g1_cycle_match import make
from .g1_cycle_native import Motor, launched, trial


def settings(config):
    values = dict(config)
    for key in (
        "follow",
        "rescue",
        "preference",
        "landing_policy",
        "runup_policy",
        "pitch_policy",
        "windup_policy",
        "clearance_policy",
        "picker",
        "continuation",
        "law",
        "model",
        "policy",
        "field",
        "guard",
        "placement",
        "inverse",
        "steer",
        "lift_reflex",
        "recover",
    ):
        if values.get(key):
            values[key] = Path(values[key])
    for key in ("wrist", "reflex", "footwork"):
        if values.get(key):
            values[key] = [Path(path) for path in values[key]]
    return SimpleNamespace(**values)


def task(item):
    side, idx, seed, opening = item
    p = _players[side]
    rng = np.random.default_rng(seed + 221)
    subset = np.arange(len(p.names)) == idx
    return trial(
        p,
        p.names[idx],
        seed,
        1.0,
        starting_noise=rng.uniform(0.003, 0.019),
        adapter=p.adapter,
        watch=5,
        reach=_args.reach,
        initial_speed=0.027,
        joint_noise=0.0012,
        drag_jitter=0.012,
        subset=subset,
        opening=opening,
    )


def jobs(players, args):
    from .g1_cycle_warp import feeds

    parts = []
    for side, p in enumerate(players):
        for idx, name in enumerate(p.names):
            if args.keys and name not in args.keys:
                continue
            doc = p.docs[idx]
            seed = args.seed + 10000 * (2 * idx + side)
            rng = np.random.default_rng(seed)
            try:
                launches = feeds(doc, args.trials, seed + 222, 1.03, broad=True)[:, :6]
            except ValueError:
                launches = [None] * args.trials
            for j, x in enumerate(launches):
                if x is None or j % 3 == 0:
                    # This draw uses only the nominal neighborhood for
                    # data collection. The scheduler sees the ball instead.
                    x = launched(doc, seed + j, rng.uniform(0.6, 1.80), 15)
                parts.append((side, idx, seed + j, x))
    np.random.default_rng(args.seed).shuffle(parts)
    return parts


def main(args):
    global _players, _args
    _args = args
    cfg = json.loads(args.config.read_text())["config"]
    # The specified document supplies model locations only. Nothing from
    # its evaluation rows is used as labels or launch states.
    cfg.update(
        model=str(args.model),
        law=str(args.law),
        recover=None,
        placement=None,
        footwork=args.footwork,
        policy=None,
    )
    cfg.update(picker=None)
    _players, _ = make(settings(cfg), player_class=Motor)
    items = jobs(_players, args)
    args.out.mkdir(exist_ok=args.resume, parents=True)
    description = args.out / "config.json"
    record = json.loads(
        json.dumps(
            dict(
                settings=cfg,
                arguments={k: v for k, v in vars(args).items() if k not in ("resume", "workers")},
            ),
            default=str,
        )
    )
    if args.resume and json.loads(description.read_text()) != record:
        raise ValueError("Incompatible collection parameters")
    description.write_text(json.dumps(record, indent=2))
    started = monotonic()
    print("launches", len(items), flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for begin in range(0, len(items), args.chunk):
            path = args.out / f"outcomes_{begin:06}.jsonl"
            if path.exists() and args.resume:
                continue
            rows = list(pool.map(task, items[begin : begin + args.chunk]))
            tmp = path.with_suffix(".part")
            tmp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
            tmp.replace(path)
            print(
                begin + len(rows),
                sum(bool(x.get("chosen")) for x in rows),
                sum(bool(x.get("return_stable")) for x in rows),
                round(monotonic() - started, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--footwork", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--seed", type=int, default=8218721)
    p.add_argument("--trials", type=int, default=16)
    p.add_argument("--reach", type=float, default=0.405)
    p.add_argument("--chunk", type=int, default=144)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
