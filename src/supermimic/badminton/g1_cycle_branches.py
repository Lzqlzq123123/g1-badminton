"""Train a route selector by testing alternatives on matching live feeds.

Every attempt starts in support, with the same initial state and identical
observation noise for the branches of one feed. Only ranking changes. The
outcomes and predicted candidates are logged separately. No search over
future outcomes is performed during evaluation.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from .g1_cycle_candidates import settings
from .g1_cycle_match import make
from .g1_cycle_native import SERVES, ZONES, Motor, court_feed, trial
from .g1_cycle_picker import decide, describe
from .g1_cycle_sensor import Sensor


def candidates(cost, goals, seed, count, attack_budget=0, *, guidance=None):
    """Collect a nearby baseline plus exploratory alternatives.

    Oversample a plausible attacking shot from its intended contact height
    and target velocity. Actual contact, propulsion and balance are unknown.
    """
    rng = np.random.default_rng(seed + 478128)
    order = np.argsort(cost, kind="stable")
    ranks = [int(order[0])]
    # The prior sees only forecast features. Keep its action and the
    # nearest option for comparison. Other branches deliberately explore
    # alternatives, including options a learned threshold might reject.
    exploratory = cost - cost.min()
    if guidance is not None and np.isfinite(guidance).any():
        primary = int(np.argmin(np.where(np.isfinite(guidance), guidance, np.inf)))
        if primary != ranks[0]:
            ranks.insert(0, primary)
        exploratory = 0.5 * exploratory + 0.5 * np.where(
            np.isfinite(guidance), guidance - guidance[primary], exploratory + 0.18
        )
    if len(ranks) >= count:
        return ranks[:count]
    if len(order) > 1:
        noise = rng.gumbel(size=len(order))
        scores = noise - 0.95 * exploratory / 0.095
        scores[ranks] = -np.inf
        if attack_budget:
            attack = (
                (goals[:, 5] > 1.42)
                & (goals[:, 13] < -0.3)
                & (np.linalg.norm(goals[:, 11:14], axis=1) >= 25.0)
            )
            available = np.flatnonzero(attack & np.isfinite(scores))
            extra = available[np.argsort(-scores[available])[: min(attack_budget, count - len(ranks))]]
            ranks.extend(extra.tolist())
            scores[extra] = -np.inf
        ranks.extend(np.argsort(-scores)[: min(count, len(order)) - len(ranks)].tolist())
    return ranks


class Branches:
    """Keep the nearest and draw distinct alternatives from the same shortlist."""

    def __init__(self, metadata, seed, count, attack_budget=0, *, guide=None):
        self.guide = guide
        self.metadata = metadata
        self.attack_budget = attack_budget
        self.seed = seed
        self.count = count
        self.at = 0
        self.available = 0
        self.x = None

    def __call__(self, p, ii, js, gap, flights, centres, steps, cost, frame):
        guidance = None
        if self.guide is not None:
            guidance = self.guide(p, ii, js, gap, flights, centres, steps, cost, frame)
        ranks = candidates(
            cost, self.metadata[ii], self.seed, self.count, self.attack_budget, guidance=guidance
        )
        self.available = len(ranks)
        selected = ranks[self.at]
        self.x = decide(self.metadata, p, ii, js, flights, centres, steps, frame)[selected]
        result = np.full(len(ii), np.inf)
        result[selected] = cost[selected]
        return result


def compare(job):
    side, zone, seed = job
    p = _players[side]
    opening = court_feed(p.hand, seed, zone)
    routes = Branches(_meta[side], seed, _cfg.branches, _cfg.attack_budget, guide=_guides[side])
    p.router = routes
    rows = []
    for rank in range(_cfg.branches):
        routes.at = rank
        trial_result = trial(
            p,
            "get71_" + p.hand,
            seed,
            1.0,
            adapter=p.adapter,
            opening=opening,
            reach=_cfg.reach,
            watch=_cfg.watch,
            sensor=_sensor,
            starting_noise=0.012,
            extent=_cfg.extent,
            angle=_cfg.yaw,
            motor_noise=_cfg.motor_noise,
            base_depth=_cfg.base_depth,
            base_y=_cfg.base_y,
        )
        if not trial_result.get("chosen"):
            break
        rows.append(dict(trial_result, zone=zone, rank=rank, decision_x=routes.x.tolist()))
        if rank + 1 >= routes.available:
            break
    return rows


def main(args):
    global _players, _meta, _cfg, _sensor, _guides
    if getattr(args, "refresh", 0):
        raise ValueError("Paired branches require a shared decision clock. Use --refresh 0.")
    if min(args.trials, args.workers, args.branches, args.chunk) < 1 or not 0.0 < args.reach < 1.0:
        raise ValueError("Invalid sampling bounds")
    if not 0 <= args.attack_budget < args.branches:
        raise ValueError("Reserve one route for the nearest candidate")
    cfg = json.loads(args.config.read_text())["config"]
    cfg.update(
        model=str(args.model),
        law=str(args.law),
        picker=str(args.guide) if args.guide else None,
        contact_window=args.contact_window,
        route_policy=None,
        picker_floor=None,
        recover=None,
        placement=None,
        relative_starts=True,
    )
    _cfg = args
    _sensor = Sensor.options(args)
    _players, _ = make(settings(cfg), player_class=Motor)
    _guides = [p.router for p in _players]
    _meta = [describe(p.docs) for p in _players]
    record = json.loads(
        json.dumps(
            dict(
                config=cfg, collection={k: v for k, v in vars(args).items() if k not in ("resume", "workers")}
            ),
            default=str,
        )
    )
    args.out.mkdir(exist_ok=args.resume, parents=True)
    file = args.out / "config.json"
    if args.resume and json.loads(file.read_text()) != record:
        raise ValueError("Collector configuration mismatch")
    file.write_text(json.dumps(record, indent=2))
    jobs = [
        (i % 2, zone, args.seed + 2 * args.trials * j + i)
        for j, zone in enumerate(args.zones)
        for i in range(2 * args.trials)
    ]
    np.random.default_rng(args.seed).shuffle(jobs)
    start = monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for j in range(0, len(jobs), args.chunk):
            path = args.out / f"outcomes_{j:06d}.jsonl"
            if getattr(args, "compress", False):
                path = path.with_suffix(".jsonl.gz")
            if args.resume and path.is_file():
                continue
            batch = jobs[j : j + args.chunk]
            samples = list(pool.map(compare, batch))
            tmp = path.with_suffix(".part")
            with gzip.open(tmp, "wt", compresslevel=3) if path.suffix == ".gz" else tmp.open("w") as out:
                for group in samples:
                    for row in group:
                        out.write(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
            print(
                j + len(batch),
                len(jobs),
                sum(bool(r) for r in samples),
                sum(map(len, samples)),
                round(monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    from .g1_cycle_route import add_start_options
    from .g1_cycle_sensor import add_options

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--guide", type=Path, help="Include the current route policy as a paired branch")
    p.add_argument("--contact-window", type=int, default=0)
    p.add_argument("--zones", nargs="+", choices=SERVES, default=list(ZONES))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=int, default=500)
    p.add_argument("--branches", type=int, default=4)
    p.add_argument(
        "--attack-budget",
        type=int,
        default=0,
        help="Try this many additional high contact actions when feasible",
    )
    p.add_argument("--chunk", type=int, default=96)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--compress", action="store_true", help="Store full simulation records as gzip JSON lines")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=10831981)
    p.add_argument("--watch", type=int, default=9)
    p.add_argument("--reach", type=float, default=0.455)
    p.add_argument("--extent", type=float, default=0.2)
    p.add_argument("--yaw", type=float, default=3.0)
    p.add_argument("--motor-noise", type=float, default=0.4)
    add_start_options(p)
    add_options(p)
    main(p.parse_args())
