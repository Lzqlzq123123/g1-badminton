"""Matched interventions inside autonomous rallies for policy learning.

Choose the decision number before seeing the result. Both branches start
from the feed, with the same seed, motors, opponent and observation noise.
Change one action only. The rest of both exchanges are closed loop.
No alternative is rolled out during policy execution.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from .g1_cycle_duel import DIRECTIONS, WIDTH
from .g1_cycle_readiness import inputs, outcome


def alternate(logits, actions, physical, rng, *, path_only=False):
    """Choose either another physical approach or a different outgoing request."""
    if len(logits) < 2 or len(logits) != len(actions) or len(physical) != len(logits):
        raise ValueError("Invalid action set")
    base = int(logits.argmax())
    changed = np.asarray([p != physical[base] for p in physical])
    other = np.linalg.norm(actions - actions[base], axis=1) > 0.15
    active = (changed | other) & np.isfinite(logits)
    if path_only:
        route, _, approach = physical[base]
        active &= np.array([(i, step) != (route, approach) for i, _, step in physical])
        active &= logits >= logits[base] - 2.8
    if not active.any():
        return None
    close = active & (logits >= logits[base] - 3.0)
    keep = close if np.any(close) else active
    if (keep & changed).any() and (keep & ~changed).any():
        keep &= changed == (rng.random() < 0.68)
    # Sample among near competitors, independently of the actual outcome.
    ids = np.flatnonzero(keep)
    gap = logits[ids].astype(float)
    weights = np.exp((gap - gap.max()) / 0.83)
    return int(rng.choice(ids, p=weights / weights.sum()))


def attack_alternative(features, logits, rng):
    """Pair an attack with an alternative on the same incoming flight."""
    from .g1_cycle_attack import eligible

    active = eligible(features)
    if logits.shape != active.shape or not np.isfinite(logits).all() or not len(active):
        raise ValueError("Invalid attack logits")
    ids = np.flatnonzero(active != active[logits.argmax()])
    if not len(ids):
        return None
    scores = logits[ids].astype(float)
    if rng.random() < .65:
        return int(ids[scores.argmax()])
    prob = np.exp((scores - scores.max()) / 1.35)
    return int(rng.choice(ids, p=prob / prob.sum()))


def identifiers(selected):
    return [
        (idx, tick, step.name if step else "") for _, tick, idx, _, step, *_ in selected for _ in DIRECTIONS
    ]


def observations(features, logits, prior):
    """Preserve the learned ordering but remove a common logit shift."""
    return np.column_stack(
        (
            features,
            np.maximum(-10.0, logits - logits.max()),
            np.maximum(-12.0, prior - prior.max()),
        )
    ).astype(np.float32)


class Trial:
    def __init__(self, index, seed, *, path_only=False, attack_only=False):
        self.path_only = path_only
        self.attack_only = attack_only
        self.index = index
        self.rng = np.random.default_rng([775613, seed])
        self.state = None
        self.actions = None
        self.reset(False)

    def reset(self, replay):
        self.calls = 0
        self.replay = replay
        self.applied = False

    def __call__(self, p, rival, now, selected, x, priors, logits, request, k):
        self.calls += 1
        if self.calls - 1 != self.index:
            return k
        if k != int(logits.argmax()):
            raise ValueError("Require deterministic policies on the shared prefix")
        physical = identifiers(selected)
        if not self.replay:
            if self.attack_only:
                other = attack_alternative(x, logits, self.rng)
            else:
                other = alternate(logits, request, physical, self.rng, path_only=self.path_only)
            if other is None:
                # On the first pass, seek the first eligible approach from
                # the predetermined tick onward. Never consult later scores.
                if self.path_only or self.attack_only:
                    self.index += 1
                return k
            self.actions = [k, other]
            self.step_change = physical[k] != physical[other]
        # Both physical states are used only for verifying the same branch
        # point. The learning input is exactly the deployed feature vector.
        with torch.inference_mode():
            z = observations(inputs(p, now, selected, x[:, :WIDTH]), logits, priors)
        d = (p.body if p.frame is not None else p).d
        from . import g1_cycle_match as match

        opponent = next(other for other in match._players if other is not p)
        od = (opponent.body if opponent.frame is not None else opponent).d
        compare = (d.qpos, d.qvel, od.qpos, od.qvel, rival, logits, request, z)
        if not self.replay:
            self.state = (now, physical, tuple(v.copy() for v in compare))
            self.x = z[self.actions]
            if self.attack_only:
                self.options = x[self.actions, :WIDTH].copy()
                self.gap = float(logits[k] - logits[self.actions[1]])
            return k
        stamp, routes, first = self.state
        if (
            stamp != now
            or k != self.actions[0]
            or physical != routes
            or not all(np.array_equal(a, b) for a, b in zip(first, compare, strict=True))
        ):
            raise ValueError("Changed state, action set or observation before intervention")
        self.applied = True
        return self.actions[1]


def label(row, index):
    entry = row["decisions"][index]
    if not entry["shot"]:
        raise ValueError("Intervention without a physical action")
    state = outcome(row, index)
    if state is None:
        state = np.full(7, -1.0)
    side = entry["side"]
    progress = max(0, row["nets"] - index)
    won = -1.0 if row["winner"] is None else float(row["winner"] == side)
    long = row["fault"] == "end"
    completed = progress >= 4 and row["stable"] and not long
    side_ok = -1.0 if long else float(row["side_ok"][side])
    return np.r_[state, won, min(4, progress) / 4.0, side_ok, -1.0 if long else float(completed)].astype("f")


def movement(row, index):
    """Retain misses, unstable landings and points with limited motion."""
    from .g1_cycle_attack import forward_jump

    d = row["decisions"][index]
    c = row["cycles"][index] if index < len(row["cycles"]) else {}
    side = d["side"]
    limits = row["motor_audit"][side]
    valid = (
        limits["joint_excess_rad"] <= .1 and limits["self_depth_m"] <= .02
        and limits["ground_depth_m"] <= .04 and row["side_ok"][side]
    )
    ahead = forward_jump(c)
    return np.array([ahead, valid, ahead and valid, bool(c) and c["side"] == side], dtype=np.float32)


def paired(job):
    from . import g1_cycle_match as match

    key, seed, index, path_only, *flags = job
    step = Trial(index, seed, path_only=path_only, attack_only=bool(flags and flags[0]))
    for p in match._players:
        p.duel.intervention = step
    try:
        point = (key, seed, False)
        a = match.run(point)
        if step.actions is None:
            return None
        index = step.index
        step.reset(True)
        b = match.run(point)
        if not step.applied:
            raise ValueError("Alternative was never executed")
        ia, ib = a["decisions"][index], b["decisions"][index]
        if not (
            np.array_equal(ia["state"], ib["state"])
            and ia["side"] == ib["side"]
            and np.array_equal(ia["estimated_state"], ib["estimated_state"])
            and ia["decision_s"] == ib["decision_s"]
            and np.array_equal(a["velocities"][:index], b["velocities"][:index])
        ):
            raise ValueError("Flight prefix changed")
        for event, cmd in zip((ia, ib), step.actions, strict=True):
            if (event["duel_rank"], event["duel_steer"]) != divmod(cmd, len(DIRECTIONS)):
                raise ValueError("A scheduled decision was replaced")
        extra = {}
        if step.attack_only:
            extra = dict(
                option=step.options,
                gap=step.gap,
                movement=np.stack([movement(a, index), movement(b, index)]),
            )
        return dict(
            **extra,
            x=step.x,
            y=np.stack([label(a, index), label(b, index)]),
            seed=seed,
            index=index,
            choice=step.actions,
            side=ia["side"],
            changed=step.step_change,
            shot=[ia["shot"], ib["shot"]],
            nets=[a["nets"], b["nets"]],
        )
    finally:
        for p in match._players:
            del p.duel.intervention


def collect(args):
    from . import g1_cycle_match as match
    from .g1_cycle_bundle import FILES, REPEATED

    cfg = json.loads((args.preset / "summary.json").read_text())["config"]
    if (
        cfg["play"] != "duel"
        or not cfg["position_sensor"]
        or cfg.get("duel_temperature")
        or cfg.get("decision_scale")
        or (getattr(args, "attack_only", False)
            and (not cfg.get("attack_offers") or args.path_only))
        or not 0 < args.chunk <= args.count
        or args.workers < 1
        or args.seed < 0
    ):
        raise ValueError("Require a deterministic measured duel and valid sampler")
    for k in FILES | REPEATED:
        if cfg.get(k):
            cfg[k] = list(map(Path, cfg[k])) if k in REPEATED else Path(cfg[k])
    torch.set_num_threads(1)
    cfg.update(lazy_motions=True, workers=args.workers)
    match._args = SimpleNamespace(**cfg)
    match._goals = json.loads(cfg["test_goals"].read_text())
    match._players, match._docs = match.make(match._args)
    keys = cfg["keys"]
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(
        json.dumps(dict(parameters=vars(args), preset=cfg), default=str, indent=2)
    )
    t = monotonic()
    total = opportunities = changes = later = 0
    rng = np.random.default_rng([1759, args.seed])
    decisions = rng.choice([0, 1, 2, 3, 4, 5], size=args.count, p=[0.11, 0.17, 0.34, 0.19, 0.12, 0.07])
    if args.path_only:
        decisions = rng.choice([0, 1, 2, 3], size=args.count, p=[0.48, 0.13, 0.30, 0.09])
    attack = getattr(args, "attack_only", False)
    if attack:
        decisions = rng.choice([0, 1, 2], size=args.count, p=[.82, .08, .10])
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for start in range(0, args.count, args.chunk):
            jobs = [
                (keys[i % len(keys)], args.seed + i, int(decisions[i]), args.path_only, attack)
                for i in range(start, min(args.count, start + args.chunk))
            ]
            pairs = [z for z in pool.map(paired, jobs) if z is not None]
            if pairs:
                data = {k: np.stack([p[k] for p in pairs]) for k in pairs[0]}
                temp = args.out / f"partial_{start:06}.npz"
                np.savez_compressed(temp, **data)
                temp.rename(args.out / f"pair_{start:06}.npz")
                total += len(pairs)
                changes += int(data["changed"].sum())
                later += int((data["index"] >= 2).sum())
            opportunities += len(jobs)
            stats = dict(
                starts=opportunities,
                pairs=total,
                changed_route=changes,
                returning=later,
                seconds=round(monotonic() - t, 3),
            )
            (args.out / "metrics.json").write_text(json.dumps(stats))
            print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--path-only", action="store_true", help="Require another stroke or preparation step")
    parser.add_argument("--attack-only", action="store_true", help="Compare a reachable fast attack to another choice")
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=59284781)
    collect(parser.parse_args())
