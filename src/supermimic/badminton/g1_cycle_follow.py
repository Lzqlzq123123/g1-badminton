"""Distil a velocity-dependent release at the end of a fast swing.

The offline teacher tries different elbow braking impulses starting at
the nominal contact tick, using the student's measured joint state.
A single network forward pass sets a short pulse in live play. Neither
the training features nor the deployed actor receive the contact result,
the final pose or the true velocity of the shuttle.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

STEPS = 9
LIMITS = np.array([0.0, 0.08, 0.16, 0.25, 0.35, 0.46, 0.59, 0.73, 0.89, 1.05])
PROFILE = np.array([1.0, 0.78, 0.44, 0.21, 0.08, 0.0, 0.0, 0.0, 0.0])


def elbow_index(hand):
    if hand not in ("left", "right"):
        raise ValueError("Expected a hand")
    return 18 if hand == "left" else 25


def candidates(hand, span, u):
    j = elbow_index(hand)
    us = np.repeat(u[None], len(LIMITS), axis=0)
    us[:, :, j] -= np.outer(LIMITS, PROFILE) * span[j]
    return us


# Relative PD offsets applied to elbow, wrist roll, pitch and yaw.
# Include the original elbow-only candidates and simultaneous braking.
ARM = np.array(
    [[a, 0.0, 0.0, 0.0] for a in LIMITS]
    + [[0.0, *row] for row in np.vstack([np.eye(3) * s for s in (0.16, 0.40, 0.74)])]
    + [[a, s, s, s] for a in (0.0, 0.22, 0.48, 0.84) for s in (0.17, 0.39, 0.70)]
)


def direction(q, v, limits):
    """Move away from the closer joint limit only when it is in reach."""
    delta = 0.031 * np.asarray(v)
    lower = np.minimum(q, q + delta) - limits[:, 0]
    upper = limits[:, 1] - np.maximum(q, q + delta)
    return np.where(np.minimum(lower, upper) < 0.38, np.sign(upper - lower), 0.0)


def wrist_state(p):
    k = elbow_index(p.hand)
    s = slice(k, k + 4)
    return direction(p.d.qpos[7:][s], p.d.qvel[6:][s], p.m.jnt_range[1:][s])


def arm_candidates(hand, span, u, signs):
    k = elbow_index(hand)
    batch = np.repeat(u[None], len(ARM), axis=0)
    batch[:, :, k : k + 4] += PROFILE[None, :, None] * (ARM * signs * span[k : k + 4])[:, None, :]
    return batch


def arm_score(states, lim, hand):
    """Measure signed excursions in both directions and terminal disruption."""
    k = elbow_index(hand)
    arm = slice(k - 3, k + 4)
    angle = states[:, :, 7:36][:, :, arm]
    velocity = states[:, :, 42:71][:, :, arm]
    mid = 0.5 * (angle[:, :-1] + angle[:, 1:]) + 0.00125 * (velocity[:, :-1] - velocity[:, 1:])
    upper = np.maximum(angle[:, 1:], mid).max(1) - lim[arm, 1]
    lower = lim[arm, 0] - np.minimum(angle[:, 1:], mid).min(1)
    margin = np.array([0.005, 0.005, 0.005, 0.042, 0.031, 0.026, 0.024])
    peak = np.maximum(0.0, np.maximum(lower, upper) + margin) / 0.042
    residual = np.linalg.norm(angle[:, -1] - angle[0, -1], axis=1) / 0.25
    speed = np.linalg.norm(velocity[:, -1] - velocity[0, -1], axis=1) / 6.0
    return (
        (peak**2).sum(1)
        + 0.30 * peak.max(1) ** 2
        + 0.18 * residual**2
        + 0.08 * speed**2
        + 0.34 * (ARM**2).sum(1)
    )


def score(states, lim, hand):
    """Trade soft-limit overshoot against disturbed recovery and effort."""
    j = elbow_index(hand)
    arm = slice(j - 3, j + 4)
    q = states[:, 1:, 7:36]
    v = states[:, 1:, 42:71]
    # Include the peak between consecutive command ticks via the midpoint
    # of a cubic Hermite interpolation. The final score comes from a fresh,
    # more densely sampled native rollout including the live contact.
    mid = 0.5 * (states[:, :-1, 7:36] + q) + 0.00125 * (states[:, :-1, 42:71] - v)
    top = np.maximum(q, mid)
    bottom = np.minimum(q, mid)
    excess = np.maximum(top - lim[:, 1], lim[:, 0] - bottom)[:, :, arm]
    worst = np.maximum(0.0, excess.max((1, 2)) + 0.014) / 0.047
    e = np.maximum(0.0, top[:, :, j].max(1) - lim[j, 1] + 0.042) / 0.041
    residual = np.linalg.norm(q[:, -1, arm] - q[0, -1, arm], axis=1) / 0.25
    speed = np.linalg.norm(v[:, -1, arm] - v[0, -1, arm], axis=1) / 6.0
    return e**2 + 0.35 * worst**2 + 0.20 * residual**2 + 0.10 * speed**2 + 0.42 * LIMITS**2


def observe(p, j):
    k = elbow_index(p.hand)
    arm = slice(k - 3, k + 4)
    q = p.d.qpos[7:]
    v = p.d.qvel[6:]
    # These are nominal future control *references* already synthesized
    # before contact. No measurements after the decision enter the vector.
    u = p.u[j : j + 4, arm]
    if len(u) != 4:
        raise ValueError("Missing follow-through commands")
    e = q[k] - p.m.jnt_range[k + 1, 1]
    return np.r_[
        e,
        e + 0.013 * v[k],
        e + 0.027 * v[k],
        v[k],
        float(k == 18),
        q[arm],
        v[arm],
        p.d.qvel[3:6],
        q[12:15],
        v[12:15],
        q[arm] - p.nom[j, 7:][arm],
        v[arm] - p.speed[j, 6:][arm],
        u.ravel(),
    ]


class Label(Exception):
    pass


class Teacher:
    def __init__(self, p, arm=False):
        from .g1_ddp import Model

        self.arm = arm

        self.sim = Model(p.m, p.mot, threads=1)

    def apply(self, p, j):
        x = observe(p, j)
        sl = slice(j, j + STEPS)
        xs = slice(j, j + STEPS + 1)
        ref = np.column_stack((p.nom[xs], p.speed[xs]))
        u = p.u[sl]
        if self.arm:
            signs = wrist_state(p)
            x = np.r_[x, signs]
            batch = arm_candidates(p.hand, self.sim.span, u, signs)
        else:
            batch = candidates(p.hand, self.sim.span, u)
        states, _, _ = self.sim.shoot(
            np.r_[p.d.qpos, p.d.qvel],
            p.d.qacc_warmstart.copy(),
            ref,
            batch,
            np.full(STEPS, 20),
            p.K[sl],
            np.zeros_like(u),
            np.zeros(len(batch)),
            cap=0.6,
        )
        loss = (arm_score if self.arm else score)(states, p.m.jnt_range[1:], p.hand)
        raise Label(x, loss)


class Net(nn.Module):
    def __init__(self, width, units, outputs=1):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.out = nn.Sequential(
            nn.Linear(width, units), nn.SiLU(), nn.Linear(units, units), nn.SiLU(), nn.Linear(units, outputs)
        )

    def forward(self, x):
        return self.out(((x - self.mean) / self.scale).clamp(-5.0, 5.0)).squeeze(-1).sigmoid() * float(
            LIMITS[-1]
        )


class Brake:
    def __init__(self, path, strength):
        model = torch.load(path, map_location="cpu", weights_only=True)
        if model["version"] not in (1, 2) or not 0.0 <= strength <= 1.5:
            raise ValueError("Invalid braking policy")
        self.arm = model["version"] == 2
        self.net = Net(model["width"], model["units"], 4 if self.arm else 1)
        self.net.load_state_dict(model["net"])
        self.net.eval()
        self.strength = strength
        self.names = set(model["keys"])

    @torch.inference_mode()
    def apply(self, p, j):
        x = observe(p, j)
        if self.arm:
            signs = wrist_state(p)
            if not signs.any():
                return
            obs = np.r_[x, signs]
            pulse = self.net(torch.as_tensor(obs[None], dtype=torch.float32))[0].numpy()
            if not np.isfinite(pulse).all():
                raise ArithmeticError("Invalid arm release")
            k = elbow_index(p.hand)
            span = (p.limit / p.kp)[k : k + 4]
            amp = np.clip((pulse - 0.009) * self.strength, 0.0, ARM.max(0))
            p.u[j : j + STEPS, k : k + 4] += np.outer(PROFILE, signs * amp * span)
            return
        if max(x[:3]) < -0.52:
            return
        amp = float(self.net(torch.as_tensor(x[None], dtype=torch.float32))[0])
        if not np.isfinite(amp):
            raise ArithmeticError("Invalid braking command")
        k = elbow_index(p.hand)
        p.u[j : j + STEPS, k] -= (
            min(float(LIMITS[-1]), max(0.0, amp - 0.008) * self.strength) * PROFILE * p.limit[k] / p.kp[k]
        )


def sample(item):
    from .g1_cycle_native import trial

    name, seed = item
    p = _players[name.rsplit("_", 1)[1]]
    rng = np.random.default_rng(seed + 52838)
    try:
        trial(
            p,
            name,
            seed,
            rng.uniform(0.48, 1.84),
            adapter=p.adapter,
            watch=_args.watch,
            sensor=_sensor,
            reach=0.34,
            extent=0.33,
            angle=5.2,
            motor_noise=_args.motor_noise,
            drag_jitter=0.022,
            starting_noise=rng.uniform(0.002, 0.02),
            initial_speed=0.035,
            joint_noise=0.0018,
            subset=np.arange(len(p.names)) == p.names.index(name),
        )
    except Label as result:
        return name, seed, *result.args
    return None


def gather(args):
    from .g1_cycle_candidates import settings
    from .g1_cycle_match import make
    from .g1_cycle_native import Motor
    from .g1_cycle_sensor import Sensor

    global _players, _sensor, _args
    cfg = json.loads(args.config.read_text())["config"]
    cfg.update(recover=None, placement=None, follow=None)
    _args = args
    _sensor = Sensor.options(args)
    players, docs = make(settings(cfg), player_class=Motor)
    if not set(args.keys) <= set(docs):
        raise ValueError("Unknown stroke")
    _players = {p.hand: p for p in players}
    for p in players:
        teacher = p.adapter.follow = Teacher(p, getattr(args, "arm", False))
        teacher.names = set(args.keys)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    record = json.loads(
        json.dumps({k: v for k, v in vars(args).items() if k not in ("resume", "workers")}, default=str)
    )
    record["deployment"] = cfg
    meta = args.out / "config.json"
    if args.resume and record != json.loads(meta.read_text()):
        raise ValueError("Different follow-through settings")
    meta.write_text(json.dumps(record, indent=2))
    items = [
        (k, args.seed + i * len(args.keys) + j) for i in range(args.trials) for j, k in enumerate(args.keys)
    ]
    start = monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for j in range(0, len(items), args.chunk):
            path = args.out / f"follow_{j:06}.npz"
            if args.resume and path.exists():
                continue
            batch = items[j : j + args.chunk]
            rows = [a for a in pool.map(sample, batch) if a]
            if not rows:
                raise ValueError("No valid training shots")
            names, seeds, x, y = [np.stack(a) for a in zip(*rows, strict=True)]
            tmp = path.with_suffix(".new.npz")
            np.savez_compressed(tmp, keys=names, seed=seeds, x=x, cost=y)
            tmp.replace(path)
            print(
                j + len(batch),
                len(items),
                len(rows),
                round(float(np.mean(y.argmin(1) > 0)), 3),
                round(monotonic() - start, 2),
                flush=True,
            )


def fit(args):
    from .g1_cycle_wrist import split

    batches = []
    for folder in args.samples:
        for f in sorted(folder.glob("follow_*.npz")):
            with np.load(f) as a:
                batches.append(dict(a))
    if not batches:
        raise ValueError("No teacher outcomes")
    data = {k: np.concatenate([q[k] for q in batches]) for k in batches[0]}
    x = torch.tensor(data["x"], dtype=torch.float32)
    cost = torch.tensor(data["cost"], dtype=torch.float32)
    val = split(torch.as_tensor(data["seed"]))
    train = torch.where(~val)[0]
    if len(train) < 96 or val.sum() < 12 or not torch.isfinite(x).all() or not torch.isfinite(cost).all():
        raise ValueError("Insufficient independent, finite training samples")
    torch.manual_seed(args.seed)
    arm = cost.shape[1] == len(ARM)
    if cost.shape[1] not in (len(ARM), len(LIMITS)):
        raise ValueError("Unknown follow-through catalog")
    net = Net(x.shape[1], args.units, 4 if arm else 1)
    net.mean.copy_(x[train].mean(0))
    net.scale.copy_(x[train].std(0).clamp_min(0.003))
    actions = torch.tensor(ARM if arm else LIMITS, dtype=torch.float32)
    target = actions[cost.argmin(1)]
    weight = (1.0 + (cost[:, 0] - cost.amin(1)).clamp_max(4.0)).sqrt()

    def loss(ii):
        diff = (net(x[ii]) - target[ii]) ** 2
        return ((diff.sum(-1) if arm else diff) * weight[ii]).mean()

    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.012)
    best = None
    for j in range(args.updates + 1):
        if j % 20 == 0 or j == args.updates:
            with torch.no_grad():
                metric = float(loss(val))
            if best is None or metric < best[0]:
                best = metric, j, deepcopy(net.state_dict())
        if j == args.updates:
            break
        ii = train[torch.randint(len(train), (192,))]
        opt.zero_grad(set_to_none=True)
        err = loss(ii)
        err.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
    net.load_state_dict(best[2])
    with torch.no_grad():
        a = net(x[val])
        near = torch.cdist(a, actions).argmin(1) if arm else (a[:, None] - actions).abs().argmin(1)
        c = cost[val]
        realized = c[torch.arange(len(c)), near]
        report = dict(
            train=len(train),
            held=int(val.sum()),
            epoch=best[1],
            loss=best[0],
            idle=float(c[:, 0].mean()),
            best=float(c.amin(1).mean()),
            prediction=float(realized.mean()),
        )
    args.out.mkdir(exist_ok=False, parents=True)
    torch.save(
        dict(
            net=best[2],
            units=args.units,
            width=x.shape[1],
            version=2 if arm else 1,
            keys=sorted(set(data["keys"].tolist())),
        ),
        args.out / "actor.pt",
    )
    (args.out / "metrics.json").write_text(
        json.dumps(dict(config=vars(args), report=report), indent=2, default=str, allow_nan=False)
    )
    print(report, flush=True)


if __name__ == "__main__":
    from .g1_cycle_sensor import add_options

    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    a = cmd.add_parser("collect")
    a.add_argument("--config", type=Path, required=True)
    a.add_argument("--keys", nargs="+", required=True)
    a.add_argument("--watch", type=int, default=10)
    a.add_argument("--arm", action="store_true", help="Distil elbow and wrist release jointly")
    a.add_argument("--trials", type=int, default=768)
    a.add_argument("--chunk", type=int, default=128)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--resume", action="store_true")
    a.add_argument("--motor-noise", type=float, default=0.9)
    add_options(a)
    h = cmd.add_parser("fit")
    h.add_argument("--samples", type=Path, nargs="+", required=True)
    h.add_argument("--updates", type=int, default=1600)
    h.add_argument("--units", type=int, default=64)
    for sub in (a, h):
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=930141)
    args = p.parse_args()
    (gather if args.action == "collect" else fit)(args)
