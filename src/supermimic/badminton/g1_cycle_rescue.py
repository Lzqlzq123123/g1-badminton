"""Teacher and deployable terminal correction for the last 70 ms of a swing.

The teacher sees the same measured local state and free flight as the actor.
It optimizes actuator target offsets in a scratch G1, without modifying any
physics state. No future event or true shuttle velocity supervises the inputs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from .g1_cycle_probe import Projection, overshoot

RADIUS = np.array([0.135, 0.101])


def radius(y):
    return np.linalg.norm(y[..., 1:3] / RADIUS, axis=-1)


def available(y, low=0.939):
    return (radius(y) >= low) & (radius(y) <= 3.0) & (np.abs(y[..., 0]) <= 0.055) & (y[..., 13] >= 2.0)


def cost(y, goal):
    speed = y[:, 3:6] - goal
    axis = goal / max(0.01, np.linalg.norm(goal))
    speed -= 0.8 * (speed @ axis)[:, None] * axis
    weights = 1.0 + np.maximum(0.0, radius(y) - 0.57) * 2.5
    return np.column_stack(
        [
            speed / [1.7, 1.05, 0.87],
            y[:, 1:3] / [0.014, 0.011] * weights[:, None],
            y[:, 0] / 0.002,
            np.minimum(0.0, y[:, 13] - 3.0) / 0.3,
            2.2 * overshoot(y) / 0.023,
        ]
    )


def search(probe, y, loops=7):
    """Damped finite differences for the 14 smooth arm control amplitudes."""
    if not 1 <= loops <= 10:
        raise ValueError("Invalid iteration count")
    h = np.eye(14)
    a = np.zeros(14)
    goal = np.array(probe.goal)
    reg = 10.0
    damp = 14.0

    def loss(yy, u):
        return (cost(yy, goal) ** 2).sum(1) + reg * (u * u).sum(1)

    first = old = loss(y[None], a[None])[0]
    epsilon = 0.007
    for j in range(loops):
        r = cost(y[None], goal)[0]
        delta = np.vstack([a + epsilon * h, a - epsilon * h])
        step = cost(probe.run(delta), goal)
        J = ((step[:14] - step[14:]) / (2 * epsilon)).T.clip(-900, 900)
        if not j:
            initial = J.copy()
        da = np.linalg.solve(J.T @ J + h * (reg + damp), -J.T @ r - reg * a)
        da *= min(1.0, 0.50 / max(1.0e-6, np.linalg.norm(da)))
        cand = np.clip(a + np.array([1.0, 0.52, 0.27, 0.13])[:, None] * da, -0.58, 0.58)
        yy = probe.run(cand)
        costs = loss(yy, cand)
        i = int(costs.argmin())
        if costs[i] >= old:
            break
        a, y, old = cand[i], yy[i], costs[i]
    return dict(loss=np.array([first, old]), end=y, teacher=a, sensitivity=initial)


def improves(start, pred, loss):
    return (
        (loss[..., 0] - loss[..., 1] > 0.1)
        & (np.abs(pred[..., 0]) < 0.006)
        & (radius(pred) < np.minimum(radius(start) - 0.06, 1.05))
    )


def apply(p, j, stop, probe, amplitude):
    if (
        j >= stop
        or amplitude.shape != (14,)
        or not np.isfinite(amplitude).all()
        or np.abs(amplitude).max() > 0.58001
    ):
        raise ValueError("Expected a bounded 14-axis command")
    p.u[j:stop] += np.einsum("i,ijk->jk", amplitude, probe.modes[:, :-1])


def features(probe, y):
    # Include the phase of the arm command and its velocity, which are
    # important near hard motor limits even for the same relative gap.
    start = probe.dof
    arm = slice(start, start + 7)
    dx = probe.x[42 + start : 49 + start]
    return np.r_[
        probe.features(y),
        dx,
        probe.u[0, arm],
        probe.u[probe.window // 2, arm],
        float(probe.hand == "right"),
        radius(y),
        y[1:3] / RADIUS,
    ]


class Captured(Exception):
    pass


class Recorder:
    def __init__(self, window, loops):
        self.window = window
        self.loops = loops

    def observe(self, p, response, j, state):
        if state is None or j != response.end - self.window:
            return
        probe = Projection(p, response, j, state, braking=True)
        y = probe.run(np.zeros((1, 14)))[0]
        if not available(y, 0.63):
            raise Captured(None)
        label = search(probe, y, self.loops)
        raise Captured(
            dict(start=y, goal=probe.goal, features=features(probe, y), name=response.name, **label)
        )


def sample(item):
    from . import g1_cycle_native as native

    try:
        native.run(item)
    except Captured as ex:
        data = ex.args[0]
        if data is not None:
            return dict(seed=item[1], zone=item[-1], **data)
    return None


def collect(args):
    from types import SimpleNamespace

    from . import g1_cycle_native as native
    from .g1_cycle_bundle import FILES, REPEATED

    cfg = json.loads(args.config.read_text())["config"]
    if not cfg.get("position_sensor") or not cfg.get("live") or not cfg.get("policy") or cfg.get("rescue"):
        raise ValueError("Supply a live position-sensing student without the rescue stage")
    if (
        not 2 <= args.window <= 30
        or min(args.workers, args.trials, args.chunk) < 1
        or not 1 <= args.loops <= 10
    ):
        raise ValueError("Invalid sampling request")
    cfg.update(
        keys=["get71_left", "get71_right"],
        levels=[1.0],
        zones=args.zones,
        trials=args.trials,
        workers=args.workers,
        seed=args.seed,
    )
    args.out.mkdir(exist_ok=args.resume, parents=True)
    settings = json.loads(
        json.dumps(
            dict(
                trials=args.trials,
                seed=args.seed,
                window=args.window,
                loops=args.loops,
                chunk=args.chunk,
                zones=args.zones,
                source=cfg,
            ),
            default=str,
        )
    )
    settings["source"].pop("workers", None)
    path = args.out / "config.json"
    if args.resume:
        if json.loads(path.read_text()) != settings:
            raise ValueError("Cannot mix collection settings")
    else:
        path.write_text(json.dumps(settings, indent=2))
    for k in FILES | REPEATED:
        if cfg.get(k):
            cfg[k] = list(map(Path, cfg[k])) if k in REPEATED else Path(cfg[k])
    cfg.pop("workers", None)
    native.prepare(SimpleNamespace(**cfg))
    native._adapter.rescue = Recorder(args.window, args.loops)
    items = [
        (
            cfg["keys"][i % 2],
            args.seed + i,
            1.0,
            cfg["start_noise"],
            None,
            args.zones[(i // 2) % len(args.zones)],
        )
        for i in range(args.trials)
    ]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        start = monotonic()
        total = 0
        for j in range(0, len(items), args.chunk):
            out = args.out / f"samples_{j:06}.npz"
            if not out.exists():
                rows = [d for d in pool.map(sample, items[j : j + args.chunk], chunksize=2) if d is not None]
                columns = (
                    {k: np.stack([d[k] for d in rows]) for k in rows[0]}
                    if rows
                    else {"seed": np.empty(0, int)}
                )
                temp = out.with_suffix(".part")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, **columns)
                temp.replace(out)
            with np.load(out, allow_pickle=False) as z:
                total += len(z["seed"])
            print(min(len(items), j + args.chunk), total, round(monotonic() - start, 1), flush=True)


def examples(sources, prefix=0):
    """Load only complete, grouped on-policy samples; never split the same serve twice."""
    chunks = []
    window = None
    attempted = 0
    ranges = []
    for folder in sources:
        cfg = json.loads((folder / "config.json").read_text())
        if window is None:
            window = cfg["window"]
        if window != cfg["window"]:
            raise ValueError("Mixed correction windows")
        if prefix:
            if not 0 < prefix <= cfg["trials"] or prefix % cfg["chunk"]:
                raise ValueError("Only full contiguous collection chunks can be used")
            cfg["trials"] = prefix
        first = cfg["seed"]
        stop = first + cfg["trials"]
        if any(first < b and a < stop for a, b in ranges):
            raise ValueError("Overlapping launches in data")
        ranges.append((first, stop))
        attempted += cfg["trials"]
        for j in range(0, cfg["trials"], cfg["chunk"]):
            path = folder / f"samples_{j:06}.npz"
            with np.load(path, allow_pickle=False) as f:
                if not len(f["seed"]):
                    continue
                piece = dict(f)
                seeds = piece["seed"]
                if seeds.ndim != 1 or seeds.dtype.kind not in "iu":
                    raise ValueError("Invalid launch identifiers")
                if "turn" in piece:
                    turns = piece["turn"]
                    if turns.shape != seeds.shape or turns.dtype.kind not in "iu" or np.any(turns < 0):
                        raise ValueError("Invalid stroke identifiers")
                else:
                    piece["turn"] = np.full(len(seeds), -1, dtype=np.int64)
                if np.any(
                    (piece["seed"] < cfg["seed"] + j)
                    | (piece["seed"] >= cfg["seed"] + min(j + cfg["chunk"], cfg["trials"]))
                ):
                    raise ValueError("Label outside collection batch")
                chunks.append(piece)
    if not chunks:
        raise ValueError("No wrist examples")
    shared = set(chunks[0]).intersection(*chunks[1:])
    data = {k: np.concatenate([c[k] for c in chunks]) for k in sorted(shared)}
    seed = data["seed"]
    if len(set(zip(seed, data["turn"], strict=True))) != len(seed):
        raise ValueError("Duplicate stroke in same launch")
    for key, dims in {
        "start": (17,),
        "end": (17,),
        "loss": (2,),
        "teacher": (14,),
        "features": (139,),
        "sensitivity": (8, 14),
    }.items():
        if data[key].shape != (len(seed), *dims) or not np.isfinite(data[key]).all():
            raise ValueError("Invalid teacher columns")
    accept = improves(data["start"], data["end"], data["loss"])
    val = seed % 5 == 0
    if not val.any() or val.all():
        raise ValueError("No independent validation groups")
    return data, window, attempted, accept, val


class Adjust(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.map = nn.Sequential(
            nn.Linear(139, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 15),
        )

    def forward(self, x):
        a = self.map(x)
        return 0.58 * a[..., :14].tanh(), a[..., 14]


def objective(net, x, teacher, good, derivative, weight, idx):
    """Match motor commands and their local effect on the measured string plane."""
    a, logit = net(x[idx])
    du = a - teacher[idx]
    mismatch = (du / 0.18).square().mean(-1)
    projected = (derivative[idx] @ du.unsqueeze(-1)).squeeze(-1)
    # Downweight discontinuous crossing times. Train on the directional
    # derivative rather than volumes of unscaled finite differences.
    tracking = (projected / 0.18).square().mean(-1)
    fit = ((mismatch + weight * tracking) * (0.30 + 0.70 * good[idx])).mean()
    return fit + 0.13 * nn.functional.binary_cross_entropy_with_logits(logit, good[idx])


def train(args):
    if (
        min(args.hidden, args.batch, args.epochs, args.members) < 1
        or args.hidden < 16
        or args.sensitivity < 0
    ):
        raise ValueError("Invalid fitting settings")
    torch.set_num_threads(1)
    d, window, n, accept, val = examples(args.samples, args.prefix)
    x = torch.as_tensor(d["features"], dtype=torch.float32)
    mean = x[~val].mean(0)
    std = x[~val].std(0, unbiased=False).clamp_min(1.0e-5)
    z = ((x - mean) / std).clamp(-6.0, 6.0)
    y = torch.as_tensor(d["teacher"], dtype=torch.float32)
    good = torch.as_tensor(accept, dtype=torch.float32)
    J = torch.as_tensor(d["sensitivity"], dtype=torch.float32)
    J = J / J.norm(dim=2, keepdim=True).clamp_min(3.0)
    train_id = torch.from_numpy(np.flatnonzero(~val))
    test_id = torch.from_numpy(np.flatnonzero(val))
    reports = []
    ensemble = []
    predictions = []
    for m in range(args.members):
        torch.manual_seed(args.seed + m * 871)
        net = Adjust(args.hidden)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.012)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.0001)
        best = np.inf
        for epoch in range(args.epochs):
            for idx in train_id[torch.randperm(len(train_id))].split(args.batch):
                loss = objective(net, z, y, good, J, args.sensitivity, idx)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()
            schedule.step()
            with torch.no_grad():
                metrics = objective(net, z, y, good, J, args.sensitivity, test_id)
                if metrics < best:
                    best = float(metrics)
                    at = epoch + 1
                    state = {k: a.clone() for k, a in net.state_dict().items()}
        ensemble.append(state)
        net.load_state_dict(state)
        with torch.no_grad():
            predictions.append(net(z[test_id])[0])
        report = dict(epoch=at, loss=best)
        reports.append(report)
        print(m, report, flush=True)
    estimate = torch.stack(predictions).mean(0)
    active = good[test_id] > 0.5
    if not active.any():
        raise ValueError("No accepted validation labels")

    def rmse(err):
        return float(err[active].square().mean().sqrt())

    result = dict(
        config=vars(args),
        launches=n,
        rows=len(x),
        categories=len(set(d["name"])),
        train=len(train_id),
        valid=len(test_id),
        improvements=int(accept.sum()),
        valid_improvements=int(active.sum()),
        before=rmse(y[test_id]),
        after=rmse(estimate - y[test_id]),
        reports=reports,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(
        dict(
            format="g1_wrist_rescue_1", members=ensemble, window=window, mean=mean, std=std, width=args.hidden
        ),
        args.out / "policy.pt",
    )
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, default=str, allow_nan=False))
    print(result, flush=True)


def verify(probe, start, actions):
    """Use the scratch plant only to reject or select proposed student commands."""
    y = probe.run(actions)
    before = np.sum(cost(start[None], probe.goal) ** 2)
    after = np.sum(cost(y, probe.goal) ** 2, axis=1) + 10.0 * np.sum(actions**2, axis=1)
    valid = improves(start, y, np.column_stack([np.full(len(y), before), after]))
    if not valid.any():
        return None
    return actions[np.argmin(np.where(valid, after, np.inf))]


class Followup:
    """Use the second wrist policy only after this arm has already played.

    This check belongs to the active player. The policy instance may be
    shared, so storing a turn counter on the model would leak across sides.
    """

    def __init__(self, first, again):
        if first.window != again.window:
            raise ValueError("Mismatched wrist control horizons")
        self.window = first.window
        self.first, self.again = first, again

    def observe(self, p, response, j, state):
        actor = self.again if getattr(p, "has_prior_reply", False) else self.first
        return actor.observe(p, response, j, state)


def configure_followup(players, args):
    if not getattr(args, "rescue", None):
        raise ValueError("Follow-up wrist policy requires a first-shot policy")
    later = Rescue(args.followup_rescue, args.rescue_mode, args.rescue_low)
    for p in players:
        actor = p.adapter.rescue
        base = actor.first if isinstance(actor, Followup) else actor
        p.adapter.rescue = Followup(base, later)


class Rescue:
    def __init__(self, path, mode="check", low=0.939):
        if mode not in ("direct", "check", "ensemble") or not 0.6 <= low <= 1.5:
            raise ValueError("Invalid correction mode")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if ck.get("format") != "g1_wrist_rescue_1" or not ck["members"] or not 2 <= ck["window"] <= 30:
            raise ValueError("Unknown rescue checkpoint")
        self.window, self.mode, self.low = ck["window"], mode, low
        self.mean, self.std = ck["mean"], ck["std"]
        self.nets = []
        for member in ck["members"]:
            net = Adjust(ck["width"])
            net.load_state_dict(member)
            self.nets.append(net.eval())

    @torch.inference_mode()
    def command(self, probe, start):
        if not available(start, self.low):
            return None
        x = torch.as_tensor(features(probe, start), dtype=torch.float32)
        z = ((x - self.mean) / self.std).clamp(-6.0, 6.0)
        estimates = [net(z) for net in self.nets]
        y = torch.stack([q[0] for q in estimates]).numpy().astype(float)
        mean = y.mean(0)
        if not np.isfinite(y).all():
            raise ArithmeticError("Nonfinite rescue action")
        if self.mode == "direct":
            return mean if float(torch.stack([q[1] for q in estimates]).mean()) >= 0.0 else None
        choices = (
            mean[None] if self.mode == "check" else np.vstack([mean, y, np.clip(1.30 * mean, -0.58, 0.58)])
        )
        return verify(probe, start, choices)

    def observe(self, p, response, j, state):
        if state is None or j != response.end - self.window:
            return
        probe = Projection(p, response, j, state, braking=True)
        y = probe.run(np.zeros((1, 14)))[0]
        command = self.command(probe, y)
        if command is not None:
            apply(p, j, response.stop, probe, command)
            if getattr(p, "latest", None) is not None:
                p.latest["rescue"] = dict(
                    at=0.01 * j, radius=float(radius(y)), effort=float(np.linalg.norm(command))
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("collect")
    a.add_argument("--config", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--zones", nargs="+", default=["loft", "deep", "loft", "front", "middle", "loft"])
    a.add_argument("--window", type=int, default=7)
    a.add_argument("--loops", type=int, default=7)
    a.add_argument("--chunk", type=int, default=128)
    a.add_argument("--seed", type=int, default=32410562)
    a.add_argument("--trials", type=int, default=12288)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--resume", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--samples", nargs="+", type=Path, required=True)
    t.add_argument("--prefix", type=int, default=0, help="Fit from the first N attempted launches per source")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--seed", type=int, default=29413)
    t.add_argument("--hidden", type=int, default=168)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--epochs", type=int, default=130)
    t.add_argument("--members", type=int, default=4)
    t.add_argument("--sensitivity", type=float, default=0.87)
    options = p.parse_args()
    (collect if options.mode == "collect" else train)(options)
