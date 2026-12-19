"""Distil short-horizon contact corrections, split by independent rallies."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Wrist(nn.Module):
    """Bounded local inverse with a linear skip and state-dependent gains."""

    def __init__(self, width, hidden, limit):
        super().__init__()
        self.limit = limit
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        if width not in (112, 114):
            raise ValueError("Unknown contact features")
        self.braking = width == 114
        self.rank = 8 if self.braking else 7
        self.lin = nn.Linear(self.rank, 14, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 14 * self.rank),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    @torch.no_grad()
    def initialize(self, x, y):
        center = x.median(dim=0).values
        center[:7] = 0.0
        width = (x - center).abs().median(dim=0).values * 1.48
        minimum = x.new_tensor(
            [
                0.3,
                0.2,
                0.14,
                0.005,
                0.06,
                0.05,
                2.0,
                0.04,
                0.04,
                0.04,
                0.7,
                0.7,
                0.7,
                0.9,
                0.4,
                0.6,
                0.6,
                0.6,
                0.6,
                0.6,
                0.6,
            ]
            + [0.003] * 3
            + [0.005] * 3
            + [0.013] * 29
            + [0.04] * 3
            + [0.1] * 3
            + [0.3] * 29
            + [0.045] * 21
        )
        if self.braking:
            center[112] = 0.0
            minimum = torch.cat((minimum, x.new_tensor([0.045, 2.0])))
        self.center.copy_(center)
        self.scale.copy_(torch.maximum(width, minimum))
        z = self.residual(((x - self.center) / self.scale).clamp(-4.0, 4.0))
        z = z.double()
        gram = z.T @ z
        gram.diagonal().add_(8.0)
        reg = torch.linalg.solve(gram, z.T @ (y.double() / self.limit).clamp(-0.85, 0.85).atanh())
        self.lin.weight.copy_(reg.T)

    def residual(self, z):
        return torch.cat((z[:, :7], z[:, 112:113]), 1) if self.braking else z[:, :7]

    def forward(self, x):
        z = ((x - self.center) / self.scale).clamp(-4.0, 4.0)
        r = self.residual(z)
        gain = self.gate(z).view(-1, 14, self.rank)
        return self.limit * torch.tanh(self.lin(r) + (gain @ r[:, :, None]).squeeze(2))


def split(seed):
    # The same point can have several decisions from either player.
    # An immutable point ID always places all of them in one partition.
    return (seed.long() * 7919 + 117) % 11 == 0


def load(sets, allowed=None):
    groups = defaultdict(list)
    windows = set()
    limits = set()
    for root in sets:
        cfg = json.loads((root / "config.json").read_text())
        windows.add(cfg["window"])
        limits.add(cfg["limit"])
        for path in sorted(root.glob("samples_*.npz")):
            with np.load(path) as sample:
                names = sample["name"]
                if not len(names):
                    continue
                data = {k: sample[k] for k in ("seed", "x", "teacher", "jac", "loss", "start", "end", "goal")}
            for key in np.unique(names):
                if not allowed or key in allowed:
                    groups[str(key)].append({k: v[names == key] for k, v in data.items()})
    widths = {r["x"].shape[1] for rows in groups.values() for r in rows}
    if len(widths) != 1 or len(windows) != 1 or len(limits) != 1 or not groups:
        raise ValueError("Use labels from matching terminal windows and limits")
    return groups, windows.pop(), limits.pop()


def fit(args, rows, limit):
    data = {k: torch.as_tensor(np.concatenate([z[k] for z in rows]), dtype=torch.float32) for k in rows[0]}
    masks = split(torch.as_tensor(np.concatenate([z["seed"] for z in rows])))
    loss = data["loss"]
    valid = (
        torch.isfinite(loss).all(1)
        & (loss[:, 0] < 14500.0)
        & (data["start"][:, 13] > 0.5)
        & (data["start"][:, 0].abs() < 0.04)
    )
    train = torch.where(valid & ~masks)[0]
    val = torch.where(valid & masks)[0]
    if len(train) < args.minimum or len(val) < 5:
        return None, None
    x, y, jac = data["x"], data["teacher"], data["jac"]
    net = Wrist(x.shape[1], args.hidden, limit)
    net.initialize(x[train], y[train])
    # Give more weight to attainable corrections, keeping hard examples.
    quality = (1.0 / (1.0 + (loss[:, 1] / 9.0) ** 0.55)).clamp(0.13, 1.0)
    quality *= 0.55 + 0.45 * (1.0 - loss[:, 1] / loss[:, 0].clamp_min(1.0e-5)).clamp(0.0, 1.0)

    def cost(index):
        u = net(x[index])
        err = u - y[index]
        dest = (jac[index] @ err[:, :, None]).squeeze(2)
        mismatch = (((dest / 2.0).square() + 1.0).sqrt() - 1.0).mean(1)
        penalty = (err / 0.045).square().mean(dim=1)
        return (quality[index] * (args.sensitivity * mismatch + penalty)).mean()

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.012)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iterations, eta_min=args.lr * 0.06)
    history = []
    best = None
    for i in range(args.iterations + 1):
        if i % 40 == 0 or i == args.iterations:
            with torch.no_grad():
                score = float(cost(val))
            history.append([i, score])
            if best is None or score < best[0]:
                best = score, i, {k: v.detach().clone() for k, v in net.state_dict().items()}
        if i == args.iterations:
            break
        index = train[torch.randint(len(train), (args.batch,))]
        opt.zero_grad(set_to_none=True)
        cost(index).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        decay.step()
    report = dict(
        n=len(x),
        train=len(train),
        val=len(val),
        step=best[1],
        initial=history[0][1],
        loss=best[0],
        history=history,
    )
    return best[2], report


def pool_hands(groups):
    """One policy per arm. A stroke identifier is never an actor input."""
    pool = defaultdict(list)
    for name, rows in sorted(groups.items()):
        hand = name.rsplit("_", 1)[-1]
        if hand not in ("left", "right"):
            raise ValueError("Expected a handed stroke name")
        pool["@" + hand].extend(rows)
    return dict(pool)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(exist_ok=False, parents=True)
    config = json.loads(json.dumps(vars(args), default=str))
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    groups, window, limit = load(args.samples, args.keys)
    if getattr(args, "pool_hands", False):
        groups = pool_hands(groups)
    weights = {}
    records = {}
    for key, rows in sorted(groups.items()):
        item, score = fit(args, rows, limit)
        if item is None:
            print("Insufficient labels", key, flush=True)
            continue
        weights[key] = item
        records[key] = score
        print(
            key,
            score["train"],
            score["val"],
            score["step"],
            round(score["initial"], 4),
            round(score["loss"], 4),
            flush=True,
        )
        tmp = args.out / "checkpoint.tmp"
        torch.save(
            dict(
                config=config,
                version=1,
                window=window,
                limit=limit,
                width=len(item["scale"]),
                weights=weights,
            ),
            tmp,
        )
        tmp.replace(args.out / "policy.pt")
        (args.out / "metrics.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    if not weights:
        raise RuntimeError("No sufficient groups")


class Adjust:
    """One causal forecast and one actor inference per shot. No action search."""

    def __init__(self, path, strength=1.0):
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["version"] != 1:
            raise ValueError("Unknown correction policy")
        self.transfer = saved["width"] == 112
        self.window = saved["window"]
        self.strength = strength
        self.keys = {}
        for name, w in saved["weights"].items():
            net = Wrist(saved["width"], saved["config"]["hidden"], saved["limit"])
            net.load_state_dict(w)
            self.keys[name] = net.eval()

    @torch.inference_mode()
    def observe(self, p, response, j, state):
        from .g1_cycle_probe import Projection

        key = response.name if response.name in self.keys else response.parent
        net = self.keys[key if key in self.keys else "@" + p.hand]
        probe = Projection(p, response, j, state, braking=net.braking)
        y = probe.run(np.zeros((1, 14)))[0]
        if abs(y[0]) > 0.04 or y[13] <= 0.5:
            return
        x = torch.as_tensor(probe.features(y)[None], dtype=torch.float32)
        change = net(x)[0].numpy() * self.strength
        if not np.isfinite(change).all():
            raise ArithmeticError("Corrupt wrist prediction")
        p.u[j : response.stop] += np.einsum("i,ijk->jk", change, probe.modes[:, :-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", type=Path, nargs="+", required=True)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--minimum", type=int, default=64)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--sensitivity", type=float, default=4.0)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--pool-hands", action="store_true", help="Share one model across strokes of the same arm")
    p.add_argument("--iterations", type=int, default=800)
    p.add_argument("--seed", type=int, default=89345)
    train(p.parse_args())
