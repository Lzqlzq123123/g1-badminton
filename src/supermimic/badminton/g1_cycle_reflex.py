"""A terminal actor trained with counterfactual motor probes.

At the beginning of the swing the policy reads joint encoders, free-base
motion and the estimated shuttle state at impact. It outputs two amplitudes
per hitting-arm joint. Simulated future states and finite differences enter
the training objective only. There is no trajectory search in the actor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .g1_aim import basis


def descriptor(dx, arrival, goal):
    """Relative state and the required change of momentum in world axes."""
    delta = goal - arrival[:, 3:]
    mag = delta.norm(dim=1, keepdim=True).clamp_min(0.01)
    unit = delta / mag
    normal_speed = (unit * arrival[:, 3:]).sum(1, keepdim=True) + mag * 1.06 / 1.72
    return torch.cat([dx, arrival[:, :3], unit, normal_speed, arrival[:, 3:], goal], dim=1)


class Reflex(nn.Module):
    def __init__(self, width, hidden, limit=0.4):
        super().__init__()
        self.limit = limit
        self.register_buffer("offset", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.skip = nn.Linear(width, 14)
        self.body = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 14)
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    @torch.no_grad()
    def initialize(self, x, u):
        # Tiny encoder noise and float rounding must not be amplified.
        center = x.median(dim=0).values
        lower = x.new_tensor(
            np.repeat(
                [0.005, 0.009, 0.015, 0.055, 0.16, 0.38, 0.02, 0.014, 0.35, 0.7, 0.7],
                [3, 3, 29, 3, 3, 29, 3, 3, 1, 3, 3],
            )
        )
        self.offset.copy_(center)
        self.scale.copy_(torch.maximum((x - center).abs().median(dim=0).values * 1.48, lower))
        z = ((x - self.offset) / self.scale).clamp(-4.0, 4.0).double()
        z = torch.cat([z, torch.ones_like(z[:, :1])], dim=1)
        a = z.T @ z
        a.diagonal().add_(10.0)
        b = torch.linalg.solve(a, z.T @ (u.double() / self.limit).clamp(-0.92, 0.92).atanh())
        self.skip.weight.copy_(b[:-1].T)
        self.skip.bias.copy_(b[-1])

    def forward(self, x):
        z = ((x - self.offset) / self.scale).clamp(-4.0, 4.0)
        return self.limit * torch.tanh(self.skip(z) + self.body(z))


def load_batches(path):
    for f in sorted(path.glob("*_*.pt")):
        data = torch.load(f, map_location="cpu", weights_only=True)
        names = data.pop("names")
        window = data.pop("window")
        for i, k in enumerate(names):
            choose = data["idx"] == i
            if choose.any():
                yield k, window, {k: v[choose] for k, v in data.items()}


def regression(rows, plan, doc, window, device):
    from .g1_swing_warp import tangent

    # Teachers may use different iteration counts. Their progress curves
    # are diagnostics, not supervision, and need not have the same length.
    fields = ("q", "v", "offset", "forecast", "goal", "correction", "merit", "achieved", "jac")
    data = {k: torch.cat([r[k] for r in rows]).to(device) for k in fields}
    q, v = data["q"], data["v"]
    pos = doc["lead"] - window
    ref = torch.as_tensor(plan["q"][pos], device=device, dtype=q.dtype).expand_as(q)
    vel = torch.as_tensor(plan["v"][pos], device=device, dtype=v.dtype).expand_as(v)
    dx = tangent(q, v, ref, vel)
    dx[:, :2] -= data["offset"]
    flight = data["forecast"].clone()
    flight[:, :2] -= data["offset"]
    x = descriptor(dx, flight, data["goal"])
    u = data["correction"]
    # Keep difficult cases in the dataset, downweight unreachable goals.
    weights = (6.0 / data["merit"].sqrt().clamp_min(1.0)).clamp(0.08, 1.0)
    weights *= (data["achieved"][:, 1:3] / u.new_tensor([0.135, 0.101])).norm(dim=1).clamp_min(1.0) ** -2
    return x, u, data["jac"].clamp(-800.0, 800.0), weights


def fit(train, args):
    x, u, jac, w = train
    net = Reflex(x.shape[1], args.hidden, args.limit).to(x.device)
    n = x.shape[0]
    perm = torch.randperm(n, device=x.device)
    val = perm[: n // 9]
    pool = perm[n // 9 :]
    net.initialize(x[pool], u[pool])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iterations, eta_min=args.lr * 0.05)

    def metric(idx, scale):
        du = net(x[idx]) - u[idx]
        dev = (jac[idx] @ du[:, :, None]).squeeze(2)
        loss = (du / 0.055).square().mean(1) + scale * ((1.0 + (dev / 2.5).square()).sqrt() - 1.0).mean(1)
        return (w[idx] * loss).mean(), dev.norm(dim=1).median(), du.norm(dim=1).median()

    best = np.inf
    history = []
    for s in range(args.iterations + 1):
        if s % 100 == 0 or s == args.iterations:
            with torch.no_grad():
                report = [float(v) for v in metric(val, args.sensitivity)]
                history.append([s, *report])
                if report[0] < best:
                    best = report[0]
                    selected = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if s == args.iterations:
            break
        idx = pool[torch.randint(len(pool), (args.batch,), device=x.device)]
        loss = metric(idx, args.sensitivity * min(1.0, 0.2 + 3.0 * s / args.iterations))[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
    return selected, dict(n=n, n_holdout=len(val), best=best, curve=history)


def train(args):
    from .g1_cycle import Cycle

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False, parents=True)
    model, docs = Cycle.load(args.model)
    groups = {}
    for folder in args.dataset:
        meta = json.loads((folder / "config.json").read_text())
        if meta["arm_feedback"] != 0.0:
            raise ValueError("This actor is for absolute arm corrections")
        for key, window, rows in load_batches(folder):
            if args.keys and key not in args.keys:
                continue
            groups.setdefault((key, window), []).append(rows)
    if not groups or len({k[1] for k in groups}) != 1:
        raise ValueError("Provide data at one fixed decision time")
    cfg = json.loads(json.dumps(vars(args), default=str))
    params = {}
    logs = {}
    for (key, window), rows in sorted(groups.items()):
        doc = docs[key]
        train = regression(rows, model.generate(doc), doc, window, args.device)
        if len(train[0]) < 90:
            raise ValueError("Too few measurements")
        params[key], logs[key] = fit(train, args)
        curve = logs[key]["curve"]
        print(key, len(train[0]), curve[0], min(curve, key=lambda r: r[1]), flush=True)
        payload = dict(config=cfg, version=1, width=train[0].shape[1], window=window, models=params)
        path = args.out / "actor.tmp"
        torch.save(payload, path)
        path.replace(args.out / "actor.pt")
        (args.out / "metrics.json").write_text(json.dumps(logs, indent=2, allow_nan=False))


class Swing:
    """Use one actor per striking mode, selected from the live decision."""

    def __init__(self, path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        self.window = obj["window"]
        self.residual = obj["config"].get("residual", False)
        self.actors = {}
        for k, weights in obj["models"].items():
            m = Reflex(obj["width"], obj["config"]["hidden"], obj["config"].get("limit", 0.4))
            m.load_state_dict(weights)
            self.actors[k] = m.eval()

    def reset(self, p, i, end, shift, forecast, desired, *, key=None):
        self.start = end - self.window
        self.end = end
        self.i = i
        self.arm = slice(15, 22) if p.hand == "left" else slice(22, 29)
        self.model = self.actors.get(key or p.names[i])
        self.flight = np.array(forecast, copy=True)
        self.flight[:2] -= shift
        self.goal = desired

    def active(self, j):
        return self.model is not None and self.start <= j < self.end

    @torch.no_grad()
    def observe(self, p, j):
        if j != self.start or not self.active(j):
            return
        import mujoco

        d = np.empty(70)
        mujoco.mj_differentiatePos(p.m, d[:35], 1.0, p.nom[j], p.d.qpos)
        d[35:] = p.d.qvel - p.speed[j]
        x = descriptor(*(torch.as_tensor(z, dtype=torch.float32)[None] for z in (d, self.flight, self.goal)))
        params = self.model(x)[0].numpy()
        primitive = basis(p.hand, np.arange(self.window + 1), p.limit / p.kp)
        amplitudes = np.einsum("i,ijk->jk", params, primitive)
        if self.residual:
            p.u[j : self.end, self.arm] += amplitudes[:, self.arm]
            return
        last = p.docs[self.i]["lead"]
        original = p.book[self.i]["ctrl"][last - self.window : last]
        p.u[j : self.end, self.arm] = (original + amplitudes)[:, self.arm]
        p.K[j : self.end, self.arm] = 0.0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dataset", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--limit", type=float, default=0.4)
    p.add_argument("--lr", type=float, default=0.0018)
    p.add_argument("--iterations", type=int, default=1600)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--sensitivity", type=float, default=4.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=71283)
    train(p.parse_args())
