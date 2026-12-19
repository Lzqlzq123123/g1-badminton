"""Goal-conditioned full shot student, from the ready stance through recovery.

The offline trainer uses locally optimized PD laws and their state derivatives.
The decoder inputs are physical task coordinates and local times only. Neither
joint trajectories nor motor checkpoints of the teachers are used at inference.
Continuous flight and state corrections are applied by the motor controller.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

# Expected local errors for derivative matching. MuJoCo uses a 3D tangent for
# the free root's quaternion. Root angular velocity is in the body frame.
SIGMA = np.repeat([0.012, 0.025, 0.035, 0.15, 0.28, 0.48], [3, 3, 29, 3, 3, 29])
OUT = 36 + 35 + 29 + 29 * 70
RATE = 100


def intent(doc):
    """Only retain quantities available to the shot planner before running."""
    keys = ("hand", "home", "point", "lead", "follow", "incoming", "outgoing")
    x = {k: doc[k] for k in keys}
    x["finish_home"] = doc.get("finish_home", doc["home"])
    return x


def features(task, clock):
    """Translation invariant, includes hand, contact and recovery goals."""
    home = np.asarray(task["home"])
    point = np.asarray(task["point"])
    lead, follow = task["lead"], task["follow"]
    if task["hand"] not in ("left", "right") or min(lead, follow) < 1:
        raise ValueError("Invalid shot")
    target = np.r_[
        1.0 if task["hand"] == "left" else -1.0,
        point[:2] - home,
        point[2],
        np.subtract(task["finish_home"], home),
        lead / RATE,
        follow / RATE,
    ]
    time = np.atleast_1d(np.asarray(clock, float))
    phase = (time - lead) / RATE
    t = time / (lead + follow)
    # Keep high-frequency encoding independent of court geometry.
    theta = phase[:, None] * (2 * np.pi * np.geomspace(0.35, 44.0, 20))
    return np.column_stack(
        [np.broadcast_to(target, (len(time), len(target))), phase, t, np.cos(theta), np.sin(theta)]
    )


def labels(plan, doc):
    n = doc["lead"] + doc["follow"]
    if not (
        plan["q"].shape == (n + 1, 36)
        and plan["K"].shape == (n, 29, 70)
        and (plan["steps"] == 20).all()
        and np.allclose(np.diff(plan["t"]), 0.01)
    ):
        raise ValueError("Expect a complete 100 Hz teacher on 0.5 ms physics")
    q = plan["q"].copy()
    q[:, :2] -= doc["home"]
    state = np.column_stack([q, plan["v"]])
    u = np.vstack([plan["ctrl"], plan["standing"]])
    K = np.concatenate([plan["K"], plan["rest_gain"][None]])
    return np.column_stack([state, u, (K * SIGMA).reshape(n + 1, -1)])


def decode(pred, doc):
    q = pred[:, :36].copy()
    q[:, :2] += doc["home"]
    norms = np.linalg.norm(q[:, 3:7], axis=1)
    if not np.isfinite(pred).all() or (abs(norms - 1.0) > 0.06).any():
        raise ArithmeticError("Unreliable predicted orientation")
    q[:, 3:7] /= norms[:, None]
    K = pred[:, 100:].reshape(-1, 29, 70) / SIGMA
    n = len(pred) - 1
    return dict(
        q=q,
        v=pred[:, 36:71].copy(),
        ctrl=pred[:-1, 71:100].copy(),
        K=K[:-1].copy(),
        standing=pred[-1, 71:100].copy(),
        rest_gain=K[-1].copy(),
        t=np.arange(n + 1) / RATE,
        steps=np.full(n, 20, dtype=int),
    )


class Cycle(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        for key, dim in (("x", 50), ("y", OUT)):
            self.register_buffer(key + "_mu", torch.zeros(dim))
            self.register_buffer(key + "_scale", torch.ones(dim))
        self.layers = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, width), nn.LayerNorm(width), nn.SiLU()) for d in (50, width, width)]
        )
        self.head = nn.Linear(6 * width, OUT, bias=False)

    def hidden(self, x):
        x = (x - self.x_mu) / self.x_scale
        # Scale the goal channels to make them salient even at the same phase.
        x = torch.cat((x[:, :8] * 2.5, x[:, 8:]), 1)
        a = self.layers[0](x)
        b = self.layers[1](a)
        c = self.layers[2](b)
        return torch.cat([a, b, c, a * b, b * c, c * a], 1)

    def forward(self, x):
        return self.head(self.hidden(x)) * self.y_scale + self.y_mu

    @torch.no_grad()
    def fit_scale(self, x, y):
        for key, data, low in [("x", x, 0.08), ("y", y, 0.0003)]:
            getattr(self, key + "_mu").copy_(data.mean(0))
            getattr(self, key + "_scale").copy_(data.std(0, unbiased=False).clamp_min(low))

    @torch.no_grad()
    def project(self, x, y, ridge):
        """Final multi-output ridge fit. Precision matters at hard foot contacts."""
        if ridge <= 0:
            raise ValueError("Need positive regularization")
        h = self.hidden(x)
        z = (y - self.y_mu) / self.y_scale
        if len(h) <= h.shape[1]:
            gram = h @ h.T
            gram.diagonal().add_(ridge)
            w = h.T @ torch.cholesky_solve(z, torch.linalg.cholesky(gram))
        else:
            gram = h.T @ h
            gram.diagonal().add_(ridge)
            w = torch.cholesky_solve(h.T @ z, torch.linalg.cholesky(gram))
        self.head.weight.copy_(w.T)

    @torch.inference_mode()
    def generate(self, task):
        n = task["lead"] + task["follow"]
        x = torch.as_tensor(features(task, np.arange(n + 1)), device=self.x_mu.device, dtype=self.x_mu.dtype)
        y = self(x).double().cpu().numpy()
        return decode(y, task)

    @classmethod
    def load(cls, path, device="cpu"):
        if Path(path).suffix == ".json":
            from .g1_cycle_library import load_manifest

            return load_manifest(Path(path), device)
        # Keep unused experts file-backed. A court often selects only a
        # handful of them. Meta construction also leaves the RNG unchanged.
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state["version"] != 1:
            raise ValueError("Unsupported cycle format")
        with torch.device("meta"):
            net = cls(state["width"])
        net.load_state_dict(state["model"], assign=True)
        return net.eval().to(device), state["goals"]


def teachers(folders):
    X, Y, goals = [], [], {}
    for folder in folders:
        doc = json.loads((folder / "metrics.json").read_text())
        if doc.get("training") and doc["training"].get("meta"):
            if json.loads(Path(doc["training"]["meta"]).read_text())["split"] != "train":
                raise ValueError(f"Not a training source: {folder.name}")
        if folder.name in goals:
            raise ValueError("Duplicate name")
        with np.load(folder / "control.npz") as plan:
            y = labels(plan, doc)
        task = intent(doc)
        goals[folder.name] = task
        X.append(features(task, np.arange(len(y))))
        Y.append(y)
    x, y = np.vstack(X), np.vstack(Y)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Nonfinite or ambiguous task features")
    return x, y, goals


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    x, y, goals = teachers(args.skills)
    args.out.mkdir(exist_ok=False, parents=True)
    x, y = [torch.tensor(a, device=args.device, dtype=torch.float64) for a in (x, y)]
    net = Cycle(args.width).to(args.device)
    net.fit_scale(x, y)
    cfg = dict(vars(args), rows=len(x), parameters=sum(p.numel() for p in net.parameters()))
    (args.out / "config.json").write_text(json.dumps(cfg, default=str, indent=2))

    def save(name):
        temp = args.out / "model.tmp"
        torch.save(dict(model=net.state_dict(), version=1, goals=goals, width=net.width), temp)
        temp.replace(args.out / (name + ".pt"))

    t0 = monotonic()

    @torch.no_grad()
    def report(step):
        diff = (net(x.to(net.x_mu.dtype)) - y).abs()
        row = dict(
            step=step,
            elapsed=monotonic() - t0,
            position=float(diff[:, :3].max()),
            joint=float(diff[:, 7:36].max()),
            action=float(diff[:, 71:100].max()),
            correction=float(diff[:, 100:].square().mean().sqrt()),
        )
        msg = json.dumps(row, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as f:
            print(msg, file=f)
        print(msg, flush=True)

    tx = x.float()
    target = (y.float() - net.y_mu) / net.y_scale
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=0.001, fused=args.device.startswith("cuda")
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iterations, eta_min=1.0e-5)
    torch.set_float32_matmul_precision("high")
    print(len(goals), "goals", len(x), "ticks", cfg["parameters"], "parameters", flush=True)
    for step in range(1, args.iterations + 1):
        i = torch.randint(len(x), (args.batch,), device=x.device)
        e = net.head(net.hidden(tx[i])) - target[i]
        loss = e[:, :100].square().mean() + 0.4 * e[:, 100:].square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step == 1 or step % 500 == 0 or step == args.iterations:
            report(step)
            if step % 2000 == 0 or step == args.iterations:
                save(f"bc_{step:05}")
    torch.set_float32_matmul_precision("highest")
    net.double()
    net.project(x, y, args.ridge)
    report("ridge")
    save("cycle")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skills", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--iterations", type=int, default=4000)
    p.add_argument("--seed", type=int, default=775921)
    p.add_argument("--lr", type=float, default=0.0007)
    p.add_argument("--ridge", type=float, default=1.0e-7)
    train(p.parse_args())
