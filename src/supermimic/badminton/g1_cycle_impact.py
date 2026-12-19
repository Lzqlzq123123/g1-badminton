"""Improve a small motor policy using finite differences of simulated returns.

Measure a separate local control Jacobian around the policy for each sampled
approach. Compute a regularized improvement step, fit the actor to those steps
and re-simulate it. Only the actor and feature normalization are deployed.
This is a local policy search, separate from whole-body PPO.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch import nn

from .g1_cycle_coach import Teacher, expanded, inputs
from .g1_cycle_reflex import Reflex, descriptor
from .g1_cycle_warp import common
from .g1_swing_warp import tangent


def observations(b, state):
    ix = state["idx"]
    dx = tangent(state["q"], state["v"], b.q[ix, 0], b.v[ix, 0])
    dx[:, :2] -= state["offset"]
    arrival = state["forecast"].clone()
    arrival[:, :2] -= state["offset"]
    return descriptor(dx, arrival, state["goal"])


def objective(y, goal):
    speed = (y[:, 3:6] - goal) / y.new_tensor([1.4, 0.88, 0.65])
    center = y[:, 1:3] / y.new_tensor([0.135, 0.101])
    radius = center.norm(dim=1)
    outside = (radius - 0.65).clamp_min(0.0)
    centered = center * (1.22 + 5.0 * outside)[:, None]
    return torch.cat([speed, centered, y[:, :1] / 0.005], dim=1)


def measure(y, goal):
    speed = (y[:, 3:6] - goal).norm(dim=1)
    radius = (y[:, 1:3] / y.new_tensor([0.135, 0.101])).norm(dim=1)
    on = (y[:, 0].abs() < 0.002) & (radius < 1.0)
    ok = on & (speed < 1.0)
    down = on & (y[:, 5] < -0.30) & (y[:, 3:6].norm(dim=1) >= 25.0)
    reward = on * (1.3 / (1.0 + (speed / 1.1).square()) + 0.55 / (1.0 + (speed / 3.0).square()) + 0.4)
    reward += 0.35 * down
    return dict(
        coverage=float(on.float().mean()),
        median=float(speed.median()),
        tight=float(ok.float().mean()),
        down=float(down.float().mean()),
        average=float(reward.mean()),
    )


@torch.no_grad()
def improve(task, state, u, args):
    n, dim = u.shape
    d = u.device
    probes = torch.cat([torch.zeros((1, dim), device=d), torch.eye(dim, device=d)])
    act = (u[:, None, :] + probes[None] * args.epsilon).flatten(0, 1)
    pack = expanded(state, len(probes))
    y = task.evaluate(pack, act)[1]
    errors = objective(y, pack["goal"]).reshape(n, -1, 6)
    base = errors[:, 0]
    jac = ((errors[:, 1:] - base[:, None]) / args.epsilon).transpose(1, 2)
    jac = jac.clamp(-350.0, 350.0)
    gram = jac @ jac.transpose(1, 2)
    gram.diagonal(dim1=1, dim2=2).add_(args.damping)
    rhs = (jac @ u[:, :, None]) * (args.reg / args.damping) - base[:, :, None]
    du = (jac.transpose(1, 2) @ torch.linalg.solve_ex(gram, rhs)[0])[:, :, 0] - (args.reg / args.damping) * u
    frac = (args.trust / du.norm(dim=1).clamp_min(1.0e-8)).clamp_max(1.0)
    target = (u + frac[:, None] * du).clamp(-args.limit, args.limit)
    keep = 1.0 - 0.7 * (base.norm(dim=1) / 24.0).clamp_max(1.0)
    return target, jac, keep, y[:: len(probes)]


def update(net, opt, batch, args):
    x, y, jac, w = batch
    for _ in range(args.epochs):
        pred = net(x)
        err = pred - y
        at = (jac @ err[:, :, None]).squeeze(2)
        loss = (err / 0.036).square().mean(1) + args.alignment * ((at.square() + 0.25).sqrt() - 0.5).mean(1)
        value = (w * loss).mean()
        opt.zero_grad(set_to_none=True)
        value.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.worlds = args.group * 15
    args.arm_feedback = 1.0
    args.out.mkdir(exist_ok=args.resume, parents=True)
    cfg = json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "resume"}, default=str))
    cfg["residual"] = True
    path = args.out / "config.json"
    if args.resume:
        before = json.loads(path.read_text())
        if before != dict(cfg, iterations=before["iterations"]) or args.iterations < before["iterations"]:
            raise ValueError("Incompatible resumption settings")
        if before != cfg:
            (args.out / f"extended_{args.iterations:04}.json").write_text(json.dumps(cfg, indent=2))
    else:
        path.write_text(json.dumps(cfg, indent=2))
    names, samples = inputs(args.samples_from, args.hand, args.window, args.keys)
    args.bank_names = names
    task = Teacher(args)
    dev = task.device
    data = {k: v.to(dev) for k, v in samples.items()}
    x = observations(task.bank, data)
    keys = [k for k in names if k in args.keys]
    if not keys or args.group % len(keys):
        raise ValueError("Group must be divisible by the number of selected skills")
    samples_per = args.group // len(keys)
    nets = nn.ModuleDict()
    opts = {}
    pool = []
    val = []
    for k in keys:
        idx = (data["idx"] == names.index(k)).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), device=dev)]
        if len(idx) < samples_per * 4:
            raise ValueError(f"Not enough samples for {k}")
        val.append(idx[: samples_per * 2])
        train = idx[samples_per * 2 :]
        pool.append(train)
        m = Reflex(x.shape[1], args.hidden, args.limit).to(dev)
        m.initialize(x[train], x.new_zeros((len(train), 14)))
        nets[k] = m
        opts[k] = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.006, fused=True)
    start = 0
    records = {}
    best = {}
    if args.resume:
        last = torch.load(args.out / "continue.pt", weights_only=True, map_location="cpu")
        if int(last["step"]) > args.iterations:
            raise ValueError("Cannot truncate a longer training run")
        nets.load_state_dict(last["actors"])
        for k in keys:
            opts[k].load_state_dict(last["opts"][k])
        torch.cuda.set_rng_state(last["rng"])
        records = last["record"]
        best = last["best"]
        start = last["step"]

    def save(name, obj):
        tmp = args.out / (name + ".tmp")
        torch.save(obj, tmp)
        tmp.replace(args.out / (name + ".pt"))

    def export(weights):
        return dict(config=cfg, version=1, width=x.shape[1], window=args.window, models=weights)

    @torch.no_grad()
    def sample(indices):
        z = torch.cat(indices)
        obs = x[z]
        group = obs.reshape(len(keys), -1, obs.shape[1])
        u = torch.cat([nets[k](a) for k, a in zip(keys, group, strict=True)])
        return obs, u, {k: v[z] for k, v in data.items()}

    @torch.no_grad()
    def validate(step):
        # Branch metrics are used for early stopping only.
        idx = [z.repeat(8) for z in val]
        _, u, state = sample(idx)
        u = u.reshape(len(keys), -1, 14)[:, : samples_per * 15].reshape(-1, 14)
        short = {
            k: v.reshape(len(keys), samples_per * 16, *v.shape[1:])[:, : samples_per * 15].flatten(0, 1)
            for k, v in state.items()
        }
        y = task.evaluate(short, u)[1]
        report = {}
        for i, k in enumerate(keys):
            z = slice(i * samples_per * 15, i * samples_per * 15 + samples_per * 2)
            r = measure(y[z], short["goal"][z])
            report[k] = r
            if r["average"] > records.get(k, -1.0):
                best[k] = {n: v.detach().cpu().clone() for n, v in nets[k].state_dict().items()}
                records[k] = r["average"]
        save("actor", export(best))
        save(f"actor_{step:04}", export({k: nets[k].state_dict() for k in keys}))
        save(
            "continue",
            dict(
                actors=nets.state_dict(),
                opts={k: o.state_dict() for k, o in opts.items()},
                step=step,
                rng=torch.cuda.get_rng_state(),
                best=best,
                record=records,
            ),
        )
        return report

    timer = monotonic()
    with (args.out / "metrics.jsonl").open("a") as log:

        def emit(i, tag, metrics):
            now = round(monotonic() - timer, 2)
            print(
                json.dumps(dict(step=i, tag=tag, elapsed=now, metrics=metrics), allow_nan=False),
                file=log,
                flush=True,
            )
            print(
                i,
                tag,
                now,
                [
                    (k, *(round(r[h], 3) for h in ("coverage", "median", "tight", "down", "average")))
                    for k, r in metrics.items()
                ],
                flush=True,
            )

        if not args.resume:
            emit(0, "probe", validate(0))
        for i in range(start + 1, args.iterations + 1):
            indices = [a[torch.randint(len(a), (samples_per,), device=dev)] for a in pool]
            inputs_x, u, state = sample(indices)
            target, jac, weights, y = improve(task, state, u, args)
            report = {}
            for j, k in enumerate(keys):
                sl = slice(j * samples_per, (j + 1) * samples_per)
                update(nets[k], opts[k], (inputs_x[sl], target[sl], jac[sl], weights[sl]), args)
                if i % 5 == 0 or i == 1:
                    report[k] = measure(y[sl], state["goal"][sl])
            if report:
                emit(i, "train", report)
            if i % args.every == 0 or i == args.iterations:
                emit(i, "probe", validate(i))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--samples-from", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--group", type=int, default=384)
    p.add_argument("--iterations", type=int, default=80)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--moving", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--timing", type=float, default=0.024)
    p.add_argument("--damping", type=float, default=84.0)
    p.add_argument("--reg", type=float, default=3.0)
    p.add_argument("--alignment", type=float, default=1.8)
    p.add_argument("--limit", type=float, default=0.24)
    p.add_argument("--epsilon", type=float, default=0.0018)
    p.add_argument("--trust", type=float, default=0.087)
    p.add_argument("--lr", type=float, default=0.00072)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
