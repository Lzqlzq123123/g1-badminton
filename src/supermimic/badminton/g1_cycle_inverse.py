"""Learn inverse impact features by relabelling measured string responses.

Each trial begins at a student-predicted approach state. Only the *achieved*
string position, normal and normal speed supervise the inverse network.
Actual timed shuttle collisions and recovery are evaluated separately in
uninterrupted standing-start trials. No reverse simulation is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import warp as wp
from torch import nn

from .g1_cycle import Cycle
from .g1_cycle_native import synthesize
from .g1_cycle_warp import common
from .g1_swing_warp import Swings, tangent


class Bank:
    def __init__(self, args, m, d, device):
        net, docs = Cycle.load(args.model)
        self.names = [k for k in docs if docs[k]["hand"] == args.hand and (not args.keys or k in args.keys)]
        self.site = m.site("near/sweet_spot").id
        self.n = len(self.names)
        from .g1_cycle_banks import load_laws

        laws = load_laws(args.law)
        self.combined = bool(laws.get("combined", False))
        self.T = max(len(laws[k + "_law"]) for k in self.names)
        rows = []
        for key in self.names:
            plan = synthesize(net, docs[key], m, d)
            i = docs[key]["lead"]
            s = slice(i - self.T, i)
            law = laws[key + "_law"]
            if len(law) < self.T:
                law = np.pad(law, ((self.T - len(law), 0), (0, 0), (0, 0)))
            rows.append(
                dict(
                    q=plan["q"][s],
                    v=plan["v"][s],
                    u=plan["ctrl"][s],
                    endpoint=laws[key + "_endpoint"],
                    K=plan["K"][s] + law[:, :, :70],
                    D=law[:, :, 70:],
                    sign=plan["hits"][i, 0],
                )
            )
        for field in rows[0]:
            setattr(
                self,
                field,
                torch.tensor(np.stack([r[field] for r in rows]), device=device, dtype=torch.float32),
            )


class Sweep(Swings):
    def __init__(self, args):
        super().__init__(args, Bank)
        body = self.m.site_bodyid[self.bank.site]
        self.cvel = wp.to_torch(self.data.cvel)[:, body]
        self.com = wp.to_torch(self.data.subtree_com)[:, self.m.body_rootid[body]]

    @torch.no_grad()
    def reset(self, amplitude, seed):
        ix = self.idx = torch.arange(self.n, device=self.device) % self.bank.n
        self.q.copy_(self.bank.q[ix, 0])
        self.v.copy_(self.bank.v[ix, 0])
        self.ctrl[:, self.act] = self.bank.u[ix, 0]
        self.record.fill_(1.0)
        for z in self.clear:
            z.zero_()

    def observe(self, t):
        x = tangent(self.q, self.v, self.bank.q[self.idx, t], self.bank.v[self.idx, t])
        return x, x

    @torch.no_grad()
    def collect(self, t):
        import mujoco_warp as mw

        self.reset(0.0, t)
        b, ix = self.bank, self.idx
        centre = b.endpoint[ix, :7]
        noise = torch.randn((self.n, 7), device=self.device)
        size = 0.18 + torch.rand((self.n, 1), device=self.device)
        if t == 0:
            noise.zero_()
        factors = torch.tensor([0.093, 0.114, 0.059, 0.125, 0.125, 0.125, 2.65], device=self.device)
        y = noise.clamp(-2.0, 2.0) * size * factors
        y[:, 3:6] = torch.nn.functional.normalize(centre[:, 3:6] + y[:, 3:6], dim=1) - centre[:, 3:6]
        failed = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        for k in range(self.steps):
            dx = self.observe(k)[0]
            du = (b.K[ix, k] @ dx[:, :, None]).squeeze(-1)
            bias = (b.D[ix, k] @ y[:, :, None]).squeeze(-1)
            if b.combined:
                du = (du + bias).clamp(-0.60 * self.span, 0.60 * self.span)
            else:
                du = du.clamp(-0.60 * self.span, 0.60 * self.span) + bias
            self.ctrl[:, self.act] = b.u[ix, k] + du
            wp.capture_launch(self.graph, stream=self.stream)
            failed |= (self.overflow & self.mask).ne(0)
        with wp.ScopedStream(self.stream):
            mw.com_pos(self.model, self.data)
            mw.com_vel(self.model, self.data)
        normal = self.matrix[:, :, 2] * b.sign[ix, None]
        velocity = self.cvel[:, 3:] + torch.linalg.cross(self.cvel[:, :3], self.spot - self.com)
        measured = torch.cat(
            [self.spot + 0.017 * normal, normal, (normal * velocity).sum(1, keepdim=True)], dim=1
        )
        delta = measured - centre
        if failed.any() or not torch.isfinite(measured).all():
            raise FloatingPointError("Invalid impact batch")
        return torch.cat([ix[:, None], delta, y], dim=1)


def scale(x):
    return x.new_tensor([0.075, 0.09, 0.06, 0.11, 0.11, 0.11, 2.4])


class Inverse(nn.Module):
    def __init__(self, n, hidden=160):
        super().__init__()
        self.encoder = nn.Embedding(n, 32)
        self.net = nn.Sequential(
            nn.Linear(39, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 7),
        )

    def forward(self, idx, target):
        z = target / scale(target)
        return target + self.net(torch.cat([self.encoder(idx), z], dim=1)) * scale(target)

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        net = cls(len(state["names"]))
        net.load_state_dict(state["net"])
        return net.eval(), state["names"]


def learn(args, data, names):
    torch.manual_seed(args.seed)
    model = Inverse(len(names)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017, fused=True)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.updates, eta_min=0.00012)
    clean = (data[:, 1:4].norm(dim=1) < 0.29) & (data[:, 4:7].norm(dim=1) < 0.39) & (data[:, 7].abs() < 6.0)
    data = data[clean]
    data = data[torch.randperm(len(data), device=data.device)]
    sp = round(len(data) * 0.94)
    train, test = data[:sp], data[sp:]

    def errors(rows):
        x, y = rows[:, 1:8], rows[:, 8:15]
        return (model(rows[:, 0].long(), x) - y) / scale(x)

    for j in range(1, args.updates + 1):
        ix = torch.randint(len(train), (2048,), device=data.device)
        err = errors(train[ix])
        loss = (err.square() + 0.012**2).sqrt().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        anneal.step()
        if j % 1000 == 0 or j in (1, args.updates):
            with torch.no_grad():
                e = errors(test)
                print(
                    "update",
                    j,
                    "train",
                    round(float(loss), 5),
                    "holdout",
                    e.abs().mean(0).cpu().numpy().round(4),
                    flush=True,
                )
                torch.save(
                    dict(
                        names=names,
                        net=model.state_dict(),
                        updates=j,
                        config=json.loads(json.dumps(vars(args), default=str)),
                    ),
                    args.out / f"inverse_{j:05}.pt",
                )


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(exist_ok=False, parents=True)
    cfg = json.dumps(vars(args), default=str, indent=2)
    (args.out / "config.json").write_text(cfg)
    start = monotonic()
    data = []
    names = []
    for hand in args.hands:
        args.hand = hand
        task = Sweep(args)
        samples = []
        for i in range(args.batches + 1):
            r = task.collect(i)
            r[:, 0] += len(names)
            if i == 0:
                print(hand, "zero max error", r[:, 1:8].abs().amax(0).cpu().numpy(), flush=True)
                if r[:, 1:4].abs().max() > 0.035 or r[:, 7].abs().max() > 1.0:
                    print("Warning: approach transfer error", flush=True)
            else:
                samples.append(r)
            if i % 8 == 0:
                print(hand, i, round(monotonic() - start, 2), flush=True)
        sample = torch.cat(samples)
        data.append(sample)
        names.extend(task.bank.names)
        torch.save(dict(data=sample.cpu(), names=task.bank.names), args.out / (hand + ".pt"))
        del task
    learn(args, torch.cat(data), names)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--hands", nargs="+", default=["left", "right"])
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--batches", type=int, default=48)
    p.add_argument("--updates", type=int, default=9000)
    main(p.parse_args())
