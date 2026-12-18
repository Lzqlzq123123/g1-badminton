"""Distill audited guided and self-play actions, then train physical return feedback.

A shot starts at an observed robot state. The coach supplies time-to-hit
and requested exit velocity. No reference pose or skill index enters the
deployed policy. Training resets and reward shaping remain privileged.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from torch import nn

from .g1_swing_warp import Swings, integrate, roll, NAMES
from .motor_ppo import Residual
from .deadline import update


def rotate(q, v):
    """Rotate global positions and velocities by pi. Angular rates are local."""
    q[:, :2] *= -1
    v[:, :2] *= -1
    q[:, 3:7] = q[:, [6, 5, 4, 3]] * [-1, -1, 1, 1]


def resample(ticks, commands, t):
    # Average the actual PD targets over each new 10 ms control interval.
    grid = t[:, None] + np.arange(20) * 0.0005
    ids = np.searchsorted(ticks, np.rint(grid * 2000), side="right") - 1
    if ids.min() < 0:
        raise ValueError("Missing control prefix")
    return commands[ids].mean(1)


def examples(folder, hand, lead, extra):
    doc = json.loads((folder / "metrics.json").read_text())
    audit = folder.with_name(folder.name + "_audit")
    check = json.loads((audit / "metrics.json").read_text())
    if (
        not check["same_grid"]
        or max(check["max_ball_error"], check["max_motor_q_error"]) > 1e-5
    ):
        raise ValueError(f"Unverified teacher {folder}")
    side = doc["handedness"].index(hand)
    flip = side != int(hand == "right")
    with np.load(audit / "samples.npz") as a, np.load(folder / "pair.npz") as pair:
        t, q, v = [a[f"{k}_{side}"] for k in ("t", "q", "v")]
        ticks, u = [pair[f"{k}_{side}"] for k in ("motor_ticks", "motor")]
    if flip:
        rotate(q, v)
    for i, h in enumerate(doc["hits"]):
        if not i or h["side"] != side:
            continue
        times = h["time"] + 0.01 * np.arange(-lead, extra + 1)
        if times[0] <= doc["hits"][i - 1]["time"] or times[-1] > t[-1]:
            continue
        idx = np.searchsorted(t, times - 0.001).clip(0, len(t) - 1)

        def xyz(k):
            return np.array(h[k]) * ([-1, -1, 1] if flip else [1, 1, 1])

        # Planned exit is available before impact. Discard missing or unmatched requests.
        request = next(
            (
                a
                for a in doc["aim"]
                if a["side"] == side and abs(0.01 * a["last"] - h["time"]) < 0.025
            ),
            None,
        )
        if request is None:
            continue
        velocity = np.asarray(request["outgoing"]) * (
            [-1, -1, 1] if flip else [1, 1, 1]
        )
        yield dict(
            q=q[idx],
            v=v[idx],
            u=resample(ticks, u, times[:-1]),
            centre=xyz("point"),
            inc=xyz("incoming"),
            out=velocity,
            face=xyz("normal"),
            mass=h["effective_mass_kg"],
            guided=doc["mode"] == "actuated_guided",
        )


def bank(args, m, d, device):
    site = m.site("near/sweet_spot").id
    rows = []
    sizes = []
    for folder in args.sources + args.validation:
        shots = list(examples(folder, args.hand, args.lead, args.extra))
        sizes.append(len(shots))
        for row in shots:
            poses = []
            for q in row["q"]:
                d.qpos[:] = q
                mujoco.mj_fwdPosition(m, d)
                poses.append(
                    (
                        d.site_xpos[site].copy(),
                        d.site_xmat[site].reshape(3, 3)[:, 2].copy(),
                    )
                )
            pos, n = np.array(poses).transpose(1, 0, 2)
            sign = np.sign(n[args.lead] @ row.pop("face"))
            row.update(sign=sign, normals=n * sign, nominal=pos + 0.017 * n * sign)
            rows.append(row)
    train = sum(sizes[: len(args.sources)])
    if not 0 < train < len(rows):
        raise ValueError(f"Need separate train and validation rallies: {sizes}")
    b = SimpleNamespace(T=args.lead + args.extra, n=train, site=site, sizes=sizes)
    for k in rows[0]:
        setattr(
            b,
            k,
            torch.tensor(
                np.stack([r[k] for r in rows]), device=device, dtype=torch.float32
            ),
        )
    if not (0 < b.guided[:train].sum() < train):
        raise ValueError("Both guided and closed-loop teachers are required")
    return b


def features(q, v, ball, desired, hand):
    # Make quaternion sign invariant, preserve global court direction.
    quat = q[:, 3:7]
    main = quat.gather(1, quat.abs().argmax(1, keepdim=True))
    return torch.cat(
        (
            q[:, :3] * 0.3,
            torch.where(main < 0, -quat, quat),
            q[:, 7:],
            v[:, :6] * 0.35,
            v[:, 6:] * 0.09,
            ball[:, :3] - q[:, :3],
            ball[:, 3:] * 0.09,
            desired * 0.04,
            torch.full_like(main, 1.0 if hand == "right" else -1.0),
        ),
        1,
    )


class Student(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.plan = nn.Sequential(
            nn.Linear(81, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, steps * 29),
            nn.Unflatten(1, (steps, 29)),
        )
        self.feedback = Residual(81 + 29 + 29 + 1)
        with torch.no_grad():
            self.feedback.logstd.fill_(-1.85)

    def start(self, q, v, ball, desired, hand):
        return self.plan(features(q, v, ball, desired, hand)) + q[:, None, 7:]

    @staticmethod
    def observe(q, v, ball, desired, hand, base, last, remaining):
        return torch.cat(
            (
                features(q, v, ball, desired, hand),
                base - q[:, 7:],
                last,
                torch.full_like(q[:, :1], remaining * 0.05),
            ),
            1,
        ).clamp(-8.0, 8.0)

    def act(self, q, v, ball, desired, hand, base, last, remaining, scale):
        obs = self.observe(q, v, ball, desired, hand, base, last, remaining)
        a = self.feedback.predict(obs)
        return base + scale * a, a


class ReturnTask(Swings):
    def __init__(self, args, student):
        self.student = student
        self.split = "train"
        super().__init__(args, bank)
        self.scale[:12] *= 3.0

    def sample_indices(self, rng):
        b = self.bank
        ids = torch.arange(len(b.q), device=self.device)
        train = ids < b.n
        pool = ids[train if self.split == "train" else ~train]
        # Balance teacher modes despite the much longer self-play rally.
        if self.split == "train":
            groups = [pool[b.guided[pool] == g] for g in (0, 1)]
            n = max(map(len, groups))
            pool = torch.cat(
                [g[torch.arange(n, device=self.device) % len(g)] for g in groups]
            )
        return pool[
            torch.randint(len(pool), (self.n,), generator=rng, device=self.device)
        ]

    def initial_control(self, ix):
        return self.q[:, 7:]

    @torch.no_grad()
    def reset(self, amplitude, seed):
        super().reset(amplitude, seed)
        self.plan = self.student.start(
            self.q, self.v, self.ball, self.desired, self.args.hand
        )
        self.ctrl[:, self.act] = self.plan[:, 0]

    def observe(self, k):
        base = self.plan[:, k]
        return self.student.observe(
            self.q,
            self.v,
            self.ball,
            self.desired,
            self.args.hand,
            base,
            self.last,
            self.args.lead - k,
        ), base

    def command(self, k, base, a):
        return base + self.scale * a

    def advance(self, k, base, raw):
        r, done, valid, new = super().advance(k, base, raw)
        # Reference is used by the critic's reward only, never by the actor.
        target = self.bank.q[self.idx, k + 1]
        pose = (self.q[:, 7:] - target[:, 7:]).square().mean(1)
        root = (self.q[:, :3] - target[:, :3]).square().sum(1)
        r += valid.float() * (
            0.025 / (1 + pose / 0.015 + root / 0.005) - 0.3 * (self.q[:, 2] < 0.35)
        )
        return r, done, valid, new


def distill(tasks, student, steps):
    opt = torch.optim.AdamW(student.plan.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    batches = []
    for task in tasks:
        b = task.bank
        n = b.n
        p, v = integrate(b.centre[:n], b.inc[:n], -0.01 * task.args.lead, steps=10)
        x = features(
            b.q[:n, 0], b.v[:n, 0], torch.cat([p, v], 1), b.out[:n], task.args.hand
        )
        for g in (0, 1):
            mask = b.guided[:n] == g
            batches.append((x[mask], (b.u[:n] - b.q[:n, :1, 7:])[mask]))
    for j in range(steps):
        xx, yy = [], []
        for x, y in batches:
            ix = torch.randint(len(x), (128,), device=x.device)
            xx.append(x[ix])
            yy.append(y[ix])
        x = torch.cat(xx)
        pred = student.plan(x + 0.002 * torch.randn_like(x))
        loss = (pred - torch.cat(yy)).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
    print("distillation RMSE", loss.sqrt().item(), flush=True)


def train(args):
    paths = args.sources + args.validation
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Separate teacher and validation sources")
    if (
        min(
            args.lead,
            args.worlds,
            args.bc,
            args.every,
            args.iterations,
            args.substeps,
            args.collision,
        )
        < 1
        or args.extra < 0
    ):
        raise ValueError("Invalid rollout or training configuration")
    args.out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    student = Student(args.lead + args.extra).cuda()
    tasks = [
        ReturnTask(SimpleNamespace(**vars(args), hand=h), student)
        for h in ("left", "right")
    ]
    cfg = json.loads(json.dumps(vars(args), default=str))
    cfg.update(
        bridge_version=1,
        sizes=[t.bank.sizes for t in tasks],
        scale=[t.scale.tolist() for t in tasks],
    )
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    print("shots by source", cfg["sizes"], flush=True)
    distill(tasks, student, args.bc)
    student.plan.requires_grad_(False)
    policy = student.feedback
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    actions = 0

    def log(**row):
        message = json.dumps(row, allow_nan=False)
        print(message, flush=True)
        with (args.out / "metrics.jsonl").open("a") as f:
            print(message, file=f)

    def save(i):
        tmp = args.out / "save.tmp"
        torch.save(
            dict(
                student=student.state_dict(),
                config=cfg,
                optimizer=opt.state_dict(),
                iteration=i,
                actions=actions,
                rng=torch.cuda.get_rng_state(),
            ),
            tmp,
        )
        tmp.replace(args.out / f"student_{i:05d}.pt")

    def evaluate(i):
        for split in ("train", "validation"):
            for task in tasks:
                task.split = split
                _, scores = roll(task, policy if i else None, args.noise, 1234567)
                task.split = "train"
                log(
                    split=split,
                    iteration=i,
                    hand=task.args.hand,
                    **dict(zip(NAMES, scores.tolist())),
                )

    save(0)
    evaluate(0)
    for i in range(1, args.iterations + 1):
        data = []
        for task in tasks:
            batch, _ = roll(
                task, policy, args.noise * min(1.0, 0.25 + i / 40), args.seed + i, True
            )
            data.append(batch)
        merged = [torch.cat(col) for col in zip(*data)]
        actions += len(merged[0])
        stats = update(policy, opt, *merged, epochs=3, batch_size=8192, max_kl=0.02)
        if i == 1 or i % 5 == 0:
            log(iteration=i, actions=actions, **stats)
        if i % args.every == 0 or i == args.iterations:
            save(i)
            evaluate(i)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("sources", "validation"):
        parser.add_argument("--" + k, type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    for k, v in dict(
        worlds=2048,
        lead=17,
        extra=2,
        substeps=20,
        collision=2,
        nconmax=160,
        njmax=1280,
        arm=0.09,
        iterations=60,
        bc=2500,
        seed=39121,
        noise=0.55,
        every=20,
        lr=0.00018,
    ).items():
        parser.add_argument("--" + k, type=type(v), default=v)
    train(parser.parse_args())
