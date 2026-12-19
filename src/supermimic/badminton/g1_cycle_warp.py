"""Full-body student trials on MuJoCo Warp, standing start to recovery.

The motor reference and feedback law are synthesized by the frozen student.
Training starts at rest, with an incoming shuttle generated on the opposite
half. A swing is optional. The body continues through ground contact and
settling even after a miss. Native trials independently check contacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import warp as wp

from .g1_cycle import Cycle
from .g1_cycle_native import synthesize
from .g1_cycle_rk import flight, shoot
from .g1_rally import reaction
from .g1_skills import equilibrium
from .g1_swing_warp import Swings, tangent


def feeds(doc, n, seed, amplitude, tactical=False, high=False, broad=False):
    """Batch inverse ballistics for randomized launches, with a legal crossing."""
    rng = np.random.default_rng(seed)
    side = 1 if doc["hand"] == "left" else -1
    clearing = high
    delay = max(15, 65 - doc["lead"])
    t = (delay + doc["lead"]) * 0.01
    total = []
    for _ in range(12):
        a = np.broadcast_to([2.55 * side, 0.0, 1.78], (n, 3)) + amplitude * rng.uniform(
            [-0.96, -1.85, -0.6], [0.96, 1.85, 0.56], size=(n, 3)
        )
        p = np.asarray(doc["point"]) + amplitude * rng.uniform(
            [-0.105, -0.132, -0.08], [0.105, 0.132, 0.08], size=(n, 3)
        )
        travel = t + amplitude * rng.uniform(-0.065, 0.065, n)
        if broad:
            # Use physically legal velocities across a broad range of
            # origins, arrival angles and contact depths. Cases outside
            # the learned reach are retained for the training critic.
            depth = abs(doc["point"][0])
            base = doc["lead"] * 0.01
            short = depth < 2.4
            deep = depth > 4.0
            a = rng.uniform(
                [0.62 if short else 1.3, -2.37, 1.34], [2.75 if short else 4.05, 2.37, 2.55], size=(n, 3)
            )
            a[:, 0] *= side
            spread = amplitude * rng.uniform(0.3, 1.0, (n, 1))
            p = np.asarray(doc["point"]) + spread * rng.uniform(
                [-0.49, -0.52, -0.19], [0.49, 0.52, 0.19], (n, 3)
            )
            early = max(base + 0.06, 1.32 if deep else 0.70 if short else 0.61)
            late = min(base + 1.40, max(early + 0.2, 1.92 if deep else 1.48))
            travel = rng.uniform(early, late, n)
        elif tactical and doc["lead"] <= 36 and abs(doc["home"][0]) > 3.0:
            # Include the arrival speed and direction distribution of smashes
            # and high defensive clears. Intercepts are still unscripted.
            mode = rng.random(n)
            hard = mode < 0.38
            deep = rng.random(n) < 0.6
            a[hard, 0] = side * np.where(deep, 4.84, 4.49)[hard] + rng.uniform(-0.18, 0.18, hard.sum())
            a[hard, 1] = np.where(deep, -1.30, 0.45)[hard] + rng.uniform(-0.32, 0.32, hard.sum())
            a[hard, 2] = np.where(deep, 2.50, 2.02)[hard] + rng.uniform(-0.12, 0.12, hard.sum())
            travel[hard] = rng.uniform(0.392, 0.54, hard.sum())
            high = np.ones(n, dtype=bool) if clearing else (mode >= 0.38) & (mode < 0.68)
            a[high, 0] = side * 3.10 + rng.uniform(-0.24, 0.24, high.sum())
            a[high, 1] = rng.uniform(-0.65, 0.67, high.sum())
            a[high, 2] = rng.uniform(0.94, 1.24, high.sum())
            travel[high] = rng.uniform(1.15, 1.68, high.sum())
        if clearing:
            if not tactical or doc["lead"] > 36 or abs(doc["home"][0]) <= 3.0:
                raise ValueError("The clear drill uses short defensive receptions")
            travel = rng.uniform(1.40, 1.69, n)
            # Concentrate around the actual lifting tempo while preserving
            # off-axis and late returns. Initial conditions alone drive flight.
            std = np.where((rng.random(n) < 0.56)[:, None], 0.44, 1.0)
            p = np.asarray(doc["point"]) + (p - np.asarray(doc["point"])) * std
            a[:, 1] = rng.uniform(-0.24, 0.24, n)
        v = shoot(p - a, travel, steps=38)
        crossing = travel * a[:, 0] / (a[:, 0] - p[:, 0])
        for _ in range(6):
            diff, vel = flight(v, crossing, steps=20)
            crossing = np.clip(crossing - (diff[:, 0] + a[:, 0]) / vel[:, 0], 0.0, travel)
        net = diff + a
        eligible = (net[:, 2] > 1.537 + 0.026 * (net[:, 1] / 3.05) ** 2) & (abs(net[:, 1]) < 3.05)
        eligible &= (np.linalg.norm(v, axis=1) < 85.0) & (a[:, 0] * side > 0.0)
        # Forecast on the same 10 ms grid used for actuation. No target
        # point from the inverse launch is passed to the policy.
        clock = travel.copy()
        for _ in range(2):
            dp, s = flight(v, clock, steps=38)
            clock -= np.sum((dp + a - doc["point"]) * s, axis=1) / (s * s).sum(1)
        ticks = np.clip(np.round(clock * 100.0) - doc["lead"], 0, 147 if tactical or broad else 47).astype(
            int
        )
        dp, s = flight(v, 0.01 * (ticks + doc["lead"]), steps=46)
        state = np.c_[a, v, ticks, dp + a, s]
        eligible &= np.linalg.norm(dp + a - doc["point"], axis=1) < (0.57 if broad else 0.235)
        if broad:
            eligible &= (ticks >= 5) & (dp[:, 2] + a[:, 2] > 0.075)
        total.extend(state[eligible])
        if len(total) >= n:
            return np.stack(total[:n])
    raise ValueError("No valid opposing origins for the requested shot")


class Policies:
    def __init__(self, args, m, d, device):
        import mujoco

        from .mimic_motor import build

        net, docs = Cycle.load(args.model)
        expand = getattr(args, "expand_actions", False)
        self.names = [
            k
            for k, a in docs.items()
            if a["hand"] == args.hand and (expand or not args.keys or k in args.keys)
        ]
        drills = [not args.keys or k in args.keys for k in self.names]
        if expand:
            if not any(drills) or not getattr(args, "choose_motion", False):
                raise ValueError("Expanded decisions require a drill for this hand and --choose-motion")
            self.drill_prior = torch.tensor(drills, device=device, dtype=torch.float32)
        if not self.names:
            raise ValueError("Empty skill subset")
        self.docs = docs
        self.n = len(self.names)
        self.site = site = m.site("near/sweet_spot").id
        self.prefix = (
            147
            if (
                getattr(args, "tactical", False)
                or getattr(args, "broad", False)
                or getattr(args, "court_share", 0.0)
            )
            else 47
        )
        n = max(docs[k]["lead"] + docs[k]["follow"] for k in self.names)
        self.T = self.prefix + n + args.tail
        m0, _, mot = build(args.hand)
        rows = []
        cache = {}

        def rest_state(point):
            key = tuple(point)
            if key not in cache:
                cache[key] = equilibrium(m0, mot, args.hand, point)
            return cache[key]

        correction = getattr(args, "contact_policy", None)
        if correction:
            from .g1_cycle import intent
            from .g1_cycle_floor import adapt, load_policy
            from .g1_cycle_material import material_pair

            residual_model, goals, profile = load_policy(correction)
            self.material = material_pair(profile)
        for i, key in enumerate(self.names):
            doc = docs[key]
            plan = synthesize(net, doc, m, d)
            if correction:
                if key not in goals or intent(doc) != goals[key]:
                    raise ValueError("Missing calibration for " + key)
                plan = adapt(residual_model, plan, doc)
            k = doc["lead"]
            q0, u0 = rest_state(doc["home"])
            q1, u1 = rest_state(doc["finish_home"])

            def pad(a, x, b):
                return np.concatenate(
                    [
                        np.broadcast_to(a, (self.prefix, *a.shape)),
                        x,
                        np.broadcast_to(b, (self.T + 1 - self.prefix - len(x), *b.shape)),
                    ]
                )

            d.qpos[:] = plan["q"][k]
            mujoco.mj_fwdPosition(m, d)
            face = plan["hits"][k, 4:7]
            _, unit, response = reaction(m, d, site, face, np.asarray(doc["point"]) - 0.013 * face)
            rest = plan["rest_gain"]
            rows.append(
                dict(
                    q=pad(q0, plan["q"][:-1], q1),
                    v=pad(np.zeros(35), plan["v"][:-1], np.zeros(35)),
                    ctrl=pad(u0, plan["ctrl"], u1),
                    K=pad(rest, plan["K"], rest),
                    lead=k,
                    follow=doc["follow"],
                    goal=doc["point"],
                    out=doc["outgoing"],
                    inc=doc["incoming"],
                    finish=doc["finish_home"],
                    sign=plan["hits"][k, 0],
                    mass=1.0 / (face @ response),
                    react=unit,
                    trials=feeds(
                        doc,
                        args.samples,
                        args.seed + i * 271,
                        args.level,
                        getattr(args, "tactical", False),
                        getattr(args, "lift", False),
                        getattr(args, "broad", False),
                    )
                    # A measured post-swing start has no pending serve.
                    if drills[i] and not getattr(args, "impact_states", None)
                    else np.zeros((args.samples, 13)),
                )
            )
        for key in rows[0]:
            x = np.stack([r[key] for r in rows])
            typ = torch.long if key in ("lead", "follow") else torch.float32
            setattr(self, key, torch.as_tensor(x, device=device, dtype=typ))


class Arena(Swings):
    def __init__(self, args):
        super().__init__(args, Policies)

    @torch.no_grad()
    def reset(self, amplitude, seed):
        import mujoco_warp as mw

        b = self.bank
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        ix = self.idx = self.sample_indices(gen)
        choices = torch.randint(self.args.samples, (self.n,), generator=gen, device=self.device)
        self.choices = choices
        self.job = sample = b.trials[ix, choices]
        self.delay = sample[:, 6].long()
        self.lead = self.delay + b.lead[ix]
        self.end = self.lead + b.follow[ix] + self.args.tail
        self.start = sample[:, 7:10]
        self.arrival = sample[:, 10:13]
        self.desired = b.out[ix]
        self.ball.copy_(sample[:, :6])
        choice = getattr(self, "choice", None)
        ready_idx = choice.canonical[ix] if choice is not None else ix
        self.q.copy_(b.q[ready_idx, 0])
        self.v.zero_()
        if getattr(self, "supports", None) is not None:
            self.perturbed = self.supports.reset(self.q, self.v, ready_idx, gen, self.training)
        self.ctrl[:, self.act] = b.ctrl[ready_idx, 0]
        for a in self.clear:
            a.zero_()

        def noise(n):
            return torch.rand((self.n, n), device=self.device, generator=gen) * 2.0 - 1.0

        self.q[:, :2] += self.args.noise * noise(2) * amplitude
        self.v[:, :2] += self.args.noise * noise(2) * amplitude * 4.0
        if getattr(self.args, "motor_noise", 0.0):
            from .g1_cycle_curriculum import randomize_start

            self.bias, self.lag = randomize_start(self.q, self.v, gen, self.args.motor_noise * amplitude)
        self.record.zero_()
        self.last.zero_()
        self.mass.copy_(b.mass[ix])
        with wp.ScopedStream(self.stream):
            mw.fwd_kinematics(self.model, self.data)
        wp.to_torch(self.old)[:, 0].copy_(self.spot)
        wp.to_torch(self.rot)[:, 0].copy_(self.matrix)
        self.min_gap = torch.full((self.n,), 10.0, device=self.device)
        self.fell = torch.zeros((self.n,), device=self.device, dtype=torch.bool)
        self.broken = torch.zeros_like(self.fell)
        self.pre_error = torch.zeros_like(self.min_gap)
        self.drift = torch.zeros_like(self.min_gap)
        self.last_speed = torch.zeros_like(self.min_gap)
        self.hit_ok = torch.zeros_like(self.fell)
        self.post_error = torch.zeros_like(self.min_gap)
        self.closed = torch.zeros_like(self.fell)

    def tick(self, k):
        return torch.minimum(self.bank.prefix + k - self.delay, self.end - self.delay + self.bank.prefix)

    def observe(self, k):
        b = self.bank
        ix = self.idx
        tick = self.tick(k)
        dx = tangent(self.q, self.v, b.q[ix, tick], b.v[ix, tick])
        return dx, dx

    def command(self, k, dx, a):
        b = self.bank
        ix = self.idx
        tick = self.tick(k)
        feedback = (b.K[ix, tick] @ dx[:, :, None]).squeeze(-1)
        return b.ctrl[ix, tick] + feedback.clamp(-0.60 * self.span, 0.60 * self.span) + a * self.scale

    def planned_position(self, at):
        return self.bank.q[self.idx, self.tick(at), :3]

    def motor_action(self, raw):
        return raw.tanh()

    @torch.no_grad()
    def advance(self, k, dx, raw):
        b = self.bank
        ix = self.idx
        was = self.record[:, 0] > 0.5
        a = self.motor_action(raw)
        self.ctrl[:, self.act] = self.command(k, dx, a)
        wp.capture_launch(self.graph, stream=self.stream)
        self.broken |= (self.overflow & self.mask).ne(0)
        hit = self.record[:, 0] > 0.5
        new = hit & ~was
        # Estimated direction-dependent recoil follows actual contact only.
        # The independent court re-computes J M^-1 J^T and contact at 2 kHz.
        strength = 0.005 * 1.72 * self.record[:, 8] / (1.0 + 0.005 / self.mass)
        self.v -= b.react[ix] * (strength * new)[:, None]
        active = k < self.end
        at = k + 1
        self.fell |= active & ((self.q[:, 2] < 0.33) | (self.q[:, 4:6].norm(dim=1) > 0.64))
        self.hit_ok |= new & active & ~self.fell & (self.record[:, 3] > 0.013)
        drift = (self.q[:, :3] - self.planned_position(at)).norm(dim=1)
        self.drift = torch.maximum(self.drift, drift * active)
        self.pre_error = torch.maximum(self.pre_error, drift * (at <= self.lead))
        self.last_speed = torch.maximum(
            self.last_speed, self.v[:, :3].norm(dim=1) * (at > self.end - 10) * active
        )
        target = b.finish[ix]
        choices = getattr(self, "choice", None)
        if choices is not None:
            target = target + choices.translation
        finish = (self.q[:, :2] - target).norm(dim=1)
        self.post_error = torch.where(at == self.end, finish, self.post_error)
        stable = (
            (~self.fell)
            & (self.last_speed < 0.45)
            & (finish < 0.29)
            & (self.q[:, 2] > 0.59)
            & (self.q[:, 4:6].norm(dim=1) < 0.184)
        )
        self.closed |= (at == self.end) & stable
        self.last = a
        return active, new, drift

    def assess(self):
        super().score()
        from .g1_arcs import arcs

        f = arcs(self.record[:, 1:7].contiguous(), self.side, self.empty, self.empty_lead, self.busy, 0.1)
        depth = f[:, 9] * (1.0 - 2.0 * self.side)
        good = (f[:, 8] > 0.5) & self.hit_ok & (depth > 0.0) & (depth <= 6.7) & (f[:, 10].abs() <= 2.59)
        return good

    def report(self):
        valid = self.assess()
        stats = torch.stack(
            [
                self.hit_ok,
                valid,
                self.closed,
                self.fell,
                valid & self.closed,
                self.pre_error,
                self.drift,
                self.post_error,
            ],
            dim=1,
        )
        metrics = ["hit", "inside", "stable", "fall", "both", "pre", "drift", "end"]

        def summarize(mask):
            return dict(zip(metrics, torch.round(stats[mask].mean(0), decimals=4).tolist(), strict=True))

        return dict(
            total=summarize(slice(None)),
            by_skill={
                k: summarize(self.idx == i) for i, k in enumerate(self.bank.names) if (self.idx == i).any()
            },
        )


def common(p):
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--hand", choices=["left", "right"], default="left")
    p.add_argument("--tail", type=int, default=50)
    p.add_argument("--broad", action="store_true")
    p.add_argument("--level", type=float, default=1.0)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--noise", type=float, default=0.006)
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--seed", type=int, default=44752)
    p.add_argument("--arm", type=float, default=0.09)
    p.add_argument("--substeps", type=int, default=20)
    p.add_argument("--collision", type=int, default=2)
    p.add_argument("--nconmax", type=int, default=160)
    p.add_argument("--njmax", type=int, default=1280)
    p.add_argument("--out", type=Path, required=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    args = p.parse_args()
    torch.set_num_threads(1)
    arena = Arena(args)
    t = monotonic()
    arena.reset(1.0, args.seed + 1)
    action = torch.zeros_like(arena.last)
    for k in range(arena.steps):
        dx = arena.observe(k)[1]
        arena.advance(k, dx, action)
        if k % 50 == 49:
            print(
                k + 1,
                round(monotonic() - t, 2),
                int(arena.fell.sum()),
                int(arena.hit_ok.sum()),
                int(arena.broken.sum()),
                flush=True,
            )
    report = arena.report()
    report.update(seconds=monotonic() - t, steps=int(arena.end.sum()))
    print(report["total"], report["seconds"], report["steps"])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
