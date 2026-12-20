"""Train a shared residual policy on complete physical shot cycles.

The student predicts a time-varying whole-body law. The residual sees
measured proprioception, mission-relative clock, incoming flight and the
current recovery error. It can change all 29 commands. Nothing is reset
at takeoff, impact or touchdown, including during missed shots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .deadline import advantage, log_probability, update
from .g1_cycle_reach import Response, residual
from .g1_cycle_recovery import (
    braking_score,
    explore,
    initial_states,
    initialize_correction,
    overlay,
    policy_id,
)
from .g1_cycle_warp import Arena, common


def features(dx, q, v, last, hand, age, tohit, finish, goal, inbound, desired, ball, passed):
    """Same observation and normalizations in GPU training and native play."""
    t = tohit * 0.01
    times = torch.stack(
        [
            age * 0.01,
            t,
            t.abs(),
            torch.tanh(t * 9.0),
            torch.exp(-8.0 * t.abs()),
            hand * 2.0 - 1.0,
            passed.float(),
        ],
        dim=1,
    )
    errors = torch.cat(
        [
            dx[:, :3] * 30.0,
            dx[:, 3:6] * 14.0,
            dx[:, 6:35] * 9.0,
            dx[:, 35:38] * 3.6,
            dx[:, 38:41] * 1.35,
            dx[:, 41:] * 0.65,
        ],
        dim=1,
    )
    target = torch.cat(
        [
            (finish - q[:, :2]) * 0.65,
            (goal - q[:, :3]) * 0.65,
            (inbound[:, :3] - goal) * 9.0,
            inbound[:, 3:] * 0.20,
            desired * 0.054,
        ],
        dim=1,
    )
    observed = torch.cat([(ball[:, :3] - q[:, :3]) * 0.25, ball[:, 3:] * 0.1], dim=1)
    observed = torch.where(passed[:, None], 0.0, observed)
    return torch.cat(
        [errors, q[:, 2:7], q[:, 7:], v[:, :6] * 0.39, v[:, 6:] * 0.14, last * 2.5, target, observed, times],
        dim=1,
    ).clamp(-5.0, 5.0)


class Actor(nn.Module):
    def __init__(self, width, hidden, initial_std):
        super().__init__()

        def network(dim):
            return nn.Sequential(
                nn.Linear(width, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden // 2),
                nn.SiLU(),
                nn.Linear(hidden // 2, dim),
            )

        self.actor = network(29)
        self.critic = network(1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd = nn.Parameter(torch.full((29,), float(np.log(initial_std))))

    def forward(self, x):
        return self.actor(x), self.logstd.clamp(-3.7, -0.8).exp(), self.critic(x).squeeze(-1)


def command_scale(span, hand, strength):
    x = span * 0.024
    x[12:15] = span[12:15] * 0.035
    j = 15 if hand == "left" else 22
    x[j : j + 7] = span[j : j + 7] * 0.05
    return x * strength


def gated_command(k, lead, lag, frozen, trained, active):
    """The action clock is shared. Pre-impact actions never enter suffix PPO."""
    due = k >= lead + lag
    return torch.where(due[:, None], trained, frozen), due & active


class Landing:
    """A residual policy trained only on post-swing transitions."""

    def __init__(self, path, repeat, strength, base=None):
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        cfg = ckpt["config"]
        self.correction_gain = cfg.get("correction_gain", 0.0)
        if not 0.0 <= self.correction_gain <= 4.0 or (
            self.correction_gain and (base is None or ckpt.get("prefix_actor_id") != policy_id(base.actor))
        ):
            raise ValueError("Incompatible anchor for post-impact correction")
        self.calibration = cfg.get("contact_policy")
        self.lag = cfg.get("landing_lag", 0)
        self.keys = set(cfg.get("keys") or [])
        if (
            not self.keys
            or not cfg.get("frozen_prefix")
            or not 9 <= self.lag <= 50
            or cfg["repeat"] != repeat
            or cfg["strength"] != strength
            or cfg["width"] != 195
        ):
            raise ValueError("Incompatible landing PPO or control timing")
        self.policy = Actor(cfg["width"], cfg["hidden"], cfg["std"]).eval()
        self.policy.load_state_dict(ckpt["actor"])

    @staticmethod
    def due(name, tick, at, lag, keys):
        return name in keys and tick >= at + lag


def preparation_credit(at, lead, release, q, v, sole, home):
    """Dense support proxy just before the *next* stroke can use the motors.

    The extra post-rollout tail is intentionally excluded. The independent
    match grader still requires measured bilateral force and a stable window.
    """
    active = (at >= lead + 50) & (at >= release - 60) & (at < release)
    position = (q[:, :2] - home).square().sum(1) / 0.15**2
    speed = v[:, :3].square().sum(1) / 0.24**2
    turn = v[:, 3:6].square().sum(1) / 2.2**2
    lean = q[:, 4:6].square().sum(1) / 0.12**2
    height = ((q[:, 2] - 0.56) / 0.13).clamp(0., 1.)
    feet = (1.0 - (sole.amax(1) - 0.003).clamp_min(0.) / 0.025).clamp_min(0.)
    return active * feet * height / (1.0 + position + speed + turn + lean)


class Course(Arena):
    brake = None

    def __init__(self, args):
        self.supports = None
        self.approach = None
        self.choice = None
        self.route_actor = None
        self.movement_bonus = getattr(args, "movement_bonus", 0.0)
        self.frozen_actor = None
        self.training = False
        self.field = None
        self.response = None
        self.swing_bank = None
        self.holding = False
        self.sensed = None
        super().__init__(args)
        self.scale = command_scale(self.span, args.hand, args.strength)
        bank = self.bank
        from .g1_cycle_banks import read_laws

        with read_laws(args.law) as z:
            blocks = [z[k + "_law"] for k in bank.names]
            self.window = max(map(len, blocks))
            law = np.stack([np.pad(r, ((self.window - len(r), 0), (0, 0), (0, 0))) for r in blocks])
            end = np.stack([z[k + "_endpoint"] for k in bank.names])
            adapt = np.stack([z.get(k + "_adapt", np.eye(7, 8)) for k in bank.names])
            shift = np.array([z.get(k + "_shift", 0.0) for k in bank.names])
            lift = np.array([z.get(k + "_lift", 0.0) for k in bank.names])
            self.combined = bool(z.get("combined", False))
            if getattr(args, "reflex", None):
                from .g1_cycle_swing import SwingBank

                if self.combined:
                    raise ValueError("Trained swing actors require additive response laws")
                self.swing_bank = SwingBank(args.reflex, args.guard, bank, z, args.hand, self.span)

        def put(x):
            return torch.as_tensor(x, device=self.device, dtype=torch.float32)

        self.joint_cost = getattr(args, "joint_cost", 0.0)
        if getattr(args, "joint_brake", 0.0):
            from .g1_cycle_brake import JointBrake

            self.brake = JointBrake.parallel(self.m, self.act, args.joint_brake, args.brake_lead)
        if self.joint_cost:
            self.limits_q = put(self.m.jnt_range[1:])
        self.response = put(law)
        from .g1_cycle_curriculum import RunningField, SupportStarts

        if getattr(args, "support_data", None):
            params = (args.support_data, bank, self.device, args.support_share)
            if getattr(args, "transfer_support", False):
                from .g1_cycle_starts import TransferStarts

                self.supports = TransferStarts(*params, priority=getattr(args, "transfer_priority", 0.))
            else:
                self.supports = SupportStarts(*params)
        if getattr(args, "field", None):
            self.field = RunningField(args.field, bank, self.device, args.field_scale, args.field_feedback)
        self.readiness = getattr(args, "readiness", 0.0)
        self.preparation = getattr(args, "preparation", 0.0)
        self.agility = getattr(args, "agility", 0.0)
        self.propulsion = getattr(args, "propulsion", 0.)
        self.lunge = getattr(args, "lunge", 0.)
        self.settlement_share = getattr(args, "settlement_share", 0.)
        if self.propulsion or self.lunge:
            from .load_measure import SoleLoad

            self.pressure_meter = SoleLoad(self.m, self.n, self.foot_capsules, self.stream)
        if self.agility:
            import warp as wp

            self.feet = put(self.foot_capsules).long()
            self.size = put(self.m.geom_size[self.foot_capsules, :2])
            self.geom_pos = wp.to_torch(self.data.geom_xpos)
            self.geom_rot = wp.to_torch(self.data.geom_xmat)
        self.lengths = put([len(r) for r in blocks]).long()
        self.endpoints = put(end)
        self.last_intercept = bank.prefix + max(bank.docs[k]["lead"] for k in bank.names) + 8
        self.earliest_refresh = min(bank.docs[k]["lead"] for k in bank.names) - max(30, self.window)
        self.shifts = put(shift)
        self.maps = put(adapt)
        self.inverse = None
        if args.inverse:
            from .g1_cycle_inverse import Inverse

            model, keys = Inverse.load(args.inverse)
            self.inverse = model.to(self.device)
            self.invk = put([keys.index(k) for k in bank.names]).long()
            self.limits = put([0.092, 0.104, 0.063, 0.104, 0.104, 0.104, 1.7])
        forecast = bank.trials[:, :, 7:13].cpu().numpy()
        target = residual(
            end[:, None, :], forecast, bank.out.cpu().numpy()[:, None, :], args.margin + lift[:, None]
        )
        self.targets = put(target)
        self.base_margin = put(args.margin + lift)
        self.inverse_mass = put(end[:, 7])
        self.probs = put(
            [
                args.focus
                if np.linalg.norm(bank.docs[k]["outgoing"]) > 32.0 or k.startswith(("mid75", "ret58"))
                else 1.0
                for k in bank.names
            ]
        )
        if self.field is not None:
            self.field.reset(bank, self.idx, self.job, self.offset)
        if getattr(args, "choose_motion", False):
            from .g1_cycle_choice import Choice

            self.choice = Choice(bank, args)
        self.width = self.observation(0, self.observe(0)[1]).shape[1]

    def sample_indices(self, rng):
        prior = getattr(self.bank, "drill_prior", None)
        if prior is not None:
            weights = prior * self.probs if getattr(self, "focus", False) else prior
            return torch.multinomial(weights, self.n, replacement=True, generator=rng)
        if getattr(self, "focus", False):
            return torch.multinomial(self.probs, self.n, replacement=True, generator=rng)
        return super().sample_indices(rng)

    @torch.no_grad()
    def reset(self, amplitude, seed):
        super().reset(amplitude, seed)
        self.offset = torch.zeros_like(self.q[:, :2])
        if self.response is not None and getattr(self.args, "sight_watch", 0):
            from .g1_cycle_sight import SensedPlan

            self.sensed = None
            self.sensed = SensedPlan(self, seed, amplitude)
            return
        if self.response is not None:
            self.offset = self.shifts[self.idx, None] * (self.q[:, :2] - self.bank.q[self.idx, 0, :2])
            y = self.targets[self.idx, self.choices]
            y[:, :2] -= self.offset
            aim_offset = self.offset
            if self.field is not None:
                correction = self.field.reset(self.bank, self.idx, self.job, self.offset)
                y -= correction[:, :7]
                aim_offset = aim_offset + correction[:, :2]
                delta = self.desired - self.job[:, 10:13]
                delta[:, 2] += self.args.margin
                y[:, 6] += 0.005 / 1.72 * correction[:, 7] * delta.norm(dim=1)
            if getattr(self.args, "request_noise", 0.0):
                from .g1_cycle_curriculum import vary_return

                rng = torch.Generator(device=self.device).manual_seed(seed + 513013)
                jitter = torch.rand(self.desired.shape, generator=rng, device=self.device) * 2.0 - 1.0
                width = self.desired.new_tensor([0.45, 0.90, 0.36]) + self.desired.abs() * 0.032
                change = jitter * width * self.args.request_noise * amplitude
                y += vary_return(
                    self.desired,
                    self.arrival,
                    self.inverse_mass[self.idx],
                    change,
                    self.base_margin[self.idx],
                )
                self.desired += change
            if self.swing_bank is not None:
                flight = self.job[:, 7:13].clone()
                flight[:, :2] -= aim_offset
                self.swing_bank.reset(self.idx, self.lead, flight, self.desired)
            mat = self.maps[self.idx]
            self.aim = (mat[:, :, :7] @ y[:, :, None]).squeeze(-1) + mat[:, :, 7]
            if self.inverse is not None:
                adjust = self.inverse(self.invk[self.idx], self.aim) - self.aim
                self.aim += self.args.blend * adjust.clamp(-self.limits, self.limits)

    def reference(self, k):
        b, ix, tick = self.bank, self.idx, self.tick(k)
        q, v = b.q[ix, tick], b.v[ix, tick]
        if self.approach is not None:
            q, v = self.approach.reference(k - self.delay, q, v)
        if self.field is not None:
            extra = self.field.current(k - self.delay)
            q += extra[:, :36]
            q[:, 3:7] /= q[:, 3:7].norm(dim=1, keepdim=True)
            v += extra[:, 36:71]
        return q, v

    def planned_position(self, at):
        position = super().planned_position(at)
        if self.approach is not None:
            position, _ = self.approach.reference(at - self.delay, position, None)
        if self.field is not None:
            position += self.field.current(at - self.delay)[:, :3]
        position[:, :2] += self.offset
        return position

    def observe(self, k):
        if self.sensed is not None:
            self.sensed.update(self, k)
        if self.field is not None or self.approach is not None:
            from .g1_swing_warp import tangent

            q, v = self.reference(k)
            dx = tangent(self.q, self.v, q, v)
        else:
            dx = super().observe(k)[1]
        dx[:, :2] -= self.offset
        return dx, dx

    def observation(self, k, dx):
        b, ix = self.bank, self.idx
        passed = (self.record[:, 0] > 0.5) | (k > self.lead + 8)
        ref, speed = self.reference(k)
        ref[:, :2] += self.offset
        finish, goal = b.finish[ix], b.goal[ix]
        if self.choice is not None and self.choice.portable:
            shift = getattr(self.choice, "translation", None)
            if shift is not None:
                finish += shift
                goal[:, :2] += shift
        return features(
            dx,
            ref,
            speed,
            self.last,
            self.side,
            k - self.delay,
            self.lead - k,
            finish,
            goal,
            self.job[:, 7:13] if self.sensed is None else self.sensed.latest,
            self.desired,
            self.ball if self.sensed is None else self.sensed.sensor.state,
            passed,
        )

    def motor_command(self, u):
        if self.brake is not None:
            u = self.brake.batch(self.q[:, 7:], self.v[:, 6:], u)
        if getattr(self.args, "motor_noise", 0.0):
            u = torch.lerp(u + self.bias, self.ctrl[:, self.act], self.lag)
        return u

    def command(self, k, dx, a):
        if self.holding:
            idle = super().command(k, dx, torch.zeros_like(a))
            return self.motor_command(idle)
        b, ix = self.bank, self.idx
        tick = self.tick(k)
        at = k - self.lead + self.window
        valid = ((at >= 0) & (at < self.window))[:, None, None]
        ctl = self.response[ix, at.clamp(0, self.window - 1)] * valid
        K = b.K[ix, tick] + ctl[:, :, :70]
        command = b.ctrl[ix, tick]
        if self.approach is not None:
            command, K = self.approach.control(k - self.delay, command, K)
        if self.field is not None:
            age = k - self.delay
            command += self.field.current(age)[:, 71:]
            if self.field.gains is not None:
                K += self.field.matrix(age)
        feedback = (K @ dx[:, :, None]).squeeze(-1)
        motion = (ctl[:, :, 70:] @ self.aim[:, :, None]).squeeze(-1)
        if self.combined:
            extra = (feedback + motion).clamp(-0.60 * self.span, 0.60 * self.span)
        else:
            extra = feedback.clamp(-0.60 * self.span, 0.60 * self.span) + motion
        guided = command + extra
        result = guided + a * self.scale
        if self.swing_bank is not None:
            result = self.swing_bank.apply(k, dx, b.ctrl[ix, tick], guided, result)
        return self.motor_command(result)

    def outcome(self, k, dx, raw):
        last = self.last
        alive = ~self.fell
        active, new, drift = self.advance(k, dx, raw)
        at = k + 1
        qref, vref = self.reference(at)
        velocity = (self.v[:, :3] - vref[:, :3]).square().sum(1)
        orient = (self.q[:, 3:7] * qref[:, 3:7]).sum(1).square()
        joints = (self.q[:, 7:] - qref[:, 7:]).square().mean(1)
        # Dense credit for following the run, takeoff and landing. Match
        # angular and translational motion, including the free-flight phase.
        r = 0.018 / (1.0 + (drift / 0.048).square()) + 0.011 / (1.0 + velocity / 0.38**2)
        r += 0.008 / (1.0 + (1.0 - orient).clamp_min(0.0) / 0.003) + 0.004 / (1.0 + joints / 0.09**2)
        r -= 0.004 * self.last.square().mean(1) + 0.002 * (self.last - last).square().mean(1)
        r -= 1.7 * (self.fell & alive)
        if self.joint_cost:
            # Use the same prediction horizon as the motor filter when
            # enabled. Limit excess is always measured on the plant state.
            q, v = self.q[:, 7:], self.v[:, 6:]
            lo, hi = self.limits_q.unbind(1)
            excess = torch.maximum(q - hi, lo - q).clamp_min(0.0).amax(1)
            future = q + v * (self.brake.lead if self.brake is not None else 0.010)
            risk = torch.maximum(future - hi, lo - future).clamp_min(0.0).amax(1)
            self.peak_excess = torch.maximum(self.peak_excess, excess * active * alive)
            r -= self.joint_cost * (
                0.065 * (excess / 0.080).clamp_max(2.0).square()
                + 0.018 * (risk / 0.13).clamp_max(2.0).square()
            )
        # Contact and floor placement are evaluated after the full cycle
        # and credited to the action block in which contact was measured.
        r += 0.6 * new
        at_goal = at == self.end
        r += at_goal * (
            1.75 * self.closed
            + 0.55 / (1.0 + (self.last_speed / 0.15).square())
            + 0.5 / (1.0 + (self.post_error / 0.065).square())
        )
        if self.frozen_actor is not None:
            # Increase the relative credit of braking and returning to support.
            # A missed shuttle is still simulated all the way through landing.
            late = at > self.lead + self.args.landing_lag
            scale = getattr(self.args, "braking", 0.0)
            if scale:
                r += (
                    scale
                    * (0.036 * late + 0.023 * (at > self.end - 40) + 1.2 * at_goal)
                    * braking_score(self.q, self.v, qref, vref)
                )
            upright = ((self.q[:, 2] - 0.38) / 0.29).clamp(0, 1)
            quiet = 1.0 / (1.0 + (drift / 0.073).square() + velocity / 0.32**2)
            tilt = 1.0 / (1.0 + (1.0 - orient).clamp_min(0.0) / 0.009)
            r += late * (0.018 * upright * quiet + 0.013 * tilt - 4.0 * self.fell)
            r += at_goal * (
                2.5 * self.closed
                + 1.3 / (1.0 + (self.last_speed / 0.09).square())
                + 0.8 / (1.0 + (self.post_error / 0.04).square())
            )
        if self.agility:
            # The current geometry defines the air/ground phase independently
            # of the nominal swing clock. Propulsion also samples solved forces.
            sole = (
                self.geom_pos[:, self.feet, 2]
                - self.size[:, :, 0]
                - self.size[:, :, 1] * self.geom_rot[:, self.feet, 2, 2].abs()
            ).amin(dim=2)
            if self.propulsion or self.lunge:
                load, _ = self.pressure_meter.read(self.data)
                self.push_trace.append(torch.cat((
                    sole.amin(1, keepdim=True), load, (new & active & alive)[:, None],
                    self.q[:, :2], self.v[:, :2].norm(dim=1, keepdim=True),
                ), dim=1))
            high = self.desired.norm(dim=1) > 34.0
            up = (sole.amin(dim=1) / 0.075).clamp(0.0, 1.0)
            before = at < self.lead
            run = self.v[:, :2].norm(dim=1).clamp_max(3.9)
            planned = vref[:, :2].norm(dim=1)
            fast = ((run - 1.3) / 1.3).clamp(0.0, 1.0) * (planned > 1.9)
            # Require real acceleration, a downward return while airborne,
            # deceleration after impact and both feet back on the court.
            power = (self.record[:, 4:7].norm(dim=1) / 45.0).clamp(0.0, 1.0)
            down = (-self.record[:, 6] / 2.0).clamp(0.0, 1.0)
            swing = new * high * up * power * (0.45 + 0.55 * down)
            if self.route_actor is not None:
                # Attribute actual horizontal acceleration, displacement and
                # airborne downward contact to the route chosen in support.
                self.run_peak = torch.maximum(self.run_peak, run * before * alive * active)
                distance = (self.q[:, :2] - self.route_start).norm(dim=1)
                approach = (distance / 0.80).clamp(0, 1) * (self.run_peak / 2.0).clamp(0, 1)
                contact = new & active & alive & (self.record[:, 3] > 1.42)
                self.route_power += approach * contact * up * power * down
                if self.movement_bonus:
                    live = active & alive
                    self.movement_samples.append(
                        torch.cat(
                            [self.q[:, :2], run[:, None], sole, live[:, None], (live & new)[:, None]], dim=-1
                        )
                    )
            brake = (at > self.lead + 10) & (at > self.end - 48)
            support = (1.0 - sole.amax(dim=1).clamp_min(0.0) / 0.025).clamp_min(0.0)
            settle = brake * support / (1.0 + run.square() / 0.17**2)
            r += self.agility * (0.008 * before * fast + 0.95 * swing + 0.016 * settle)
            if self.preparation:
                home = self.bank.finish[self.idx]
                if self.choice is not None:
                    home = home + self.choice.translation
                release = self.end - self.args.tail
                early = preparation_credit(at, self.lead, release, self.q, self.v, sole, home)
                r += self.preparation * 0.055 * early
        if self.readiness:
            # Learn to start the next run without requiring ideal feet or
            # compensating for a previous landing via a pose reset.
            legs = (self.q[:, 7:19] - qref[:, 7:19]).square().sum(1)
            quiet = self.v[:, :3].square().sum(1) + 0.025 * self.v[:, 6:18].square().mean(1)
            ready = 1.0 / (1.0 + legs / 0.10**2 + quiet / 0.12**2 + drift.square() / 0.05**2)
            braking = at > self.end - 35
            r += self.readiness * ready * (0.021 * braking + 1.35 * at_goal)
        return r * active * alive, new & active & alive

    @torch.no_grad()
    def rollout(self, actor, train, seed, amplitude):
        self.training = train
        self.focus = train and self.args.focus != 1.0
        self.reset(amplitude, seed)
        if self.propulsion or self.lunge:
            self.push_trace = []
            self.push_start = self.q[:, :2].clone()
        if self.joint_cost or self.route_actor is not None:
            self.peak_excess = self.q.new_zeros(self.n)
        if self.route_actor is not None:
            self.run_peak = self.q.new_zeros(self.n)
            self.route_power = self.q.new_zeros(self.n)
            self.route_start = self.q[:, :2].clone()
            self.movement_samples = []
        steps = self.args.repeat
        buffer = []
        begin = 0 if self.sensed is None else self.sensed.watch
        for k in range(begin, self.steps, steps):
            _, dx = self.observe(k)
            x = self.observation(k, dx)
            mu, std, v = actor(x)
            raw = explore(mu, std, getattr(self.args, "recovery_pairs", False)) if train else mu
            live = (k < self.end) & ~self.fell
            if self.frozen_actor is not None:
                anchor = self.frozen_actor(x)
                raw, live = gated_command(k, self.lead, self.args.landing_lag, anchor, raw, live)
                if getattr(self.args, "correction_gain", 0.0):
                    # LandingCourse starts on the first eligible tick. Do
                    # not feed projected controls back into the PPO density.
                    self.correction = overlay(x, anchor, raw, self.args.correction_gain)
            old = log_probability(raw, mu, std)
            r = torch.zeros_like(v)
            touch = torch.zeros_like(self.fell)
            for s in range(k, min(self.steps, k + steps)):
                if s != k:
                    dx = self.observe(s)[1]
                score, new = self.outcome(s, dx, raw)
                r += score
                touch |= new
            done = (k + steps >= self.end) | self.fell
            buffer.append((x, raw, old, v, r, live, done, touch))
        if self.broken.any():
            raise ArithmeticError("MuJoCo Warp ran out of contact capacity")
        inside = self.assess()
        error = (self.record[:, 4:7] - self.desired).norm(dim=1)
        reward = (
            1.3 * inside
            + 0.55 * self.cleared
            + 0.48 / (1.0 + (error / 1.8).square())
            - 0.15 * self.record[:, 7]
        )
        reward += self.agility * (0.85 * (inside & self.closed) + 0.60 / (1.0 + (error / 0.72).square()))
        if self.settlement_share:
            finish = self.agility * (0.85 * (inside & self.closed & ~self.fell))
        if self.propulsion or self.lunge:
            from .g1_cycle_push import lunge_credit, propulsion_credit

            measured = torch.stack(self.push_trace)
            self.push_trace.clear()
            if self.propulsion:
                push = propulsion_credit(measured, self.push_start, self.record,
                                         inside, self.closed, self.fell)
                reward += self.propulsion * push["reward"]
                if self.settlement_share:
                    finish += self.propulsion * push["reward"]
            if self.lunge:
                approach = lunge_credit(measured, self.push_start, self.record,
                                        inside, self.closed, self.fell, self.end - begin, self.peak_excess)
                reward += self.lunge * approach["reward"]
                if self.settlement_share:
                    finish += self.lunge * approach["reward"]
        if self.movement_bonus:
            from .g1_cycle_options import movement_credit

            mobility = movement_credit(
                torch.stack(self.movement_samples), self.route_start, self.record, inside,
                self.closed, self.fell, self.peak_excess,
            )
            self.movement_samples.clear()
            reward += self.movement_bonus * mobility
        r, live, done, touch = [torch.stack(a) for a in list(zip(*buffer, strict=True))[4:]]
        r += reward * touch
        if self.settlement_share:
            from .g1_cycle_push import settlement_credit

            r += settlement_credit(touch, live, done, finish, self.settlement_share)
        ret = dict(
            steps=int(self.end.sum()),
            policy_steps=int(live.sum()),
            mean_return=float(r.sum(0).mean()),
            **self.report(),
        )
        if self.lunge:
            ret["lunge"] = {key: int(approach[key].sum())
                            for key in ("low", "good", "switched", "stopped", "complete")}
            ret["lunge"]["weighted_reward"] = float(self.lunge * approach["reward"].mean())
        if self.propulsion:
            ret["takeoff"] = dict(
                smash=int(push["smash"].sum()), cycle=int(push["cycle"].sum()),
                airborne_with_push=int(push["bilateral"].sum()),
                mean_impulse_ns=push["impulse"].mean(0).tolist(),
                weighted_reward=float(self.propulsion * push["reward"].mean()),
            )
        if hasattr(self, "ground_table"):
            from .g1_cycle_ground import report as surface_report

            ret["surfaces"] = surface_report(self, inside)
        if self.sensed is not None:
            ret["sensing"] = self.sensed.report()
        if self.choice is not None:
            ret["choice"] = self.choice.report(self, inside)
        if self.route_actor is not None:
            from .g1_cycle_options import credit

            payoff = credit(self.hit_ok, inside, self.closed, self.fell, self.route_power, self.peak_excess)
            if self.movement_bonus:
                payoff += 0.5 * self.movement_bonus * mobility
                ret["supported_move"] = float((mobility * self.choice.accept).mean())
            ret["route_reward"] = float((payoff * self.choice.accept).mean())
            ret["running_swing"] = float((inside * self.closed * self.route_power).mean())
            if train:
                self.route_batch = self.route_actor.finish(
                    self.choice.routes.sample, self.choice.accept, payoff
                )
                self.choice.routes.sample = None
        if self.joint_cost:
            ret["joint_excess_p90"] = float(torch.quantile(self.peak_excess, 0.90))
            ret["joint_excess_over_0.10"] = float((self.peak_excess > 0.1).float().mean())
        if self.supports is not None:
            ret["from_rallies"] = int(self.perturbed.sum())
            ret["rally_return_stable"] = float(
                (inside & self.closed & self.perturbed).sum() / self.perturbed.sum().clamp_min(1)
            )
        if not train:
            return ret, None
        x, u, old, v = [torch.stack(a) for a in list(zip(*buffer, strict=True))[:4]]
        gae = advantage(r, v, done, torch.zeros_like(v[-1]), gamma=0.995, lam=0.963)
        return ret, [a[live] for a in (x, u, old, v, gae)]


class LandingCourse(Course):
    """PPO from measured post-swing states, leaving the stroke policy fixed."""

    def __init__(self, args):
        from .g1_cycle_recovery import Recovery

        self.recovery = None
        self.correction = None
        super().__init__(args)
        self.recovery = Recovery(
            args.impact_states, self.bank, self.device, args.landing_lag, args.repeat, args.hard_share
        )
        self.steps = self.recovery.steps + args.tail

    @torch.no_grad()
    def reset(self, amplitude, seed):
        if self.recovery is None:
            return super().reset(amplitude, seed)
        # Initialize bookkeeping only. The plant state is replaced exactly
        # once, before the first simulated step of this training episode.
        Arena.reset(self, 0.0, seed)
        start = initial_states(
            self.recovery,
            self.training,
            self.n,
            seed,
            getattr(self.args, "recovery_noise", 0.0),
            getattr(self.args, "recovery_pairs", False),
        )
        self.source = start
        self.idx = start["motion"]
        self.mass.copy_(self.bank.mass[self.idx])
        self.q.copy_(start["q"])
        self.v.copy_(start["v"])
        self.ctrl[:, self.act] = start["previous"]
        self.last.copy_(start["last"])
        self.bias, self.lag = start["bias"], start["response"][:, None]
        self.offset = start["offset"]
        self.delay = -start["age"]
        self.lead = -start["lag"]
        self.end = self.lead + self.bank.follow[self.idx] + self.args.tail
        self.job[:, 7:13] = start["forecast"]
        self.desired = start["desired"]
        self.ball.zero_()
        self.ball[:, 2] = -10.0  # isolate the suffix from any new ball or contact bonus

    def motor_action(self, raw):
        return self.correction if self.correction is not None else super().motor_action(raw)

    def command(self, k, dx, a):
        guided = Arena.command(self, k, dx, a)
        return torch.lerp(guided + self.bias, self.ctrl[:, self.act], self.lag)

    def assess(self):
        if self.hit_ok.any() or (self.record[:, 0] > 0.5).any():
            raise RuntimeError("Unexpected shuttle contact during recovery training")
        self.cleared = torch.zeros_like(self.hit_ok)
        return self.cleared

    def report(self):
        failed = self.source["fell"]
        unique = (
            min(self.n, int(self.recovery.size[0]))
            if not self.training
            else int(self.source["seed"].unique().numel())
        )

        def stats(active):
            count = active.sum()

            def rate(mask):
                return float((active & mask).sum() / count.clamp_min(1))

            return dict(
                count=int(count),
                stable=rate(self.closed),
                fall=rate(self.fell),
                original_fall=rate(failed),
                original_stable=rate(self.source["stable"]),
                speed=float(self.last_speed[active].mean()) if count else None,
            )

        return dict(
            total=stats(torch.ones_like(failed)),
            previously_fell=stats(failed),
            previously_stable=stats(self.source["stable"]),
            unique_starts=unique,
            landing_only=True,
        )


class Reactive(Response):
    def __init__(self, path, law=None, strength=None):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        cfg = SimpleNamespace(**saved["config"])
        super().__init__(law or cfg.law, margin=cfg.margin)
        if getattr(cfg, "inverse", None):
            self.load_inverse(cfg.inverse, cfg.blend)
        if getattr(cfg, "frozen_prefix", None):
            raise ValueError("Use a post-swing checkpoint with --landing-policy and its original --policy")
        self.landing = None
        self.landing_bank = {}
        self.release = None
        self.arm_guard = 0.0
        self.windup = None
        self.pitch = None
        self.rescue = None
        self.policy = Actor(cfg.width, cfg.hidden, cfg.std)
        self.policy.load_state_dict(saved["actor"])
        self.policy.eval()
        self.repeat = cfg.repeat
        self.strength = cfg.strength if strength is None else strength

    def reset(self, p, i, delay, forecast, desired):
        super().reset(p, i, delay, forecast, desired)
        self.last = np.zeros(29)
        self.begin = delay
        self.end = delay + p.docs[i]["lead"]
        offset = getattr(p, "translation", np.zeros(2))
        self.finish = p.docs[i]["finish_home"] + offset
        self.goal = p.docs[i]["point"] + np.r_[offset, 0.0]
        self.inbound = forecast
        self.desired = desired
        self.residual_scale = command_scale(p.limit / p.kp, p.hand, self.strength)

    @torch.no_grad()
    def observe(self, p, j, state):
        super().observe(p, j, state)
        if getattr(self, "isolated", False):
            return
        if j % self.repeat == 0:
            dx = np.empty(70)
            import mujoco

            mujoco.mj_differentiatePos(p.m, dx[:35], 1.0, p.nom[j], p.d.qpos)
            dx[35:] = p.d.qvel - p.speed[j]
            passed = state is None or j > self.end + 8
            inputs = [
                dx,
                p.nom[j],
                p.speed[j],
                self.last,
                int(p.hand == "right"),
                j - self.begin,
                self.end - j,
                self.finish,
                self.goal,
                self.inbound,
                self.desired,
                np.zeros(6) if passed else state,
            ]
            x = features(
                *[torch.as_tensor(z, dtype=torch.float32)[None] for z in inputs], torch.tensor([passed])
            )
            policy = self.policy
            lnd = self.landing
            if self.landing_bank:
                lnd = self.landing_bank.get(p.book.selected, lnd)
            if lnd is not None and lnd.due(self.name, j, self.end, lnd.lag, lnd.keys):
                policy = lnd.policy
            raw = policy.actor(x)
            if policy is not self.policy and lnd.correction_gain:
                result = overlay(x, self.policy.actor(x), raw, lnd.correction_gain)
            else:
                result = raw.tanh()
            self.last = result[0].numpy()
        command = self.residual_scale * self.last
        if self.swing is not None and self.swing.active(j):
            command[self.swing.arm] = 0.0
        p.u[j] += command
        if self.rescue is not None and j == self.end - self.rescue.window and state is not None:
            self.rescue.observe(p, self, j, state)
        if self.windup is not None and j == self.end - 6 and state is not None:
            correction = self.windup.apply(p, self, j, state)
            if correction is not None and getattr(p, "latest", None) is not None:
                p.latest["windup"] = dict(at=.01*j, **correction)
        if self.arm_guard:
            from .g1_cycle_envelope import protect

            protect(p, self, j, state, self.arm_guard)
        if self.pitch is not None and state is not None and j == self.end - self.pitch.window:
            correction = self.pitch.apply(p, self, j, state)
            if correction is not None and getattr(p, "latest", None) is not None:
                p.latest["pitch"] = dict(at=.01*j, **correction)
        follow = getattr(self, "follow", None)
        if (
            follow is not None
            and j == self.end
            and (self.name in follow.names or self.parent in follow.names)
        ):
            follow.apply(p, j)
        if self.release is not None and j == self.end + 2:
            action = self.release.apply(p, j)
            if action is not None and getattr(p, "latest", None) is not None:
                p.latest["release"] = action


@torch.no_grad()
def scale_exploration(policy, factor):
    """Start a new fine-tuning branch with narrower or wider actor noise."""
    if not 0.1 <= factor <= 2.0:
        raise ValueError("Invalid exploration ratio")
    # Keep the deterministic controller and value model intact.
    policy.logstd.clamp_(-3.7, -0.8).add_(float(np.log(factor))).clamp_(-3.7, -0.8)


def save_due(updates, interval, evaluating):
    """Every evaluation is restartable, including the final partial interval."""
    if interval < 1:
        raise ValueError("Checkpoint cadence must be positive")
    return evaluating or updates % interval == 0


def train(args):
    if getattr(args, "transfer_priority", 0.) and not getattr(args, "transfer_support", False):
        raise ValueError("Priority requires transferred starts")
    if getattr(args, "transfer_support", False) and not args.support_data:
        raise ValueError("Transferred starts require measured support batches")
    cadence = getattr(args, "save_every", 1)
    if cadence < 1 or args.every < 1:
        raise ValueError("Checkpoint and evaluation intervals must be positive")
    watch = getattr(args, "sight_watch", 0)
    if getattr(args, "choose_motion", False):
        if not watch or not 0.0 <= args.court_share <= 1.0 or not 0.0 < args.sight_radius < 1.0:
            raise ValueError("Motion selection requires delayed sensing, a legal share and positive radius")
    elif getattr(args, "court_share", 0.0) or getattr(args, "sight_portable", False):
        raise ValueError("Free serves require --choose-motion")
    if (getattr(args, "sight_picker", None) or getattr(args, "sight_footwork", None)) and not getattr(
        args, "choose_motion", False
    ):
        raise ValueError("Approach selection requires --choose-motion")
    if watch and (not 0 <= args.sight_delay < watch <= 20 or watch % args.repeat):
        raise ValueError(
            "Use a decision tick after the delay, aligned to the policy period, no later than 200 ms"
        )
    share = getattr(args, "settlement_share", 0.)
    if not 0. <= share <= 1. or (share and (
        not args.agility or getattr(args, "impact_states", None) or getattr(args, "recovery_pairs", False)
    )):
        raise ValueError("Settlement credit requires full agility rollouts and a share in [0, 1]")
    lunge = getattr(args, "lunge", 0.)
    if not 0. <= lunge <= 6. or (lunge and (
        not args.agility or not args.joint_cost or getattr(args, "impact_states", None)
        or getattr(args, "recovery_pairs", False)
    )):
        raise ValueError("Low returns require full active cycles, agility and joint measurement")
    push = getattr(args, "propulsion", 0.)
    if not 0. <= push <= 6. or (push and (
        not args.agility or getattr(args, "impact_states", None) or getattr(args, "recovery_pairs", False)
    )):
        raise ValueError("Use a propulsion reward up to 6 with full active agility cycles")
    early = getattr(args, "preparation", 0.0)
    if not 0.0 <= early <= 5.0 or (early and not args.agility):
        raise ValueError("Use a preparation reward in [0, 5] with a positive agility term")
    learn_routes = getattr(args, "train_routes", False)
    bonus = getattr(args, "movement_bonus", 0.0)
    if not 0 <= bonus <= 4 or (bonus and not learn_routes):
        raise ValueError("Movement bonus requires route training and a scale from 0 to 4")
    if learn_routes and (not getattr(args, "sight_picker", None) or not args.agility):
        raise ValueError("--train-routes requires a sight picker and a positive agility term")
    if getattr(args, "guard", None) and not args.reflex:
        raise ValueError("--guard requires --reflex")
    if not 0.0 <= getattr(args, "joint_cost", 0.0) <= 5.0:
        raise ValueError("Invalid joint penalty")
    if not 0.0 <= getattr(args, "joint_brake", 0.0) <= 1.0 or not 0.0 < getattr(args, "brake_lead", 0.009) <= 0.02:
        raise ValueError("Invalid motor brake strength or lead")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(exist_ok=False, parents=True)
    gain = getattr(args, "correction_gain", 0.0)
    if not 0.0 <= gain <= 4.0 or (gain and not getattr(args, "impact_states", None)):
        raise ValueError("Additive control is only available for post-impact starts")
    paired = getattr(args, "recovery_pairs", False)
    braking = getattr(args, "braking", 0.0)
    if (braking or paired) and not getattr(args, "impact_states", None):
        raise ValueError("Paired exploration or braking requires --impact-states")
    if not 0.0 <= braking <= 4.0 or (paired and (args.worlds < 2 or args.worlds % 2)):
        raise ValueError("Check braking coefficient or number of paired worlds")
    disturbance = getattr(args, "recovery_noise", 0.0)
    if not 0.0 <= disturbance <= 2.0 or (disturbance and not getattr(args, "impact_states", None)):
        raise ValueError("Recovery perturbations need post-swing training states")
    task_cls = Course
    if getattr(args, "contact_policy", None) and getattr(args, "surface_noise", 0.0):
        raise ValueError("Use either a calibrated surface or randomized training worlds")
    if getattr(args, "impact_states", None):
        if (
            not getattr(args, "frozen_prefix", None)
            or watch
            or learn_routes
            or args.field
            or args.reflex
            or args.support_data
            or args.choose_motion
            or not args.motor_noise
        ):
            raise ValueError("Use fixed motion landing PPO with motor noise and no live prefix")
        task_cls = LandingCourse
    tasks = [task_cls(SimpleNamespace(**dict(vars(args), hand=h))) for h in args.hands]
    width = tasks[0].width
    cfg = json.loads(json.dumps(dict(vars(args), width=width, version=1), default=str))
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    actor = Actor(width, args.hidden, args.std).cuda()
    opt = torch.optim.AdamW(
        [
            dict(params=actor.actor.parameters(), lr=args.lr),
            dict(params=actor.critic.parameters(), lr=args.lr * 2.5),
            dict(params=[actor.logstd], lr=args.lr),
        ],
        weight_decay=0.0005,
        fused=True,
    )
    updates = steps = policy_steps = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        actor.load_state_dict(saved["actor"])
        opt.load_state_dict(saved["opt"])
        if getattr(args, "resume_lr", None) is not None:
            if not 0.0 < args.resume_lr <= 0.01:
                raise ValueError("Invalid adaptation rate")
            for param, factor in zip(opt.param_groups, (1.0, 2.5, 1.0), strict=True):
                param["lr"] = factor * args.resume_lr
        steps, policy_steps, updates = [saved[k] for k in ("steps", "policy_steps", "updates")]
        torch.cuda.set_rng_state(saved["rng"])
    noise_factor = getattr(args, "resume_exploration", None)
    if noise_factor is not None:
        if not args.resume:
            raise ValueError("Changing exploration requires an existing policy")
        scale_exploration(actor, noise_factor)
    route_actor = None
    if learn_routes:
        from .g1_cycle_options import RoutePPO

        prior = saved.get("route") if args.resume else None
        route_actor = RoutePPO("cuda", args.route_temperature, prior)
        for task in tasks:
            task.route_actor = route_actor
    if getattr(args, "frozen_prefix", None):
        if (
            not args.keys
            or not 9 <= args.landing_lag <= 50
            or learn_routes
            or getattr(args, "choose_motion", False)
        ):
            raise ValueError("Specify a fixed set of skills and post-swing delay of 9 to 50 ticks")
        base = torch.load(args.frozen_prefix, map_location="cpu", weights_only=True)
        conf = base["config"]
        if conf["repeat"] != args.repeat or conf["strength"] != args.strength or conf.get("frozen_prefix"):
            raise ValueError("Incompatible prefix policy")
        initial = Actor(conf["width"], conf["hidden"], conf["std"])
        initial.load_state_dict(base["actor"])
        frozen = initial.actor.eval().requires_grad_(False).cuda()
        for task in tasks:
            task.frozen_actor = frozen
    anchor_id = None
    previous_gain = saved["config"].get("correction_gain", 0.0) if args.resume else 0.0
    if previous_gain and gain != previous_gain:
        raise ValueError("Changing the landing action map on resume is unsupported")
    if gain:
        anchor_id = policy_id(initial.actor)
        if previous_gain:
            if saved.get("prefix_actor_id") != anchor_id:
                raise ValueError("Frozen policy changed during continuation")
        else:
            initialize_correction(actor, opt)
    start = monotonic()

    def save():
        tmp = args.out / "latest.tmp"
        torch.save(
            dict(
                actor=actor.state_dict(),
                prefix_actor_id=anchor_id,
                opt=opt.state_dict(),
                route=route_actor.state() if route_actor is not None else None,
                config=cfg,
                rng=torch.cuda.get_rng_state(),
                steps=steps,
                policy_steps=policy_steps,
                updates=updates,
            ),
            tmp,
        )
        tmp.replace(args.out / f"policy_{updates:05}.pt")

    def collect(training, seed, amplitude):
        nonlocal steps, policy_steps, updates
        reports = []
        results = []
        for i, task in enumerate(tasks):
            info, roll = task.rollout(actor, training, seed + i, amplitude)
            reports.append(info)
            if training:
                results.append(roll)
                steps += info["steps"]
                policy_steps += info["policy_steps"]
        fit = None
        if training:
            fit = update(
                actor,
                opt,
                *[torch.cat(a) for a in zip(*results, strict=True)],
                epochs=args.epochs,
                batch_size=args.batch,
                max_kl=0.016,
            )
            if route_actor is not None:
                fit["routes"] = route_actor.update([task.route_batch for task in tasks])
                for task in tasks:
                    task.route_batch = None
            updates += 1
        row = dict(
            updates=updates,
            steps=steps,
            policy_steps=policy_steps,
            elapsed=round(monotonic() - start, 3),
            train=training,
            fit=fit,
            results=reports,
        )
        with (args.out / "metrics.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(
            updates,
            steps,
            "train" if training else "probe",
            row["elapsed"],
            [
                tuple(
                    round(z["total"][k], 4)
                    for k in (
                        ("stable", "fall", "original_fall")
                        if z.get("landing_only")
                        else ("hit", "inside", "stable", "fall", "both")
                    )
                )
                for z in reports
            ],
            None if not training else round(fit["kl"], 5),
            flush=True,
        )

    if args.probe:
        collect(False, args.seed + 700000, 1.0)
    for i in range(args.iterations):
        collect(True, args.seed + updates * 5, min(1.0, 0.45 + updates * 0.06))
        # Keep every evaluation and retain its optimizer state. Long
        # branches may request wider spacing for the intervening steps.
        evaluating = updates % args.every == 0 or i + 1 == args.iterations
        if save_due(updates, cadence, evaluating):
            save()
        if evaluating:
            collect(False, args.seed + 700000, 1.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument(
        "--recovery-noise",
        type=float,
        default=0.0,
        help="Local velocity and actuator variation at training resets only",
    )
    p.add_argument(
        "--surface-noise",
        type=float,
        default=0.0,
        help="Scale of hidden friction and contact compliance changes across worlds",
    )
    p.add_argument("--contact-policy", type=Path, help="Calibrated motion and matching training floor")
    p.add_argument(
        "--correction-gain",
        type=float,
        default=0.0,
        help="Additive 29-motor recovery overlay around the frozen prefix",
    )
    p.add_argument("--impact-states", type=Path, action="append", help="Native start states after a swing")
    p.add_argument(
        "--hard-share", type=float, default=0.38, help="Additional share of failed training starts"
    )
    p.add_argument(
        "--train-routes",
        action="store_true",
        help="Train a categorical step and stroke actor jointly with motor PPO",
    )
    p.add_argument("--route-temperature", type=float, default=0.135)
    p.add_argument("--movement-bonus", type=float, default=0.0, help="Full approach and landing credit")
    p.add_argument("--sight-jump", type=float, default=0.65)
    p.add_argument("--hands", nargs="+", default=["left", "right"])
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--frozen-prefix", type=Path, help="Hold a trained approach fixed while learning recovery")
    p.add_argument(
        "--landing-lag", type=int, default=9, help="Earliest landing update in ticks after planned impact"
    )
    p.add_argument("--reflex", type=Path, action="append", help="Train with the deployed swing actors")
    p.add_argument("--guard", type=Path, help="Deployed free-arm follow-through policy")
    p.add_argument("--joint-cost", type=float, default=0.0)
    p.add_argument("--joint-brake", type=float, default=0.0, help="Motor filter strength during PPO rollouts")
    p.add_argument("--brake-lead", type=float, default=0.009, help="Joint projection horizon in seconds")
    p.add_argument("--inverse", type=Path)
    p.add_argument("--blend", type=float, default=1.0)
    p.add_argument("--support-data", type=Path, nargs="+")
    p.add_argument(
        "--transfer-support", action="store_true",
        help="Start from between-stroke tracking errors pooled by hand and split by game",
    )
    p.add_argument(
        "--transfer-priority", type=float, default=0.,
        help="Extra probability of using the upper quartile of support errors in training only",
    )
    p.add_argument(
        "--recovery-pairs",
        action="store_true",
        help="Explore opposite perturbations from the same post-impact state",
    )
    p.add_argument(
        "--braking",
        type=float,
        default=0.0,
        help="Landing reward for correcting velocity, tilt and projected braking error",
    )
    p.add_argument("--support-share", type=float, default=0.68)
    p.add_argument(
        "--motor-noise",
        type=float,
        default=0.0,
        help="Randomize joint starts, control bias and motor response",
    )
    p.add_argument(
        "--request-noise", type=float, default=0.0, help="Randomize requested shot velocity before the run"
    )
    from .g1_cycle_sight import add_options

    add_options(p)
    p.add_argument(
        "--resume-lr", type=float, help="Set a fine-tuning rate without discarding the Adam statistics"
    )
    p.add_argument(
        "--resume-exploration", type=float, help="One-time multiplier of the loaded policy standard deviation"
    )
    p.add_argument("--readiness", type=float, default=0.0)
    p.add_argument("--preparation", type=float, default=0.0, help="Reward support before motor release")
    p.add_argument("--field", type=Path)
    p.add_argument("--field-scale", type=float, default=0.80)
    p.add_argument("--field-feedback", type=float, default=0.45)
    p.add_argument("--focus", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--margin", type=float, default=0.17)
    p.add_argument("--agility", type=float, default=0.0)
    p.add_argument("--settlement-share", type=float, default=0.,
                   help="Share of successful contact-and-recovery bonuses assigned at the last live step")
    p.add_argument("--lunge", type=float, default=0.,
                   help="Credit forward running, low returns and measured braking")
    p.add_argument("--propulsion", type=float, default=0.,
                   help="PPO credit for measured simultaneous takeoff, a live smash and stable return")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--std", type=float, default=0.165)
    p.add_argument("--lr", type=float, default=0.00026)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--every", type=int, default=10)
    p.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="Intermediate PPO save interval. Always save every evaluation.",
    )
    p.add_argument("--probe", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(worlds=2048)
    train(p.parse_args())
