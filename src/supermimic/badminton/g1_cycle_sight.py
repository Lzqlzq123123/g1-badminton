"""Position-only flight estimates for batched training on the GPU.

The only input from the shuttle simulation is a stream of positions. The
controller decides on the launch tick after the observation interval, then
gets another chance to adjust its aim from new observations before impact.
The low-level drill supplies a skill and desired return, not a contact time.
"""

from __future__ import annotations

import torch

from .g1_swing_warp import integrate
from .video_flight import DRAG


class Positions:
    """Delayed constant-rate position samples and a batched drag observer.

    A scalar 2x2 covariance per environment approximates the three identical
    position channels in units of measurement variance. The motion estimate
    itself uses 3D quadratic drag. No velocity is read from the simulator.
    """

    def __init__(self, template, steps, *, seed, noise, delay, loss):
        if template.ndim != 2 or template.shape[1] != 3 or not 0 <= delay <= 12 or steps <= delay:
            raise ValueError("Expected a position batch and valid delay")
        if not 0 <= loss < 1 or not 0 <= noise <= 0.1:
            raise ValueError("Invalid sample noise or drop rate")
        n = len(template)
        self.delay = delay
        self.queue = template.new_zeros((delay + 1, n, 3))
        rng = torch.Generator(device=template.device).manual_seed(seed)
        self.noise = (
            torch.randn((steps, n, 3), device=template.device, generator=rng, dtype=template.dtype) * noise
        )
        self.keep = torch.rand((steps, n, 1), device=template.device, generator=rng) >= loss
        self.p = torch.zeros_like(template)
        self.v = torch.zeros_like(template)
        self.samples = torch.zeros((n, 1), device=template.device, dtype=torch.int32)
        self.first = torch.zeros_like(self.samples)
        self.a = template.new_ones(n, 1)
        self.b = template.new_zeros(n, 1)
        self.c = template.new_zeros(n, 1)
        self.g = template.new_tensor([[0.0, 0.0, -9.81]])
        self.state = template.new_zeros((n, 6))
        self.clock = -1

    @property
    def ready(self):
        return self.samples[:, 0] >= 2

    def read(self, tick, position):
        if tick != self.clock + 1 or position.shape != self.p.shape or tick >= len(self.noise):
            raise ValueError("Supply exactly one 3D position per world and control tick")
        self.clock = tick
        self.queue[tick % len(self.queue)] = position + self.noise[tick]
        stamp = tick - self.delay
        if stamp < 0:
            return self.state
        obs = self.queue[stamp % len(self.queue)]
        seen = self.keep[stamp]
        start = (self.samples == 0) & seen
        second = (self.samples == 1) & seen
        tracking = self.samples >= 2
        self.first = torch.where(start, stamp, self.first)
        dt = (stamp - self.first).clamp_min(1) * 0.01
        # Only two independently delivered positions can initialize velocity.
        mid = (obs - self.p) / dt
        v0 = mid + 0.5 * dt * (self.g - DRAG * mid.norm(dim=1, keepdim=True) * mid)
        p, v = integrate(self.p, self.v, 0.01, steps=1)
        # Linearize the covariance propagation around the current air speed.
        decel = (1.0 - 0.01 * DRAG * 1.333333 * v.norm(dim=1, keepdim=True)).clamp_min(0.15)
        a = self.a + 0.02 * self.b + 0.0001 * self.c
        b = decel * (self.b + 0.01 * self.c)
        c = decel.square() * self.c + 0.02
        gain = seen / (1.0 + a)
        innovation = obs - p
        p = p + a * gain * innovation
        v = v + b * gain * innovation
        self.p = torch.where(tracking, p, torch.where(seen, obs, self.p))
        self.v = torch.where(tracking, v, torch.where(second, v0, self.v))
        self.a = torch.where(tracking, a * (1.0 - gain * a), self.a)
        self.b = torch.where(tracking, b * (1.0 - gain * a), torch.where(second, 1.0 / dt, self.b))
        self.c = torch.where(tracking, c - gain * b.square(), torch.where(second, 2.0 / dt.square(), self.c))
        self.samples += seen
        p, v = self.p, self.v
        if self.delay:
            p, v = integrate(p, v, 0.01 * self.delay, steps=max(1, self.delay // 2))
        self.state = torch.cat((p, v), dim=1) * self.ready[:, None]
        return self.state


def rendezvous(state, goal, lead, watch, prefix):
    """Find the nearest reachable control tick using only a filtered state."""
    if watch < 0 or watch > prefix:
        raise ValueError("Invalid waiting interval")
    p, v = integrate(state[:, :3], state[:, 3:], lead[:, None] * 0.01, steps=36)
    # Vectorize the second part of the horizon. Search the physical approach
    # grid, excluding earlier hits that require motion before the observation.
    distance = []
    for j in range(prefix - watch + 1):
        if j:
            p, v = integrate(p, v, 0.01, steps=1)
        distance.append((p - goal).square().sum(1))
    delay = torch.stack(distance, dim=1).argmin(1) + watch
    frame = predict(state, delay + lead - watch, steps=46)
    return delay, frame


def predict(state, ticks, steps=5):
    p, v = integrate(state[:, :3], state[:, 3:], ticks[:, None] * 0.01, steps=steps)
    return torch.cat((p, v), dim=1)


def live_residual(endpoint, flight, desired, margin):
    """GPU version of g1_cycle_reach.residual on batched live forecasts."""
    dv = desired - flight[:, 3:]
    dv[:, 2] += margin
    magnitude = dv.norm(dim=1, keepdim=True).clamp_min(0.1)
    normal = dv / magnitude
    speed = (normal * flight[:, 3:]).sum(1, keepdim=True) + magnitude * (
        1.0 + 0.005 * endpoint[:, 7:8]
    ) / 1.72
    return torch.cat((flight[:, :3], normal, speed), dim=1) - endpoint[:, :7]


class SensedPlan:
    """Prepare once in support and refresh the swing when its policy activates."""

    def __init__(self, c, seed, amplitude):
        args, bank = c.args, c.bank
        self.watch = args.sight_watch
        choice = getattr(c, "choice", None)
        if choice is not None:
            choice.reset(c, seed)
        self.sensor = Positions(
            c.ball[:, :3],
            c.steps,
            seed=seed + 83921,
            noise=args.sight_noise,
            delay=args.sight_delay,
            loss=args.sight_loss,
        )
        # Erase the generator's suggested timestamp and contact. Until the
        # decision the only commands are equilibrium feedback at 100 Hz.
        c.job.zero_()
        c.delay.fill_(bank.prefix)
        c.lead = c.delay + bank.lead[c.idx]
        c.end = c.lead + bank.follow[c.idx] + args.tail
        if c.field is not None:
            c.field.reset(bank, c.idx, c.job, c.offset)
        zeros = torch.zeros_like(c.last)
        c.holding = True
        for k in range(self.watch):
            self.sensor.read(k, c.ball[:, :3])
            dx = c.observe(k)[1]
            c.advance(k, dx, zeros)
        c.holding = False
        current = self.sensor.read(self.watch, c.ball[:, :3])
        self.ready = self.sensor.ready
        # The speed below is a metric only. The actor and its timing logic
        # read the delayed position estimate, including in missed frames.
        self.speed_error = (current[:, 3:] - c.ball[:, 3:]).norm(dim=1)
        planned = self.ready
        if choice is None:
            delay, latest = rendezvous(current, bank.goal[c.idx], bank.lead[c.idx], self.watch, bank.prefix)
        else:
            delay, latest, planned = choice.plan(c, current, self.ready, self.watch)
        c.delay = delay
        c.lead = delay + bank.lead[c.idx]
        c.end = torch.where(planned, c.lead + bank.follow[c.idx] + args.tail, self.watch)
        c.job[:, 6] = delay
        c.job[:, 7:13] = latest
        c.start = c.job[:, 7:10]
        c.arrival = c.job[:, 10:13]
        translation = choice.translation if choice is not None else torch.zeros_like(c.q[:, :2])
        c.offset = translation + c.shifts[c.idx, None] * (c.q[:, :2] - bank.q[c.idx, 0, :2] - translation)
        self.endpoint = c.endpoints[c.idx]
        self.shift = c.offset.clone()
        if c.field is not None:
            correction = c.field.reset(bank, c.idx, c.job, c.offset)
            self.endpoint += correction
            self.shift += correction[:, :2]
        if args.request_noise:
            rng = torch.Generator(device=c.device).manual_seed(seed + 513013)
            noise = torch.rand(c.desired.shape, device=c.device, generator=rng) * 2.0 - 1.0
            width = c.desired.new_tensor([0.45, 0.90, 0.36]) + c.desired.abs() * 0.032
            c.desired += noise * width * args.request_noise * amplitude
        self.mat = c.maps[c.idx]
        self.margin = c.base_margin[c.idx]
        c.aim = self.aim(c, latest)
        self.latest = latest
        self.first = c.lead - c.lengths[c.idx]
        self.second = c.lead - 6
        if c.swing_bank is not None:
            adjusted = latest.clone()
            adjusted[:, :2] -= self.shift
            c.swing_bank.reset(c.idx, c.lead, adjusted, c.desired)
            self.second = torch.where(c.swing_bank.start < c.lead, c.swing_bank.start, self.second)

    def aim(self, c, predicted):
        rel = predicted.clone()
        rel[:, :2] -= c.offset
        y = live_residual(self.endpoint, rel, c.desired, self.margin)
        value = (self.mat[:, :, :7] @ y[:, :, None]).squeeze(-1) + self.mat[:, :, 7]
        if c.inverse is not None:
            delta = c.inverse(c.invk[c.idx], value) - value
            value += c.args.blend * delta.clamp(-c.limits, c.limits)
        return value

    def update(self, c, k):
        # The action and observation may share a tick. Never incorporate
        # the same measurement twice or assimilate the stopped contact cache.
        if k <= self.watch or k > c.last_intercept:
            return
        state = self.sensor.read(k, c.ball[:, :3])
        if k < c.earliest_refresh:
            return
        mask = ((k == self.first) | (k == self.second)) & self.ready & (c.record[:, 0] < 0.5)
        arrival = predict(state, (c.lead - k).clamp(0, max(c.window, 30)))
        self.latest = torch.where(mask[:, None], arrival, self.latest)
        c.aim = torch.where(mask[:, None], self.aim(c, arrival), c.aim)
        if c.swing_bank is not None:
            arrival[:, :2] -= self.shift + c.swing_bank.shifts[c.idx]
            sw = c.swing_bank
            sw.arrival = torch.where(mask[:, None], arrival, sw.arrival)

    def report(self):
        err = self.speed_error[self.ready]
        return dict(
            observed=int(self.ready.sum()),
            watch=self.watch,
            velocity_error_mps=float(err.mean()) if len(err) else None,
        )


def add_options(p):
    from pathlib import Path

    p.add_argument("--sight-picker", type=Path, help="Trained court route value ensemble")
    p.add_argument(
        "--sight-footwork", action="append", type=Path, help="Learned physical step policy, may repeat"
    )
    p.add_argument("--sight-gain", type=float, default=0.65)
    p.add_argument("--sight-risk", type=float, default=1.5)
    p.add_argument("--sight-floor", type=float, default=-0.08)
    p.add_argument("--sight-topk", type=int, default=48)
    p.add_argument(
        "--expand-actions",
        action="store_true",
        help="Use --keys for curriculum launches only and let the student choose from the complete model",
    )
    p.add_argument(
        "--sight-portable",
        action="store_true",
        help="Translate motor targets from the current support position on the GPU",
    )
    p.add_argument(
        "--choose-motion",
        action="store_true",
        help="Select the stroke from delayed position observations on the GPU",
    )
    p.add_argument(
        "--court-share",
        type=float,
        default=0.0,
        help="Fraction of initial flights generated without any goal or skill data",
    )
    p.add_argument(
        "--sight-radius",
        type=float,
        default=0.36,
        help="Maximum intercept gap in metres for the batched chooser",
    )
    p.add_argument(
        "--sight-watch",
        type=int,
        default=0,
        help="Wait in support for delayed positions and choose timing after this many 10 ms ticks",
    )
    p.add_argument("--sight-delay", type=int, default=2)
    p.add_argument("--sight-loss", type=float, default=0.05)
    p.add_argument("--sight-noise", type=float, default=0.003)
