"""Serve without a skill label and choose an approach with delayed sensing.

The random server outputs only initial conditions. Training and court
evaluation deliberately use different generators. Here we sample velocities
directly and retain a legal first flight. Selection uses just the filtered
state, the pre-existing stance and the learned actions' task descriptors.
"""

from __future__ import annotations

import torch

from .g1_swing_warp import integrate


@torch.no_grad()
def free_launch(count, hand, device, seed):
    """Sample in-bounds points with no reference to the receiving policy."""
    if hand not in ("left", "right") or count < 1:
        raise ValueError("Expected a receiver hand and positive batch size")
    rng = torch.Generator(device=device).manual_seed(seed)
    samples = []
    remaining = count
    for _ in range(6):
        n = max(5 * remaining, 512)
        source = torch.rand((n, 6), generator=rng, device=device)
        low = source.new_tensor([0.53, -2.36, 1.24, -26.0, -7.0, 2.0])
        high = source.new_tensor([4.4, 2.36, 2.57, -5.1, 7.0, 31.0])
        raw = low + (high - low) * source
        p, v = raw[:, :3], raw[:, 3:]
        crossed = torch.zeros(n, dtype=torch.bool, device=device)
        good = torch.zeros_like(crossed)
        for _tick in range(150):
            nxt, vel = integrate(p, v, 0.02, steps=1)
            # A small guard band here allows for integration and crossing
            # interpolation error. The held-out native tests use dense events.
            f = p[:, 0] / (p[:, 0] - nxt[:, 0]).clamp_min(1.0e-7)
            z = p[:, 2] + f * (nxt[:, 2] - p[:, 2])
            y = p[:, 1] + f * (nxt[:, 1] - p[:, 1])
            crossed |= (p[:, 0] > 0) & (nxt[:, 0] <= 0) & (z > 1.59) & (y.abs() < 3.0)
            a = (p[:, 2] - 0.013) / (p[:, 2] - nxt[:, 2]).clamp_min(1.0e-7)
            x = p[:, 0] + a * (nxt[:, 0] - p[:, 0])
            y = p[:, 1] + a * (nxt[:, 1] - p[:, 1])
            good |= (
                crossed
                & (p[:, 2] > 0.013)
                & (nxt[:, 2] <= 0.013)
                & (x < -0.16)
                & (x > -6.66)
                & (y.abs() < 2.55)
            )
            p, v = nxt, vel
        selected = raw[good][:remaining]
        samples.append(selected)
        remaining -= len(selected)
        if not remaining:
            initial = torch.cat(samples)
            if hand == "right":
                initial[:, [0, 3]] *= -1.0
            return initial
    raise RuntimeError("Unable to draw enough legal flights")


def forecast_grid(state, horizon):
    p, v = state[:, :3], state[:, 3:]
    path = [state]
    for _ in range(horizon):
        p, v = integrate(p, v, 0.01, steps=1)
        path.append(torch.cat((p, v), 1))
    return torch.stack(path, dim=1)


def select(state, support, goals, origins, lead, watch, prefix, max_lead, *, portable=False, finish=None):
    """Find the nearest physically timed intercept at the given ready stance.

    Keep one time history per launch. Gather feasible time windows by
    blocks of actions to bound scratch space at 4096 concurrent worlds.
    """
    if not 0 <= watch <= prefix or not len(goals) or goals.shape != (len(lead), 3):
        raise ValueError("Bad action set or planning clock")
    frames = forecast_grid(state, max_lead + prefix - watch)
    clock = torch.arange(prefix - watch + 1, device=state.device)
    distances = []
    arrivals = []
    for i in range(0, len(lead), 12):
        group = slice(i, i + 12)
        targets = goals[None, group, None, :]
        if portable:
            shift = support[:, None, :] - origins[None, group, :]
            targets = targets + torch.nn.functional.pad(shift, (0, 1))[:, :, None, :]
        times = lead[group, None] + clock
        xyz = frames[:, :, :3][:, times]
        squared = (xyz - targets).square().sum(3)
        squared.masked_fill_((xyz[:, :, :, 2] <= 0.013) | (xyz[..., 0] * targets[..., 0] <= 0.0), torch.inf)
        if portable:
            invalid = (targets[..., 1].abs() > 3.25) | (targets[..., 0].abs() > 7.2)
            if finish is not None:
                last = finish[None, group, :] + shift
                invalid |= (
                    (last[..., 0] * support[:, None, 0].sign() < 0.48)
                    | (last[..., 0].abs() > 7.95)
                    | (last[..., 1].abs() > 3.65)
                )[..., None]
            squared.masked_fill_(invalid, torch.inf)
        d, t = squared.min(2)
        distances.append(d)
        arrivals.append(t)
    distances = torch.cat(distances, 1)
    same = (origins[None, :, :] - support[:, None, :]).abs().amax(2) < 1.0e-5
    if not portable:
        distances.masked_fill_(~same, torch.inf)
    error, choice = distances.min(1)
    # Keep an in-stance idle reference even for an unplayable launch.
    choice = torch.where(torch.isfinite(error), choice, same.long().argmax(1))
    idx = torch.arange(len(state), device=state.device)
    offset = torch.cat(arrivals, 1)[idx, choice]
    hit = frames[idx, offset + lead[choice]]
    return choice, offset + watch, hit, error.sqrt()


class Choice:
    """Separate the serve curriculum from the physical stance and decision."""

    def __init__(self, bank, args):
        self.origins = bank.q[:, 0, :2].clone()
        same = (self.origins[None] - self.origins[:, None]).abs().amax(2) < 1.0e-5
        self.canonical = same.long().argmax(1)
        self.maximum = int(bank.lead.max())
        self.portable = getattr(args, "sight_portable", False)
        self.radius = args.sight_radius
        self.ratio = args.court_share
        self.routes = None
        if getattr(args, "sight_picker", None) or getattr(args, "sight_footwork", None):
            from .g1_cycle_footwork import Routes

            if not self.portable:
                raise ValueError("Physical step planning requires --sight-portable")
            self.routes = Routes(bank, args)

    def reset(self, c, seed):
        # 'source' is retained for reporting curriculum switches only.
        c.approach = None
        self.source = c.idx.clone()
        c.idx = self.canonical[self.source]
        self.support = self.origins[c.idx]
        self.translation = torch.zeros_like(self.support)
        c.desired = c.bank.out[c.idx]
        c.mass.copy_(c.bank.mass[c.idx])
        self.independent = torch.zeros_like(c.idx, dtype=torch.bool)
        if self.ratio:
            rng = torch.Generator(device=c.device).manual_seed(seed + 673111)
            scores = torch.rand(c.n, device=c.device, generator=rng)
            n = max(1, round(c.n * self.ratio))
            ids = scores.topk(n).indices
            self.independent[ids] = True
            c.ball[ids] = free_launch(n, c.args.hand, c.device, seed + 744579)

    def plan(self, c, current, ready, watch):
        b = c.bank
        if self.routes is not None:
            frames = forecast_grid(current, self.maximum + b.prefix - watch)
            c.idx, delay, estimate, self.distance = self.routes.rank(
                b,
                frames,
                self.support,
                self.origins,
                watch,
                policy=getattr(c, "route_actor", None),
                training=c.training,
            )
            c.approach = self.routes.approach
        else:
            c.idx, delay, estimate, self.distance = select(
                current,
                self.support,
                b.goal,
                self.origins,
                b.lead,
                watch,
                b.prefix,
                self.maximum,
                portable=self.portable,
                finish=b.finish,
            )
        self.accept = ready & (self.distance < self.radius)
        self.translation = self.support - self.origins[c.idx]
        if c.approach is not None:
            self.translation += c.approach.shift
        c.desired = b.out[c.idx]
        c.mass.copy_(b.mass[c.idx])
        return delay, estimate, self.accept

    def report(self, c, inside):
        played = self.accept
        free = self.independent
        success = inside & played & c.closed
        return dict(
            translated=int((played & (self.translation.norm(dim=1) > 0.001)).sum()),
            approaches=int(((c.approach.ids != 0) & played).sum()) if c.approach is not None else 0,
            approach_stable=int(((c.approach.ids != 0) & success).sum()) if c.approach is not None else 0,
            proposed=int(played.sum()),
            free=int(free.sum()),
            free_planned=int((played & free).sum()),
            free_contact=int((played & free & c.hit_ok).sum()),
            free_stable=int((success & free).sum()),
            free_fall=int((played & free & c.fell).sum()),
            switched=int((played & ~free & (self.source != c.idx)).sum()),
            other_stable=int((success & ~free).sum()),
            courses=int(c.idx[played].unique().numel()),
        )
