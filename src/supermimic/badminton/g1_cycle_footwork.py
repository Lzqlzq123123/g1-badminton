"""Train the full support transition, a learned approach and a stroke on GPU.

Plans are selected once, using the same observables as the single-court
ranker. Only gains and motor references change. The stance is never written
to a live floating base, including at the step to stroke transition.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


def route_features(metadata, centres, flights, step, ticks, original):
    """The 38 inputs of g1_cycle_picker.decide in a training frame without yaw."""
    displacement = flights[..., :3] - centres
    velocity = flights[..., 3:]
    gap = displacement.norm(dim=-1, keepdim=True)
    error = velocity - metadata[..., 8:11]
    shift = centres[..., :2] - original[..., :2] - step
    return torch.cat(
        [
            metadata,
            displacement,
            displacement.abs(),
            gap,
            gap.square(),
            velocity,
            error,
            error.norm(dim=-1, keepdim=True),
            step,
            step.norm(dim=-1, keepdim=True),
            centres[..., :2],
            torch.zeros_like(gap),
            shift,
            ticks.unsqueeze(-1).to(gap) * 0.01,
        ],
        dim=-1,
    )


def shortlist(frames, support, goals, origins, lead, finish, shifts, ticks, prefix, watch, radius, count):
    """Bound memory independently of the number of simulation worlds.

    The forecast clock is relative to the observation. Evaluate all feasible
    clocks, with a prefix that fits both the wait and the selected step.
    Distances use double precision to avoid cancellation near the racket.
    """
    actions = len(goals)
    n = actions * len(ticks)
    ids = torch.arange(n, device=goals.device)
    goals_id, steps = ids % actions, ids // actions
    span = lead[goals_id]
    shift = shifts[steps]
    relative = goals[goals_id].clone()
    relative[:, :2] += shift - origins[goals_id]
    final = finish[goals_id] + shift - origins[goals_id]
    clock = torch.arange(frames.shape[1], device=goals.device)
    delay = clock - span[:, None]
    invalid = (delay < ticks[steps, None]) | (delay > prefix - watch)
    penalty = 0.021 * (steps != 0) + 0.018 * shift.norm(dim=1)
    target = relative.double()
    d2 = target.square().sum(1)
    block = max(1, min(256, 22000000 // (n * len(clock))))
    out = []
    for start in range(0, len(frames), block):
        sl = slice(start, start + block)
        xy = support[sl, None]
        ref = frames[sl, :, :3].double()
        # Full matrix distances for the observed path in support coordinates.
        xyz = ref - torch.nn.functional.pad(xy, (0, 1))
        d = torch.matmul(target, xyz.transpose(-1, -2))
        d.mul_(-2.0).add_(d2[:, None]).add_(xyz.square().sum(-1)[:, None, :])
        d.masked_fill_(invalid, torch.inf)
        d.masked_fill_((ref[:, None, :, 2] <= 0.013), torch.inf)
        minimum, idx = d.min(2)
        gap = minimum.clamp_min_(0.0).sqrt_().to(goals)
        aim = relative[None, :, :2] + xy
        rest = final[None] + xy
        direction = frames[sl, :1, 3].sign()
        valid = (
            (gap < radius)
            & (aim[..., 0] * direction > 0.0)
            & (aim[..., 1].abs() < 3.25)
            & (aim[..., 0].abs() < 7.2)
        )
        valid &= (rest[..., 0] * direction > 0.48) & (rest[..., 0].abs() < 7.95) & (rest[..., 1].abs() < 3.65)
        cost = (gap + penalty).masked_fill_(~valid, torch.inf)
        values, top = cost.topk(min(count, n), largest=False)
        out.append((goals_id[top], steps[top], idx.gather(1, top) + watch, gap.gather(1, top), values))
    return tuple(torch.cat(group) for group in zip(*out, strict=True))


class Approach:
    """Encode motor commands relative to the start of the following stroke."""

    def __init__(self, steps, template):
        self.ticks = torch.tensor([0] + [s.ticks for s in steps], device=template.device)
        self.offsets = template.new_tensor(np.array([[0.0, 0.0]] + [s.offset for s in steps]))
        n = max([1] + [s.ticks for s in steps])
        for key, tail in (("q", (36,)), ("v", (35,)), ("ctrl", (29,)), ("K", (29, 70))):
            data = np.zeros((len(steps) + 1, n, *tail), dtype=np.float32)
            for i, s in enumerate(steps):
                data[i + 1, : s.ticks] = s.commands[key][: s.ticks]
                if key == "q":
                    data[i + 1, : s.ticks, :2] -= s.origin + s.offset
            setattr(self, key, template.new_tensor(data))

    def assign(self, ids, home):
        self.ids = ids
        self.home = home
        self.length = self.ticks[ids]
        self.shift = self.offsets[ids]

    def at(self, age):
        clock = age + self.length
        active = (age < 0) & (clock >= 0)
        return active, clock.clamp(0, self.q.shape[1] - 1)

    def reference(self, age, q, v):
        active, tick = self.at(age)
        pose = self.q[self.ids, tick, : q.shape[-1]]
        pose[:, :2] += self.home
        # Before starting, stay at the previous support, not the goal.
        result = torch.where(active[:, None], pose, q)
        result[:, :2] -= self.shift * ((age < 0) & ~active)[:, None]
        if v is not None:
            v = torch.where(active[:, None], self.v[self.ids, tick], v)
        return result, v

    def control(self, age, ctrl, gain):
        active, tick = self.at(age)
        u = torch.where(active[:, None], self.ctrl[self.ids, tick], ctrl)
        K = torch.where(active[:, None, None], self.K[self.ids, tick], gain)
        return u, K


class Routes:
    """Re-use the learned CPU decision model, limited to a geometric shortlist."""

    def __init__(self, bank, args):
        from .g1_cycle_picker import Picker
        from .g1_cycle_route import load_steps

        steps = load_steps(args.sight_footwork or [])[args.hand]
        self.approach = Approach(steps, bank.goal)
        self.count = args.sight_topk
        self.radius = args.sight_radius
        self.risk = args.sight_risk
        self.floor = args.sight_floor
        self.gain = args.sight_gain
        if not 1 <= self.count <= 256 or not 0.0 <= self.risk <= 10.0 or not -1.0 <= self.floor <= 1.0:
            raise ValueError("Invalid shortlist or ranking parameters")
        self.models = []
        if args.sight_picker:
            view = SimpleNamespace(names=bank.names, docs=[bank.docs[n] for n in bank.names])
            picker = Picker(args.sight_picker, view, self.gain, self.risk, self.floor)
            self.meta = bank.goal.new_tensor(picker.docs)
            self.keys = bank.lead.new_tensor(picker.index)
            self.models = [net.to(bank.goal.device) for net in picker.models]
            if any(net.width != 38 for net in self.models):
                raise ValueError("Expected a picker trained on continuous step contexts")
        jump = getattr(args, "sight_jump", 0.65)
        if not 0.0 <= jump <= 8.0:
            raise ValueError("Expected jump priority from 0 to 8")
        self.weights = bank.goal.new_tensor([0.12, 1.0, jump, -self.risk, -0.23])

    def rank(self, b, frames, support, origins, watch, *, policy=None, training=False):
        foot = self.approach
        ii, jj, time, gap, cost = shortlist(
            frames,
            support,
            b.goal,
            origins,
            b.lead,
            b.finish,
            foot.offsets,
            foot.ticks,
            b.prefix,
            watch,
            self.radius,
            self.count,
        )
        rows = torch.arange(len(frames), device=frames.device)
        if self.models:
            centre = b.goal[ii]
            delta = foot.offsets[jj]
            centre[:, :, :2] += support[:, None] + delta - origins[ii]
            trial = route_features(
                self.meta[ii], centre, frames[rows[:, None], time - watch], delta, foot.ticks[jj], b.goal[ii]
            )
            members = torch.stack([net(trial, self.keys[ii]).sigmoid() for net in self.models])
            values = members.mean(0)
            cost -= self.gain * (values @ self.weights)
            cost.masked_fill_(values[..., 1] - 0.72 * values[..., 3] < self.floor, torch.inf)
        if policy is None:
            best, chosen = cost.min(1)
        else:
            from .g1_cycle_options import encode

            if not self.models:
                raise ValueError("Route PPO needs a trained outcome ensemble")
            obs = encode(trial, members, self.models[0].mean, self.models[0].scale)
            chosen, self.sample = policy.select(obs, cost, training)
            best = cost[rows, chosen]
        index = rows, chosen
        valid = best.isfinite()
        # Unplanned environments remain in their initial stance and score zero.
        match = (origins[None] - support[:, None]).abs().amax(2) < 1.0e-5
        ids = torch.where(valid, ii[index], match.long().argmax(1))
        step = torch.where(valid, jj[index], 0)
        foot.assign(step, origins[ids])
        stamp = torch.where(valid, time[index], watch + b.lead[ids])
        distance = torch.where(valid, gap[index], torch.inf)
        return ids, stamp - b.lead[ids], frames[rows, stamp - watch], distance
