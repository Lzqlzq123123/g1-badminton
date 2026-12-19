"""A categorical residual policy over measured, feasible physical approaches.

Each context has a different number of choices. The prior comes from free
flight geometry and the offline outcome ensemble. A single route is sampled,
the whole motor episode is run, then the actor gets its terminal return.
Neither the value function nor outcome labels are queried by the court.
"""

from __future__ import annotations

import torch
from torch import nn


def encode(features, members, mean, scale):
    """Use only information already available to the pre-step ranker."""
    motion = ((features - mean) / scale).clamp(-5.0, 5.0)
    return torch.cat((motion, 2.0 * members.mean(0) - 1.0, members.std(0, unbiased=False) * 6.0), -1)


def safe_logits(raw, cost):
    """Finite logits for rows with no action. Such rows must never execute."""
    return raw.masked_fill(~cost.isfinite(), -1.0e5)


def credit(hit, inside, closed, fell, power, excess):
    """Pay the running jump bonus only after a stable, legal return."""
    legal = hit & inside & closed & ~fell
    return (
        0.12 * hit
        + 0.12 * inside
        + (1.0 + 0.85 * power.clamp(0.0, 1.0)) * legal
        - 1.30 * fell
        - 0.17 * (~closed & ~fell)
        - 0.10 * ((excess - 0.06) / 0.12).clamp(0.0, 2.0)
    )


def movement_credit(history, initial, strike, legal, closed, fallen, excess):
    """100 Hz movement signal for training. Native scoring uses 200 Hz force data.

    Score the approach up to liftoff (not airborne drift). Require contact
    between the last support and the next touchdown, plus actual recovery.
    The support proxy uses foot clearance only and is not a force measurement.
    """
    if history.ndim != 3 or history.shape[-1] != 7 or not history.shape[0]:
        raise ValueError("Expected a non-empty trajectory of movement samples")
    times = torch.arange(len(history), device=history.device)[:, None]
    n = history.shape[1]
    batch = torch.arange(n, device=history.device)
    active = history[:, :, 5] > 0.5
    contact = (history[:, :, 6] > 0.5) & active
    at = torch.where(contact, times, len(history)).amin(0)
    hit = at.clamp_max(len(history) - 1)
    lower = history[:, :, 3:5].amin(-1)
    floor = active & (lower < 0.018)
    last = torch.where(floor & (times <= hit), times, -1).amax(0)
    land = torch.where(floor & (times > hit), times, len(history)).amin(0)
    support = active & (times <= last) & (times > last - 24)
    both = history[:, :, 3:5].amax(-1) < 0.017
    duration = (support & both).sum(0)
    launch = (last + 1).minimum(hit).clamp_min(0)
    dist = (history[launch, batch, :2] - initial).norm(dim=-1)
    peak = torch.where((times <= launch) & active, history[:, :, 2], 0.0).amax(0)
    move = ((dist - 0.40) / 0.48).clamp(0.0, 1.0) * ((peak - 1.25) / 0.90).clamp(0.0, 1.0)
    speed = strike[:, 4:7].norm(dim=-1)
    up = (lower[hit, batch] - 0.015).div(0.055).clamp(0.0, 1.0)
    swing = ((speed - 18.0) / 12.0).clamp(0.0, 1.0) * (-strike[:, 6] / 0.9).clamp(0.0, 1.0)
    ready = active & (times >= land) & both & (history[:, :, 2] < 0.4)
    landed = (land < len(history)) & (ready.sum(0) >= 4)
    air = (last >= 0) & (last < hit) & (land - last >= 20) & (strike[:, 3] > 1.42)
    boost = up * swing * air * landed * (duration / 4.0).clamp(0.0, 1.0)
    valid = (at < len(history)) & legal & closed & ~fallen
    limit = 1.0 - 0.85 * ((excess - 0.075) / 0.08).clamp(0.0, 1.0)
    return valid * limit * move * (0.21 + 0.79 * boost)


class RouteActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(48, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 2)
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        logit, value = self.body(x).unbind(-1)
        return 3.5 * torch.tanh(logit / 3.5), value


class RoutePPO:
    """A one-decision PPO update with an expected-value state baseline."""

    def __init__(self, device, temperature=0.135, state=None):
        if state:
            if state["version"] != 1:
                raise ValueError("Unknown route policy version")
            temperature = state["temperature"]
        if not 0.02 <= temperature <= 0.80:
            raise ValueError("Invalid route sampling temperature")
        self.temperature = temperature
        self.model = RouteActor().to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.00115, weight_decay=0.006)
        if state:
            self.model.load_state_dict(state["model"])
            self.opt.load_state_dict(state["optimizer"])

    def state(self):
        return dict(
            version=1,
            temperature=self.temperature,
            model=self.model.state_dict(),
            optimizer=self.opt.state_dict(),
        )

    @torch.no_grad()
    def select(self, x, cost, explore):
        delta, q = self.model(x)
        logits = safe_logits(delta - cost / self.temperature, cost)
        if not explore:
            return logits.argmax(-1), None
        logp = logits.log_softmax(-1)
        prob = logp.exp()
        action = torch.multinomial(prob, 1)
        baseline = (q * prob).sum(-1)
        return action[:, 0], (x, cost, action, logp, baseline)

    @staticmethod
    def finish(stash, accepted, outcome):
        return [t[accepted].detach() for t in (*stash, outcome)]

    def update(self, batches):
        x, cost, ids, old, value, reward = [torch.cat(t) for t in zip(*batches, strict=True)]
        if len(x) == 0:
            return dict(selected=0, loss=0.0, reward=0.0, kl=0.0)
        # Only choices between distinct candidates contribute to the policy loss.
        active = cost.isfinite().sum(1) > 1
        scale = active.sum().clamp_min(1)
        advantage = (reward - value).clamp(-3.0, 3.0)
        mean = (advantage * active).sum() / scale
        advantage = (advantage - mean) / (
            ((advantage - mean).square() * active).sum() / scale
        ).sqrt().clamp_min(0.28)
        prior = safe_logits(-cost / self.temperature, cost).log_softmax(-1)
        old_p = old.gather(1, ids).squeeze(1)
        for _epoch in range(5):
            for j in torch.randperm(len(x), device=x.device).split(768):
                logit, q = self.model(x[j])
                logp = safe_logits(logit - cost[j] / self.temperature, cost[j]).log_softmax(-1)
                p = logp.gather(1, ids[j]).squeeze(1)
                ratio = (p - old_p[j]).clamp(-8, 8).exp()
                objective = torch.minimum(ratio * advantage[j], ratio.clamp(0.81, 1.19) * advantage[j])
                penalty = (logp.exp() * (logp - prior[j])).sum(-1)
                prediction = q.gather(1, ids[j]).squeeze(1)
                vf = nn.functional.smooth_l1_loss(prediction, reward[j])
                loss = ((-objective + 0.024 * penalty) * active[j]).sum() / active[j].sum().clamp_min(
                    1
                ) + 0.47 * vf
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.75, error_if_nonfinite=True)
                self.opt.step()
            with torch.no_grad():
                updated = safe_logits(self.model(x)[0] - cost / self.temperature, cost).log_softmax(-1)
                kl = ((old.exp() * (old - updated)).sum(-1) * active).sum() / scale
                if kl > 0.019:
                    break
        return dict(
            selected=len(x),
            alternatives=int(active.sum()),
            loss=float(loss.detach()),
            kl=float(kl),
            epochs=_epoch + 1,
            reward=float(reward.mean()),
        )
