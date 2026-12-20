"""One batched check of distilled arm corrections at the end of a swing.

No search over future shuttle paths or opponent states. Candidate zero is
the unmodified plan. The private simulation is approximate and cannot
guarantee that a correction is safe in the full match.
"""
from __future__ import annotations

import numpy as np
import torch

from .g1_cycle_clearance import Policy, observe
from .g1_cycle_release import Teacher, TICKS, smooth_controls


def select(states, peak, gap, efforts):
    """Accept a material risk reduction, discouraging base and posture drift."""
    if not all(np.isfinite(a).all() for a in (states, peak, gap, efforts)):
        raise ArithmeticError("Nonfinite arm preview")
    excess = peak.max(1)
    if gap[0] >= -.014 and excess[0] <= .075:
        return 0
    # The signed distance is negative in penetration. Body contact can be
    # more limiting than the wrist stop when both hands cross each other.
    wrist = np.maximum(0., peak - .047) / .036
    body = np.maximum(0., .001 - gap) / .009
    risks = 1.3 * body**2 + (wrist**2).sum(1) + 1.3 * wrist.max(1)**2
    end = states[:, -1] - states[0, -1]
    drift = np.square(end[:, :3] / .013).sum(1)
    pose = np.square(end[:, 22:36] / .22).sum(1)
    rate = np.square(end[:, 57:] / 5.).sum(1)
    cost = risks + .25 * drift + .045 * pose + .02 * rate + .045 * efforts
    # A new limit violation cannot be bought with a smaller tracking error.
    valid = (excess <= max(.089, excess[0])) & (gap >= min(-.017, gap[0])) & (drift <= 9.)
    best = int(np.argmin(np.where(valid, cost, np.inf)))
    return best if cost[best] + .12 < cost[0] else 0


class Screened(Policy):
    """The same ensemble as Policy, with zero, mean and member options."""

    def __init__(self, path, threshold, strength):
        super().__init__(path, threshold, strength)
        self.engines = {}

    @torch.inference_mode()
    def proposals(self, observation):
        x = (torch.from_numpy(observation) - self.mean) / self.scale
        out = torch.cat([model(x[None].clamp(-7., 7.)) for model in self.models])
        if not out.isfinite().all():
            raise ArithmeticError("Nonfinite arm output")
        score = float(torch.sigmoid(out[:, 0] - np.log(3.)).mean())
        commands = 1.05 * self.strength * out[:, 3:].tanh().numpy()
        mean = commands.mean(axis=0)
        return score, np.vstack([np.zeros(28), mean, .65 * mean, 1.25 * mean, commands])

    def apply(self, p, j):
        observation = observe(p, j)
        if observation is None:
            return None
        score, options = self.proposals(observation)
        record = dict(probability=score, active=False)
        if score < self.threshold or not self.strength:
            return record
        if p.hand not in self.engines:
            self.engines[p.hand] = Teacher(p.hand, .075, swept=True)
        rollout = self.engines[p.hand].preview(p, j)
        if rollout is None:
            return record
        span = p.limit / p.kp
        delta = smooth_controls(options, span)
        states, peak, _, gap = rollout(p.u[None, j:j+TICKS] + delta)
        chosen = select(states, peak, gap, np.square(delta / span).sum((1, 2)))
        record.update(
            option=chosen,
            gap=[float(gap[i]) for i in (0, chosen)],
            excess=[float(peak[i].max()) for i in (0, chosen)],
        )
        if chosen:
            p.u[j:j+TICKS, 15:] += delta[chosen, :, 15:]
            record["active"] = True
        return record
