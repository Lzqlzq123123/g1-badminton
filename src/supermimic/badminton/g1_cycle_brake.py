"""Respect soft joint stops by braking outgoing motion at the motor clock.

The filter has access to the current encoder signal and commanded PD target
only. It modifies that command before lag and force saturation in the plant.
A constant speed projection is local to one motor interval. It cannot certify
a hard limit on a coupled body during impact.
"""

from __future__ import annotations

import numpy as np


class JointBrake:
    def __init__(self, low, high, kd_over_kp, span, gain, lead):
        if not 0 <= gain <= 1 or not 0 < lead <= 0.02:
            raise ValueError("Expected strength in [0,1] and lead in (0,20] ms")
        self.low, self.high = low, high
        self.ratio, self.span = kd_over_kp, span
        self.gain, self.lead = gain, lead

    @classmethod
    def motor(cls, p, gain, lead):
        axes = p.mot.a
        joints = p.m.actuator_trnid[axes, 0]
        if not np.array_equal(joints, np.arange(1, 30)):
            raise ValueError("Expected the G1 motor ordering")
        kd = -p.m.actuator_biasprm[axes, 2]
        return cls(*p.m.jnt_range[joints].T, kd / p.kp, p.limit / p.kp, gain, lead)

    @classmethod
    def parallel(cls, model, axes, gain, lead):
        """Materialize the encoder and drive parameters once, before PPO."""
        import torch

        ids = axes.detach().cpu().numpy()
        joints = model.actuator_trnid[ids, 0]
        if not np.array_equal(joints, np.arange(1, 30)):
            raise ValueError("Expected the G1 motor ordering")
        kp = model.actuator_gainprm[ids, 0]
        kd = -model.actuator_biasprm[ids, 2]
        span = model.actuator_forcerange[ids, 1] / kp
        params = np.stack([*model.jnt_range[joints].T, kd / kp, span])
        return cls(*torch.as_tensor(params, device=axes.device, dtype=torch.float32), gain, lead)

    def batch(self, q, v, u):
        """Batched CUDA equivalent of the native motor filter, before lag."""
        import torch

        if not self.gain:
            return u
        estimate = q + self.lead * v
        direction = v.sign()
        gap = torch.where(v > 0, estimate - self.high, self.low - estimate)
        weight = self.gain * ((gap - 0.04) / 0.075).clamp(0.0, 1.0)
        neutral = q + self.ratio * v
        excess = (direction * (u - neutral) + 0.7 * self.span).clamp_min(0.0)
        return u - weight * direction * excess

    def __call__(self, q, v, u):
        if not self.gain:
            return u
        estimate = q + self.lead * v
        direction = np.sign(v)
        gap = np.where(v > 0, estimate - self.high, self.low - estimate)
        # Keep small excursions under the original servo. For larger ones,
        # interpolate toward a braking torque of 70% of the drive rating.
        # Never cancel an even stronger deceleration already requested.
        weight = self.gain * np.clip((gap - 0.04) / 0.075, 0.0, 1.0)
        neutral = q + self.ratio * v
        excess = np.maximum(0.0, direction * (u - neutral) + 0.7 * self.span)
        return u - weight * direction * excess
