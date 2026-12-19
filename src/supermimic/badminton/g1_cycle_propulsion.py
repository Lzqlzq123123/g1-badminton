"""An offline double-support objective for the last stride before takeoff.

This is a geometric aid to trajectory optimization. The outcome test remains
the integral of the measured ground forces and overlap on the executed roll.
No foot is constrained and no force is applied by this objective.
"""
from __future__ import annotations

import mujoco
import numpy as np


class PushSupport:
    def __init__(self, model, motor, takeoff, scale, previous=None):
        if (not isinstance(takeoff, (int, np.integer)) or takeoff < 8
                or not 0.001 <= scale <= .10 or (model.nq, model.nv) != (36, 35)):
            raise ValueError("Expected a G1 takeoff with time for a final step and a positive tolerance")
        self.m = model
        self.d = mujoco.MjData(model)
        self.jac = np.empty((3, 35))
        self.feet = motor.foot_capsules
        self.start, self.stop = takeoff - 8, takeoff - 2
        self.weight = 1. / scale**2
        self.previous = previous

    @classmethod
    def from_motion(cls, model, motor, q, hit, scale, previous=None):
        from .g1_audit import jump

        d = mujoco.MjData(model)
        feet = []
        for x in q[:hit + 1]:
            d.qpos[:] = x
            mujoco.mj_fwdPosition(model, d)
            feet.append(motor.sole_clearance(d))
        stamp = jump(np.arange(len(feet)) * .01, np.stack(feet), hit * .01)["takeoff_s"]
        if stamp is None:
            raise ValueError("No airborne impact in the optimization prior")
        return cls(model, motor, round(stamp * 100), scale, previous)

    def __call__(self, start, X, H=None, grad=None):
        """Use the exact lowest capsule end of each foot and its position Jacobian."""
        cost = (np.zeros(X.shape[:-1]) if self.previous is None
                else self.previous(start, X, H, grad))
        lo, hi = max(0, self.start - start), min(X.shape[-2], self.stop - start)
        if hi <= lo:
            return cost
        if H is not None and (X.ndim != 2 or grad is None):
            raise ValueError("Expected one nominal trajectory for derivatives")
        m, d, feet = self.m, self.d, self.feet
        for row in np.ndindex(X.shape[:-2]):
            for k in range(lo, hi):
                d.qpos[:] = X[row + (k,)][:36]
                mujoco.mj_fwdPosition(m, d)
                heights = (d.geom_xpos[feet, 2] - m.geom_size[feet, 0]
                           - m.geom_size[feet, 1] * np.abs(d.geom_xmat[feet, 8]))
                for foot, j in enumerate(heights.argmin(axis=1)):
                    z = heights[foot, j]
                    # The minimum is flat from zero clearance to a small
                    # contact depth. Pushing deeper never improves the score.
                    error = z - max(-.010, min(z, 0.))
                    if error == 0.:
                        continue
                    cost[row + (k,)] += self.weight * error * error
                    if H is None:
                        continue
                    g = feet[foot, j]
                    axis = d.geom_xmat[g, 2::3]
                    tip = d.geom_xpos[g] - np.sign(axis[2]) * m.geom_size[g, 1] * axis
                    mujoco.mj_jac(m, d, self.jac, None, tip, m.geom_bodyid[g])
                    dz = self.jac[2]
                    grad[k, :35] += self.weight * error * dz
                    H[k, :35, :35] += self.weight * np.outer(dz, dz)
        return cost
