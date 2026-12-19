"""Apply a learned policy on a translated, rotated patch of the court.

This change of coordinates is fixed at the beginning of the test. The
physical robot, shuttle, net and floor stay in the court frame. The actor
reads the motion in the local coordinate system of the starting stance.
"""

from __future__ import annotations

import copy

import mujoco
import numpy as np


class Stance:
    def __init__(self, origin, offset, yaw):
        self.yaw = float(yaw)
        self.offset = np.asarray(offset, dtype=float)
        a, b = np.cos(yaw), np.sin(yaw)
        self.R = np.array([[a, -b, 0.0], [b, a, 0.0], [0.0, 0.0, 1.0]])
        self.t = np.r_[origin, 0.0] + np.r_[self.offset, 0.0] - self.R @ np.r_[origin, 0.0]
        self.quaternion = np.array([np.cos(yaw * 0.5), 0.0, 0.0, np.sin(yaw * 0.5)])
        self.inverse = self.quaternion * [1.0, -1.0, -1.0, -1.0]

    @classmethod
    def sample(cls, origin, seed, extent, angle, *, depth=None, lateral=None):
        """Choose a ready stance before observing any flight, then add jitter."""
        rng = np.random.default_rng(seed + 794393)
        xy = rng.uniform(-1.0, 1.0, 2) * np.array([0.62, 1.0]) * extent
        if depth is not None:
            if not 0.48 <= depth <= 6.7:
                raise ValueError("Expected an initial depth on the receiving half")
            xy[0] += np.copysign(depth, origin[0]) - origin[0]
        if lateral is not None:
            if not -2.59 <= lateral <= 2.59:
                raise ValueError("Expected a lateral position inside the singles court")
            xy[1] += lateral - origin[1]
        return cls(origin, xy, rng.uniform(-1.0, 1.0) * np.deg2rad(angle))

    def global_position(self, x):
        return np.asarray(x) @ self.R.T + self.t

    def local_flight(self, x):
        if x is None:
            return None
        s = np.asarray(x).copy()
        s[..., :3] = (s[..., :3] - self.t) @ self.R
        s[..., 3:] = s[..., 3:] @ self.R
        return s

    def start(self, p):
        """Only the initial physics state is set. Thereafter read() copies
        measurements in the reverse direction, with no plant writes."""
        body = copy.copy(p)
        body.d = mujoco.MjData(p.m)
        q, v = body.d.qpos, body.d.qvel
        q[:] = p.d.qpos
        q[:3] = self.global_position(q[:3])
        mujoco.mju_mulQuat(q[3:7], self.quaternion, p.d.qpos[3:7])
        v[:] = p.d.qvel
        v[:3] = self.R @ v[:3]
        return body

    def read(self, p, body):
        q, v = p.d.qpos, p.d.qvel
        q[:] = body.d.qpos
        q[:3] = (q[:3] - self.t) @ self.R
        mujoco.mju_mulQuat(q[3:7], self.inverse, body.d.qpos[3:7])
        v[:] = body.d.qvel
        v[:3] = v[:3] @ self.R
