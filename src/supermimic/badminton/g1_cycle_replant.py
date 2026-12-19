"""Re-centre a standing reference on the measured landing, without moving the robot.

Only the next support target is changed. A private nominal model tests the
existing feedback law before accepting a shift. It never reads the simulator's
surface, next serve, measured impact, or future reference trajectory.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .g1_ddp import Model
from .g1_rally import build


def offsets(q, v, goal, slip):
    """Residual measured from feet and a short projection of base motion."""
    root = q[:2] - goal[:2]
    moving = root + 0.21 * v[:2]
    anchors = np.stack(
        [
            np.zeros(2),
            root,
            moving,
            slip,
            0.75 * slip,
            0.5 * slip,
            0.25 * slip,
            1.10 * slip,
            0.5 * (slip + moving),
        ]
    )
    lengths = np.linalg.norm(anchors, axis=1)
    return anchors / np.maximum(1.0, lengths[:, None] / 0.245)


def select(x, goal, shifts):
    """Stop only if the unmodified rest controller would lose support."""
    if not np.isfinite(x).all() or not np.isfinite(shifts).all():
        raise ValueError("Nonfinite support predictions")
    z = x[:, :, 2]
    # peak horizontal velocity during the last 200 ms
    rate = np.linalg.norm(x[:, -20:, 36:38], axis=-1).max(1)
    lean = np.linalg.norm(x[:, -1, 4:6], axis=-1)
    err = np.linalg.norm(x[:, -1, :2] - goal[:2] - shifts, axis=1)
    if z[0].min() > 0.65 and rate[0] < 0.24 and lean[0] < 0.12:
        return 0
    eligible = (z.min(1) > 0.645) & (rate < 0.20) & (lean < 0.115)
    loss = (
        (rate / 0.10) ** 2
        + (0.45 * err / 0.055) ** 2
        + (lean / 0.10) ** 2
        + 0.26 * (np.linalg.norm(shifts, axis=1) / 0.14) ** 2
    )
    if not eligible.any():
        return 0
    return int(np.argmin(np.where(eligible, loss, np.inf)))


class Replant:
    def __init__(self, hand):
        m, self.scratch, mot = build(hand)
        self.sim = Model(m, mot, threads=1)
        self.feet = mot.foot_capsules

    def soles(self, q):
        self.scratch.qpos[:] = q
        mujoco.mj_fwdPosition(self.sim.m, self.scratch)
        return self.scratch.geom_xpos[self.feet].mean(axis=1)

    def apply(self, p, j):
        if j != p.free or j != p.step or j >= len(p.u):
            raise ValueError("Replant only at an idle transition")
        q, v, goal = p.d.qpos, p.d.qvel, p.nom[j]
        if (
            q[2] < 0.645
            or q[2] > 0.835
            or np.linalg.norm(v[:3]) > 0.80
            or (np.linalg.norm(q[:2] - goal[:2]) < 0.045 and np.linalg.norm(v[:2]) < 0.20)
        ):
            return None
        slip = self.soles(q) - self.soles(goal)
        if slip[:, 2].max() > 0.060:
            return None
        shifts = offsets(q, v, goal, slip[:, :2].mean(0))
        if np.linalg.norm(shifts, axis=1).max() < 0.025:
            return None
        n = 105
        targets = np.tile(np.r_[goal, np.zeros(35)], (len(shifts), n + 1, 1))
        targets[:, :, :2] += shifts[:, None]
        u = np.tile(p.u[j], (n, 1))
        K = np.tile(p.K[j], (n, 1, 1))
        x, _, _ = self.sim.shoot(
            np.r_[q, v],
            np.zeros(35),
            targets,
            u,
            np.full(n, 20),
            K,
            np.zeros_like(u),
            np.zeros(len(shifts)),
            cap=p.cap,
        )
        choice = select(x, goal, shifts)
        if not choice:
            return None
        dx = shifts[choice]
        p.nom[j:, :2] += dx
        p.translation = p.translation + dx
        from .g1_cycle_route import refresh_points

        refresh_points(p)
        return dict(offset=dx.tolist(), predicted_height=x[[0, choice], -1, 2].tolist(), time=0.01 * j)
