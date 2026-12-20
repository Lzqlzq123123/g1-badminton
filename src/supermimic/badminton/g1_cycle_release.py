"""Post-strike clearance and joint-stop filter for the G1 swing.

The optional teacher rolls a private nominal G1 forward from *current*
measurements under the already selected motor references. It never receives
the opponent, ball, future measurements, contact events or reference videos.
It alters only targets sent to the existing PD controller. The following
learner can reuse the teacher's local proposals with no deployment rollouts.
"""

from __future__ import annotations

import numpy as np

from .g1_ddp import Model
from .g1_fit import native, pointer
from .g1_rally import build

LEAD = 2
TICKS = 15


def pairs(m, hand):
    """Collisions between racquet, hand, wrist and the opposite arm."""
    other = "right" if hand == "left" else "left"

    def ids(prefix, parts):
        return [
            i
            for i in range(m.ngeom)
            if m.geom(i).name.endswith("_collision")
            and m.geom(i).name.startswith(tuple("near/" + prefix + "_" + s for s in parts))
        ]

    arm = ids(other, ("elbow", "wrist", "hand", "shoulder"))
    swing = ids(hand, ("wrist", "hand")) + [m.geom("near/" + s).id for s in ("strings", "shaft")]
    if not arm or len(swing) < 3:
        raise ValueError("Missing arm collision geometry")
    return np.ascontiguousarray([(a, b) for a in swing for b in arm], dtype=np.float64)


def swept_arms(states, intervals=4):
    """Interpolate joint paths, keeping each robot's root frame fixed.

    All pairs checked by guard_gap are on the same body tree, so the
    common base transform cancels. Velocities are in rad/s at 10 ms knots.
    """
    if states.ndim != 3 or states.shape[-1] != 71 or intervals not in (2, 4, 8):
        raise ValueError("Expected a G1 joint rollout with 2, 4 or 8 subdivisions")
    t = np.arange(1, intervals + 1, dtype=float)[None, None, :, None] / intervals
    q, v = states[..., 7:36], states[..., 42:71]
    shape = (states.shape[0], states.shape[1] - 1, intervals, 36)
    samples = np.zeros(shape)
    samples[..., 3] = 1.0
    samples[..., 7:] = (
        (1.0 - 3.0 * t**2 + 2.0 * t**3) * q[:, :-1, None, :]
        + (3.0 * t**2 - 2.0 * t**3) * q[:, 1:, None, :]
        + (t - 2.0 * t**2 + t**3) * 0.01 * v[:, :-1, None, :]
        + (t**3 - t**2) * 0.01 * v[:, 1:, None, :]
    )
    return samples.reshape(len(states), -1, 36)


def arm_cost(states, limits):
    """Signed maximum of a joint overrun, including the between-tick midpoint."""
    q = states[:, :, 7:36]
    v = states[:, :, 42:71]
    mid = 0.5 * (q[:, 1:] + q[:, :-1]) + 0.00125 * (v[:, :-1] - v[:, 1:])
    lo = limits[:, 0] - np.minimum(mid, q[:, 1:]).min(1)
    high = np.maximum(mid, q[:, 1:]).max(1) - limits[:, 1]
    return np.maximum(lo, high), np.where(high > lo, -1.0, 1.0)


def smooth_controls(amplitudes, span):
    """Two overlapping 80 ms offsets for each arm axis, with no leg override."""
    if amplitudes.ndim != 2 or amplitudes.shape[1] != 28 or not np.isfinite(amplitudes).all():
        raise ValueError("Invalid arm action")
    phase = np.arange(TICKS) + 0.5
    f = np.sin(np.pi * np.clip((phase + 1.5) / 8.8, 0, 1)) ** 2
    g = np.sin(np.pi * np.clip((phase - 3.0) / 9.0, 0, 1)) ** 2
    blocks = amplitudes.reshape(-1, 2, 14)
    u = np.zeros((len(amplitudes), TICKS, 29))
    u[:, :, 15:] = np.einsum("bai,aj->bji", blocks, np.stack([f, g]))
    return np.clip(u, -1.05, 1.05) * span


def search(rollout, u, span, hand, rounds=5, population=44):
    if not 2 <= rounds <= 12 or not 12 <= population <= 200:
        raise ValueError("Invalid search budget")
    rng = np.random.default_rng(15482)
    scales = np.array([0.10, 0.15, 0.22, 0.25, 0.4, 0.44, 0.38, 0.38, 0.46, 0.42, 0.52, 0.15, 0.15, 0.15])
    if hand == "right":
        scales = np.roll(scales, 7)
    scales = np.r_[scales, 0.76 * scales]
    mean = np.zeros(28)
    spread = scales.copy()
    best = mean.copy()
    for _ in range(rounds):
        pars = np.vstack([np.zeros(28), best, mean, mean + spread * rng.normal(size=(population, 28))])
        pars = np.clip(pars, -1.05, 1.05)
        delta = smooth_controls(pars, span)
        x, excess, _, clear = rollout(u[None] + delta)
        pos = np.linalg.norm(x[:, -1, 22:36] - x[0, -1, 22:36], axis=1)
        rate = np.linalg.norm(x[:, -1, 57:] - x[0, -1, 57:], axis=1)
        effort = np.square(delta / span).sum((1, 2))
        stop = np.maximum(0.0, excess - 0.024) / 0.040
        score = (stop**2).sum(1) + 1.2 * (stop.max(1) ** 2)
        score += 1.36 * (np.maximum(0.0, 0.007 - clear) / 0.012) ** 2
        score += 0.095 * (pos / 0.22) ** 2 + 0.041 * (rate / 5.0) ** 2 + 0.085 * effort
        score += 0.35 * (np.linalg.norm(x[:, -1, :3] - x[0, -1, :3], axis=1) / 0.013) ** 2
        if not np.isfinite(score).all():
            raise ArithmeticError("Nonfinite clearance loss")
        order = np.argsort(score)
        elites = pars[order[: max(4, population // 6)]]
        best = elites[0].copy()
        mean = 0.18 * mean + 0.82 * elites.mean(0)
        spread = np.maximum(0.08 * scales, 0.25 * spread + 0.75 * elites.std(0))
    i = int(order[0])
    if score[i] + 0.28 >= score[0]:
        i = 0
    record = dict(
        option=i,
        gap=[float(clear[j]) for j in (0, i)],
        excess=[float(excess[j].max()) for j in (0, i)],
        loss=[float(score[j]) for j in (0, i)],
        act=pars[i].tolist(),
    )
    return record, delta[i], score, delta


class Teacher:
    def __init__(self, hand, threshold, swept=False):
        self.swept = swept
        self.hand = hand
        self.threshold = threshold
        m, _, mot = build(hand)
        self.sim = Model(m, mot, threads=1)
        self.pairs = pairs(m, hand)
        self.lib = native("g1_cycle_guard")

    def clearance(self, q):
        q = np.ascontiguousarray(q, dtype=np.float64)
        if q.ndim != 3 or q.shape[-1] != 36:
            raise ValueError("Invalid rollout")
        gap = np.empty(len(q))
        code = self.lib.guard_gap(
            pointer(self.sim.m),
            len(q),
            q.shape[1],
            len(self.pairs),
            1,
            pointer(self.pairs),
            pointer(q),
            pointer(gap),
        )
        if code or not np.isfinite(gap).all():
            raise ArithmeticError("Failed to evaluate arm distance")
        return gap

    def preview(self, p, j):
        """Return a local dynamics predictor over the current motor plan, if complete."""
        u = p.u[j : j + TICKS]
        sl = slice(j, j + TICKS + 1)
        ref = np.column_stack((p.nom[sl], p.speed[sl]))
        K = p.K[j : j + TICKS]
        state = np.r_[p.d.qpos, p.d.qvel]
        if len(ref) != TICKS + 1 or len(u) != TICKS or len(K) != TICKS:
            return None

        def rollout(commands):
            X = self.sim.shoot(
                state,
                np.zeros(35),
                ref,
                commands,
                np.full(TICKS, 20),
                K,
                np.zeros_like(u),
                np.zeros(len(commands)),
                cap=0.6,
            )[0]
            peak, signs = arm_cost(X, self.sim.m.jnt_range[1:])
            gap = self.clearance(swept_arms(X) if self.swept else X[:, 1:, :36])
            return X, peak[:, 15:], signs, gap

        return rollout

    def assess(self, p, j, *, diagnostics=None):
        rollout = self.preview(p, j)
        if rollout is None:
            return None
        u = p.u[j : j + TICKS]
        _, peak, signs, gap = rollout(u[None])
        if diagnostics is not None:
            diagnostics.update(excess=float(peak.max()), gap=float(gap[0]))
        if peak.max() <= self.threshold and gap[0] >= -0.020:
            return None
        return search(rollout, u, self.sim.span, self.hand)


class Guard:
    def __init__(self, threshold, swept=False):
        self.swept = swept
        if not 0.0 < threshold <= 0.35:
            raise ValueError("Invalid wrist threshold")
        self.threshold = threshold
        self.engines = {}

    def apply(self, p, j):
        if p.hand not in self.engines:
            self.engines[p.hand] = Teacher(p.hand, self.threshold, self.swept)
        result = self.engines[p.hand].assess(p, j)
        if result is not None:
            record, change, _, _ = result
            p.u[j : j + TICKS] += change
            return record
