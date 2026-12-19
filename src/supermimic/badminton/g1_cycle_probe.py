"""Estimate string contact from the current measured state and planned input.

Training can call the private model on a batch of alternatives. Deployment
performs a single unconstrained prediction, then a learned correction. Never
write a predicted ball velocity or a state into live simulation.
"""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache

import mujoco
import numpy as np

from .g1_aim import basis
from .g1_cycle_rk import flight
from .g1_fit import native, pointer


@lru_cache(maxsize=4)
def private(m, hand, window):
    return native("g1_cycle_probe"), mujoco.MjData(m)


def contiguous(x):
    return np.ascontiguousarray(x, dtype=np.float64)


class Projection:
    def __init__(self, p, response, j, state, *, braking=False):
        self.braking = braking
        self.window = n = response.stop - j
        if n < 2 or n > 30 or p.dt != 0.0005 or response.combined:
            raise ValueError("Expected a 2 to 30 tick motor prediction on an additive controller")
        self.hand = p.hand
        self.model = getattr(p, "preview_model", p.m)
        self.lib, d = private(self.model, p.hand, n)
        self.preview = d
        i = p.names.index(response.name)
        self.sign = float(p.book[i]["hits"][p.docs[i]["lead"], 0])
        if abs(self.sign) != 1.0:
            raise ValueError("Invalid striking surface")
        self.site = p.site
        section = slice(j, response.stop + 1)
        self.state = np.asarray(state).copy()
        self.x = np.r_[p.d.qpos, p.d.qvel]
        self.goal = np.asarray(response.desired).copy()
        self.dof = 15 if p.hand == "left" else 22
        h = np.arange((n + 1) * 20 + 1) * p.dt
        pos, vel = flight(self.state[3:], h, k=response.tracker.drag, steps=6)
        self.ball = np.column_stack([pos + self.state[:3], vel])
        self.K = contiguous(p.K[section])
        self.q = contiguous(p.nom[section])
        self.v = contiguous(p.speed[section])
        self.u = contiguous(p.u[section])
        self.act = contiguous(p.mot.a)
        self.span = p.limit / p.kp
        self.cap = contiguous(0.60 * self.span)
        self.modes = np.pad(basis(p.hand, np.arange(n + 1), self.span), ((0, 0), (0, 1), (0, 0)))
        expected = [
            (n + 1, 29, 70),
            (n + 1, 36),
            (n + 1, 35),
            (n + 1, 29),
            (29,),
            (29,),
            ((n + 1) * 20 + 1, 6),
            (71,),
        ]
        if [
            z.shape for z in (self.K, self.q, self.v, self.u, self.act, self.cap, self.ball, self.x)
        ] != expected:
            raise ValueError("Incorrect motor grid or sensor data")
        if (
            self.x.dtype != np.float64
            or self.ball.dtype != np.float64
            or abs(np.linalg.norm(self.x[3:7]) - 1.0) > 0.02
        ):
            raise ValueError("Invalid initial measurement")

    def arm(self, amplitudes):
        """Return estimated string contact plus the striking arm envelope."""
        return self._run(amplitudes, True)

    def run(self, amplitudes):
        return self._run(amplitudes, False)

    def _run(self, amplitudes, report):
        a = contiguous(amplitudes)
        if a.ndim != 2 or a.shape[1] != 14 or not len(a) or len(a) > 256 or not np.isfinite(a).all():
            raise ValueError("Expected a finite batch of bounded 14-D actions")
        u = contiguous(self.u + (a @ self.modes.reshape(14, -1)).reshape(len(a), *self.u.shape))
        out = np.empty((len(a), 17))
        arrays = self.act, self.x, self.q, self.v, self.K, u, self.cap, self.ball, out
        if report:
            arm = np.empty((len(a), 28))
            extra = [pointer(arm)]
            fn = self.lib.cycle_probe_arm
        else:
            extra = []
            fn = self.lib.cycle_probe
        code = fn(
            pointer(self.model),
            pointer(self.preview),
            int(self.site),
            ct.c_double(self.sign),
            len(a),
            self.window + 1,
            *map(pointer, arrays),
            self.dof + 3,
            *extra,
        )
        if code or not np.isfinite(out).all():
            raise ArithmeticError(f"Invalid branch {code}")
        if report:
            if not np.isfinite(arm).all():
                raise ArithmeticError("Invalid arm prediction")
            return out, arm.reshape(-1, 4, 7)
        return out if self.braking else out[:, :15].copy()

    def features(self, y):
        # All measurements and forecasts are available before the strike.
        j = self.dof
        dx = np.empty(70)
        mujoco.mj_differentiatePos(self.model, dx[:35], 1.0, self.q[0], self.x[:36])
        dx[35:] = self.x[36:] - self.v[0]
        arm = self.x[7 + j : 14 + j]
        mean = self.u[:-1, j : j + 7].mean(0)
        late = self.u[-2, j : j + 7]
        reserve = [overshoot(y), y[16]] if self.braking else []
        return np.r_[
            y[3:6] - self.goal,
            y[:3],
            y[12],
            y[6:12],
            y[13:15],
            self.goal,
            self.state[3:],
            dx,
            arm,
            mean,
            late,
            reserve,
        ]


def overshoot(y):
    """Reach margin at the end of a 20 ms linear deceleration."""
    return np.maximum(y[..., 15] + 0.010 * np.maximum(0.0, y[..., 16]) - 2.04, 0.0)


def error(y, goal, *, brake_weight=1.0, speed_slack=1.0):
    """Keep the flight direction accurate when relaxing smash speed."""
    if not 0.0 < brake_weight <= 16.0 or not 1.0 <= speed_slack <= 10.0:
        raise ValueError("Invalid braking priority or speed tolerance")
    speed = y[:, 3:6] - goal
    if speed_slack > 1.0 and np.linalg.norm(goal) > 32.0:
        axis = np.asarray(goal) / np.linalg.norm(goal)
        # Only the component parallel to the intended flight can relax.
        speed -= (1.0 - 1.0 / speed_slack) * (speed @ axis)[:, None] * axis
    speed = speed / [0.40, 0.28, 0.22]
    center = y[:, 1:3] / [0.135, 0.101]
    radius = np.linalg.norm(center, axis=1)
    weight = 1.0 + np.maximum(0.0, radius - 0.60) * 8.0
    closing = np.minimum(y[:, 13], 0.0) / 0.15
    gap = y[:, 0] / 0.002 + closing
    task = np.column_stack([speed, center * weight[:, None], gap])
    if y.shape[1] == 17:
        return np.column_stack([task, brake_weight * overshoot(y) / 0.023])
    return task


def learn(
    probe, loops=4, epsilon=0.001, reg=26.0, damping=130.0, limit=0.22, *, brake_weight=1.0, speed_slack=1.0
):
    """Supervise a local correction using unfrozen motor and contact dynamics."""
    amp = np.zeros(14)
    h = np.eye(14)

    def objective(y):
        return error(y, probe.goal, brake_weight=brake_weight, speed_slack=speed_slack)

    def target(y, u):
        return (objective(y) ** 2).sum(1) + reg * (u**2).sum(1)

    y0 = probe.run(amp[None])
    start = y0[0]
    y = y0
    history = [float(target(y, amp[None])[0])]
    for _ in range(loops):
        r = objective(y)
        shifted = probe.run(amp[None] + epsilon * h)
        J = ((objective(shifted) - r) / epsilon).T.clip(-1200.0, 1200.0)
        if len(history) == 1:
            initial = J.copy()
        delta = np.linalg.solve(J.T @ J + h * (reg + damping), -J.T @ r[0] - reg * amp)
        delta *= min(1.0, 0.21 / max(np.linalg.norm(delta), 1.0e-8))
        choices = np.clip(amp[None] + np.array([1.0, 0.5, 0.2])[:, None] * delta, -limit, limit)
        pred = probe.run(choices)
        scores = target(pred, choices)
        k = scores.argmin()
        if scores[k] >= history[-1]:
            break
        amp = choices[k]
        y = pred[k : k + 1]
        history.append(float(scores[k]))
        if history[-1] < 0.075:
            break
    return dict(
        x=probe.features(start),
        teacher=amp,
        jac=initial,
        start=start,
        end=y[0],
        goal=probe.goal,
        loss=np.array([history[0], history[-1]]),
    )
