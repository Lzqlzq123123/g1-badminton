"""Causal position-only shuttle sensing at the 100 Hz control boundary.

The controller gets delayed 3-D points. The physical shuttle, its clock and
its air coefficient are never passed to the filter. This tests sensitivity
to state estimation and latency, independently of any image detector.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .g1_cycle_rk import flight
from .video_flight import DRAG, G, rk4


def add_options(parser):
    group = parser.add_argument_group("delayed observation of shuttle position")
    group.add_argument("--position-sensor", action="store_true")
    group.add_argument("--sensor-noise", type=float, default=0.003, help="RMS per coordinate (m)")
    group.add_argument("--sensor-delay", type=int, default=2, help="Latency in control ticks")
    group.add_argument("--sensor-period", type=int, default=1)
    group.add_argument("--sensor-loss", type=float, default=0.0)
    group.add_argument(
        "--refresh",
        type=int,
        default=0,
        help="Re-evaluate a tentative route after at most this many ticks, before the first step",
    )
    group.add_argument(
        "--scan-gap",
        type=int,
        default=0,
        help="Recheck a missing or urgent proposal within the original observation window, in 10 ms ticks",
    )
    group.add_argument("--sensor-drag", type=float, default=0.02, help="Relative prior SD of drag")


@dataclass(frozen=True)
class Sensor:
    noise: float = 0.003
    delay: int = 2
    period: int = 1
    loss: float = 0.0
    drag: float = 0.02
    refresh: int = 0
    scan_gap: int = 0

    def recheck(self, first, now, start, step=0):
        """Causal reconsideration with a fixed maximum wait for each incoming flight.

        With an early candidate, lock in before the approach is due. When
        there is no plan yet, scan again soon in case the first few samples
        were inaccurate. A missed observation cannot extend the deadline.
        """
        end = first + self.refresh
        if now >= end or (not self.scan_gap and now != first):
            return now
        limit = min(end, self.reconsider(now, start, step))
        if start is None and self.scan_gap:
            return min(limit, now + self.scan_gap)
        return limit

    def reconsider(self, now, start, step=0):
        """One additional measurement window, retaining two ticks of margin.

        start is the tentative stroke start. A prep step must be paid for
        before it. This function consumes no simulator or time-to-hit label.
        """
        slack = self.refresh if start is None else max(0, start - step - now - 2)
        return now + min(slack, self.refresh)

    def __post_init__(self):
        if (
            not 0.0 <= self.noise <= 0.1
            or not 0 <= self.delay <= 20
            or not 1 <= self.period <= 10
            or not 0.0 <= self.loss < 1.0
            or not 0.0 <= self.drag <= 0.25
            or not isinstance(self.refresh, int)
            or not 0 <= self.refresh <= 80
            or not isinstance(self.scan_gap, int)
            or not 0 <= self.scan_gap <= self.refresh
        ):
            raise ValueError("Invalid sensor configuration")

    @classmethod
    def options(cls, args):
        if not getattr(args, "position_sensor", False):
            if getattr(args, "refresh", 0) or getattr(args, "scan_gap", 0):
                raise ValueError("Extra observation time requires --position-sensor")
            return None
        result = cls(
            args.sensor_noise,
            args.sensor_delay,
            args.sensor_period,
            args.sensor_loss,
            args.sensor_drag,
            getattr(args, "refresh", 0),
            getattr(args, "scan_gap", 0),
        )
        if args.watch < result.delay + result.period:
            raise ValueError("Allow time to receive two positions before the decision")
        return result

    def start(self, seed, stroke=0):
        return PositionFilter(self, np.random.default_rng([672175, seed, stroke]))


def dynamics(x, dt):
    """RK4 prediction and discrete Jacobian of [position, velocity, drag]."""
    v = x[3:6]
    k = x[6]
    r, u = rk4(v, dt, k)
    y = np.empty_like(x)
    y[:3] = x[:3] + r
    y[3:6] = u
    y[6] = k
    w = 0.5 * (v + u)
    speed = max(np.linalg.norm(w), 1.0e-8)
    dv = -dt * k * (speed * np.eye(3) + np.outer(w, w) / speed)
    dvdk = -dt * speed * w
    m = np.eye(7)
    m[3:6, 3:6] += dv + 0.5 * dv @ dv
    m[3:6, 6] = dvdk + 0.5 * dv @ dvdk
    m[:3, 3:] = 0.5 * dt * (np.eye(3, 4) + m[3:6, 3:])
    return y, m


class PositionFilter:
    """Extended Kalman filter clocked by *capture* time, projected to now."""

    def __init__(self, config, rng):
        self.config = config
        self.rng = rng
        self.queue = deque()
        self.clock = None
        self.first = None
        self.n = 0
        self.variance = max(config.noise, 1.0e-5) ** 2
        self.drag = DRAG

    def correct(self, tick, position):
        self.n += 1
        if self.n == 1:
            self.x = np.r_[position, np.zeros(3), DRAG]
            self.stamp = tick
            return
        dt = 0.01 * (tick - self.stamp)
        self.stamp = tick
        if self.n == 2:
            # Integrate over the first interval rather than treating its
            # secant as the latest velocity, especially on a fast smash.
            v = (position - self.x[:3]) / dt
            accel = G - DRAG * np.linalg.norm(v) * v
            self.x[:3] = position
            self.x[3:6] = v + 0.5 * dt * accel
            self.cov = np.eye(7) * self.variance
            self.cov[3:6, 3:6] *= 2.0 / dt**2
            self.cov[3:6, 3:6] += np.eye(3) * (0.005 + (0.12 * dt * np.linalg.norm(accel)) ** 2)
            self.cov[:3, 3:6] = self.cov[3:6, :3] = np.eye(3) * self.variance / dt
            self.cov[6, 6] = (self.config.drag * DRAG) ** 2
            return
        # Handle longer gaps due to dropped frames without a large RK step.
        pieces = max(1, round(dt * 100))
        for _ in range(pieces):
            self.x, m = dynamics(self.x, dt / pieces)
            self.cov = m @ self.cov @ m.T
        innovation = self.cov[:3, :3] + np.eye(3) * self.variance
        gain = np.linalg.solve(innovation, self.cov[:3]).T
        self.x += gain @ (position - self.x[:3])
        self.cov -= gain @ self.cov[:3]
        self.cov = (self.cov + self.cov.T) * 0.5
        self.drag = self.x[6] = np.clip(self.x[6], 0.82 * DRAG, 1.18 * DRAG)

    def read(self, tick, position):
        """There is no parameter for the true velocity, drag or landing."""
        xyz = np.asarray(position, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Expected a finite position measurement")
        if self.clock is not None and tick != self.clock + 1:
            raise ValueError("Every control tick must be visited once")
        self.clock = tick
        if self.first is None:
            self.first = tick
        cfg = self.config
        if (tick - self.first) % cfg.period == 0 and self.rng.random() >= cfg.loss:
            self.queue.append((tick, xyz + self.rng.normal(size=3) * cfg.noise))
        while self.queue and self.queue[0][0] <= tick - cfg.delay:
            self.correct(*self.queue.popleft())
        if self.n < 2:
            return None
        elapsed = tick - self.stamp
        if not elapsed:
            return self.x[:6].copy()
        return self.forecast(self.x[:6], elapsed)

    def update(self, tick, state):
        # Called by the common controller after read(). Never assimilate
        # a prediction as a fresh observation, including in rotated frames.
        if tick != self.clock:
            raise ValueError("Stale measurement clock")

    def forecast(self, state, ticks):
        delta, v = flight(state[3:], ticks * 0.01, k=self.drag, steps=max(1, min(14, ticks)))
        return np.r_[state[:3] + delta, v]
