"""Estimate arm travel before contact without replacing any joint state.

This optional teacher uses a scratch copy of the nominal dynamics after
the wrist student. It considers only the current observations, existing
motor plan and a short horizon through the hitting plane. A proposal pays
for deviation from the unmodified predicted exit and impact location.
"""

from __future__ import annotations

import numpy as np

from .g1_cycle_probe import Projection
from .g1_cycle_rescue import apply, radius

WINDOW = 6


def margins(arms, limits, brake_time=0.007):
    """Signed excess both during the swing and during initial braking."""
    if (
        arms.ndim != 3
        or arms.shape[1:] != (4, 7)
        or limits.shape != (7, 2)
        or not np.isfinite(arms).all()
        or not np.isfinite(limits).all()
        or (limits[:, 0] >= limits[:, 1]).any()
        or not 0.0 <= brake_time <= 0.015
    ):
        raise ValueError("Invalid arm measurements")
    lo, hi = limits.T
    at, speed, lower, upper = arms.transpose(1, 0, 2)
    travel = at + brake_time * speed
    observed = np.maximum(lo - lower, upper - hi)
    projected = np.maximum(lo - travel, travel - hi)
    return np.maximum(observed, projected)


def task_change(y, start):
    """Allow small speed loss along the flight, preserving its direction."""
    difference = y[:, 3:6] - start[3:6]
    axis = start[3:6] / max(0.1, np.linalg.norm(start[3:6]))
    difference -= 0.70 * (difference @ axis)[:, None] * axis
    center = (y[:, :3] - start[:3]) / [0.0035, 0.023, 0.018]
    return np.column_stack(
        [
            difference / [1.0, 0.76, 0.60],
            center,
            np.maximum(0.0, radius(y) - max(0.72, float(radius(start)))) / 0.08,
        ]
    )


def solve(probe, threshold, rounds=3, *, diagnostics=None):
    """Bounded regularized Gauss-Newton adjustment to seven arm servos."""
    if not 0.02 <= threshold <= 0.25 or not 1 <= rounds <= 7:
        raise ValueError("Invalid arm threshold or iteration budget")
    limits = probe.model.jnt_range[probe.dof + 1 : probe.dof + 8]
    eye = np.eye(14)
    initial = np.zeros((1, 14))
    original, states = probe.arm(initial)
    y0 = original[0]
    risk = margins(states, limits)[0]
    peak = float(risk.max())
    if diagnostics is not None:
        diagnostics.update(peak=peak, nominal=y0.copy(), arms=states[0].copy())
    if peak <= threshold or y0[13] < 0.5:
        return None
    goal = max(0.018, 0.58 * threshold)

    def evaluate(a):
        y, arms = probe.arm(a)
        excess = margins(arms, limits)
        error = np.column_stack([task_change(y, y0), np.maximum(0.0, excess - goal) / 0.019])
        return error, excess.max(1), y

    action = initial[0]
    err = np.r_[np.zeros(7), np.maximum(0.0, risk - goal) / 0.019]
    loss = float(err @ err)
    best = None
    epsilon = 0.007
    regularizer = 9.0
    for _ in range(rounds):
        diffs = evaluate(np.vstack([action + epsilon * eye, action - epsilon * eye]))[0]
        jac = ((diffs[:14] - diffs[14:]) / (2 * epsilon)).T.clip(-900.0, 900.0)
        change = np.linalg.solve(
            jac.T @ jac + (regularizer + 12.0) * eye, -jac.T @ err - regularizer * action
        )
        scale = min(1.0, 0.42 / max(1.0e-9, np.linalg.norm(change)))
        alts = np.clip(action + np.array([1.0, 0.57, 0.28, 0.13])[:, None] * change * scale, -0.46, 0.46)
        residual, limits_after, y = evaluate(alts)
        costs = np.square(residual).sum(1) + regularizer * np.square(alts).sum(1)
        # Do not exchange an otherwise serviceable strike for a lower
        # arm penalty. The live impact remains a separate physical test.
        feasible = (
            (radius(y) <= max(0.94, float(radius(y0)) + 0.015))
            & (np.abs(y[:, 0]) <= max(0.0035, abs(y0[0]) + 0.0004))
            & (np.linalg.norm(residual[:, :3], axis=1) < 2.25)
            & (y[:, 13] >= min(1.0, y0[13]))
        )
        costs[~feasible] = np.inf
        k = int(costs.argmin())
        if costs[k] >= loss:
            break
        loss = float(costs[k])
        action, err = alts[k], residual[k]
        if limits_after[k] <= peak - 0.006:
            best = (
                action,
                dict(
                    before=peak,
                    after=float(limits_after[k]),
                    effort=float(np.linalg.norm(action)),
                    face_change=float(np.linalg.norm(y[k, 3:6] - y0[3:6])),
                ),
            )
        if limits_after[k] < threshold - 0.01:
            break
    return best


def protect(p, response, j, state, threshold):
    if state is None or j != response.end - WINDOW:
        return
    probe = Projection(p, response, j, state, braking=True)
    proposal = solve(probe, threshold)
    if proposal is None:
        return
    amplitude, record = proposal
    apply(p, j, response.stop, probe, amplitude)
    if getattr(p, "latest", None) is not None:
        p.latest["arm_guard"] = dict(at=0.01 * j, **record)
