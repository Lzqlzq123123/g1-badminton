"""Learn a short pre-contact arm correction from the projected envelope.

This branch reads delayed shuttle estimates, encoders and a local motor plan.
The optional preview uses one unmodified local rollout. Only the teacher searches alternatives.
"""

from __future__ import annotations

import numpy as np

from .g1_aim import basis
from .g1_cycle_clearance import Policy as ArmPolicy
from .g1_cycle_envelope import WINDOW, solve
from .g1_cycle_probe import Projection
from .g1_cycle_rescue import apply

KNOTS = np.array([0, 2, 4, 6])
WIDTH = 10 + (2 + 3 * len(KNOTS)) * 10
ACTIONS = 14
VERSION = "g1_windup_1"
MAX_AMPLITUDE = 0.46


def observe(p, response, j, state):
    """Current waist and striking arm, plus their own plan for the next 60 ms."""
    if (
        p.hand not in ("left", "right")
        or j < 0
        or j + WINDOW != response.stop
        or response.end != response.stop
        or response.combined
        or j + WINDOW >= min(len(p.nom), len(p.speed), len(p.u))
    ):
        raise ValueError("Expected six ticks before impact on an additive controller")
    start = 15 if p.hand == "left" else 22
    ids = np.r_[12:15, start : start + 7]
    q, v = p.d.qpos[7 + ids], p.d.qvel[6 + ids]
    ticks = (j + KNOTS)[:, None]
    ref = p.nom[ticks, 7 + ids]
    span = p.limit[ids] / p.kp[ids]
    command = (p.u[ticks, ids] - ref) / span
    x = np.concatenate(
        (
            [float(p.hand == "left")],
            state[:3] - response.goal,
            state[3:],
            response.desired,
            q,
            v,
            (ref - q).ravel(),
            p.speed[ticks, 6 + ids].ravel(),
            command.ravel(),
        )
    ).astype(np.float32)
    if x.shape != (WIDTH,) or not np.isfinite(x).all():
        raise ValueError("Invalid sensor data or motor plan")
    return x


def target(proposal, diagnostics):
    """Keep rejected attempts with zero command, even for a high initial risk."""
    row = np.zeros(ACTIONS + 4, np.float32)
    row[1:3] = diagnostics["peak"], diagnostics["peak"]
    if proposal is not None:
        amplitude, record = proposal
        if amplitude.shape != (ACTIONS,) or record["after"] >= diagnostics["peak"]:
            raise ValueError("Expected an improvement on the active arm")
        row[0], row[2] = 1.0, record["after"]
        row[3] = 100.0 * (diagnostics["peak"] - record["after"])
        row[4:] = amplitude / MAX_AMPLITUDE
    if not np.isfinite(row).all() or np.max(np.abs(row[4:])) > 1.00001:
        raise ValueError("Invalid envelope target")
    return row


PREVIEW_VERSION = "g1_windup_preview_1"
PREVIEW_WIDTH = WIDTH + 7 * 7 + 17


def augmented(x, probe, initial, arms):
    """Distances to both stops in a single unmodified motor forecast."""
    lo, hi = probe.model.jnt_range[probe.dof + 1 : probe.dof + 8].T
    at, speed, lower, upper = arms
    projected = at + 0.007 * speed
    gaps = np.stack(
        [lo - lower, upper - hi, lo - at, at - hi, lo - projected, projected - hi]
    ).clip(-0.32, 0.32)
    out = np.concatenate((x, initial, gaps.ravel(), speed)).astype(np.float32)
    if out.shape != (PREVIEW_WIDTH,) or not np.isfinite(out).all():
        raise ValueError("Invalid nominal joint forecast")
    return out


class Examples:
    def __init__(self, threshold, *, preview=False):
        if not 0.02 <= threshold <= 0.25:
            raise ValueError("Invalid training threshold")
        self.threshold = threshold
        self.preview = preview
        self.rows = []

    def apply(self, p, response, j, state):
        observation = observe(p, response, j, state)
        probe = Projection(p, response, j, state, braking=True)
        diagnostics = {}
        proposal = solve(probe, self.threshold, diagnostics=diagnostics)
        if self.preview:
            observation = augmented(
                observation, probe, diagnostics["nominal"], diagnostics["arms"]
            )
        self.rows.append((observation, target(proposal, diagnostics)))
        if proposal is not None:
            amplitude, record = proposal
            apply(p, j, response.stop, probe, amplitude)
            return record


class Policy(ArmPolicy):
    """Change only the seven active servos using two temporal basis functions."""

    version, width, actions = VERSION, WIDTH, ACTIONS

    def configure_schema(self, checkpoint):
        if checkpoint.get("version") == PREVIEW_VERSION:
            self.version, self.width = PREVIEW_VERSION, PREVIEW_WIDTH
        super().configure_schema(checkpoint)

    def apply(self, p, response, j, state):
        x = observe(p, response, j, state)
        if self.version == PREVIEW_VERSION:
            probe = Projection(p, response, j, state, braking=True)
            y, arms = probe.arm(np.zeros((1, ACTIONS)))
            x = augmented(x, probe, y[0], arms[0])
        record, command = self.infer(x)
        if record["active"]:
            amplitude = (MAX_AMPLITUDE * command[0]).clip(-0.58, 0.58)
            modes = basis(p.hand, np.arange(WINDOW + 1), p.limit / p.kp)
            p.u[j : response.stop] += np.einsum("i,ijk->jk", amplitude, modes)
        return record
