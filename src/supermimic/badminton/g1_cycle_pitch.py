"""Teacher for last-moment correction of flat, fast downward returns.

The teacher projects changes to short servo pulses, never acts on the ball.
Use the front and rear margins together. At high speed, aiming farther down
can clear the baseline at the price of missing the top of the net.
"""

from __future__ import annotations

import numpy as np

from .g1_cycle_envelope import margins
from .g1_cycle_probe import Projection
from .g1_cycle_rescue import apply, features, radius


def heights(z, velocity, distances, drag, steps=24):
    """Estimated heights in parallel at several horizontal distances.

    Parameterize the flight by horizontal distance, integrating slope and
    inverse squared horizontal speed. Negative results indicate a crossing
    before the requested line. Bound derivatives only for unusable flights.
    """
    if not 0.05 <= drag <= 0.55 or not 1 <= steps <= 256:
        raise ValueError("Invalid drag or integration budget")
    distances = np.asarray(distances, float)
    velocity = np.asarray(velocity, float)
    if (
        velocity.ndim != 2
        or velocity.shape[1] != 3
        or distances.ndim != 2
        or len(velocity) != len(distances)
        or (distances < 0).any()
        or not all(np.isfinite(x).all() for x in (distances, velocity, np.asarray(z)))
    ):
        raise ValueError("Invalid projected trajectory")
    horizontal = np.linalg.norm(velocity[:, :2], axis=1, keepdims=True).clip(min=4.0)
    slope = velocity[:, 2:] / horizontal
    inverse = 1.0 / horizontal**2
    ds = distances / steps
    h = (
        np.broadcast_to(np.asarray(z).reshape(-1, 1), distances.shape)
        .copy()
        .astype(float)
    )
    for _ in range(steps):
        mid_slope = slope - 4.905 * ds * inverse
        mid_inverse = inverse * (1.0 + ds * drag * np.hypot(1.0, slope))
        h += ds * mid_slope
        slope = np.maximum(-6.0, slope - 9.81 * ds * mid_inverse)
        inverse = np.minimum(
            0.5, inverse + 2.0 * ds * drag * mid_inverse * np.hypot(1.0, mid_slope)
        )
    return h


def corridors(probe, y, drag, frame=None):
    """Net clearance and projected height 55 cm before the baseline."""
    t = (y[:, 12] + probe.window * 20).clip(0, len(probe.ball) - 1)
    k = t.astype(int)
    start = probe.ball[k, :3] + (t - k)[:, None] * (
        probe.ball[(k + 1).clip(max=len(probe.ball) - 1), :3] - probe.ball[k, :3]
    )
    velocity = y[:, 3:6]
    if frame is not None:
        start = frame.global_position(start)
        velocity = velocity @ frame.R.T
    depth = np.abs(start[:, 0:1])
    forward = np.maximum(8.0, np.abs(velocity[:, 0:1]))
    distance = depth + [0.0, 6.15]
    lateral = start[:, 1:2] + distance * velocity[:, 1:2] / forward
    dx = distance * np.linalg.norm(velocity[:, :2], axis=1, keepdims=True) / forward
    h = heights(start[:, 2], velocity, dx.clip(max=16.0), drag)
    top = 1.524 + 0.026 * (lateral[:, 0] / 3.05) ** 2
    return np.column_stack((h[:, 0] - top, h[:, 1], lateral[:, 1], depth))


def needs_adjustment(start, before, goal):
    return not (
        start[13] < 7.0
        or abs(start[0]) > 0.007
        or radius(start) > 1.20
        or abs(start[3]) < 23.0
        or start[3] * goal[0] <= 0.0
        or before[3] > 4.05
        or (before[0] >= 0.105 and before[1] <= 0.04 and abs(before[2]) < 2.05)
    )


def solve(probe, drag, frame=None, *, rounds=2, diagnostics=None):
    """Trade small speed changes for legal depth without sacrificing the hit."""
    if not 1 <= rounds <= 5:
        raise ValueError("Invalid optimization budget")
    eye = np.eye(14)
    limits = probe.model.jnt_range[probe.dof + 1 : probe.dof + 8]
    zero = np.zeros((1, 14))
    raw, start_arms = probe.arm(zero)
    start = raw[0]
    before = corridors(probe, raw, drag, frame)[0]
    danger = margins(start_arms, limits)[0].max()
    if diagnostics is not None:
        diagnostics.update(
            before=before.tolist(), initial=start.tolist(), initial_peak=float(danger)
        )
    if not needs_adjustment(start, before, probe.goal):
        return None

    def objective(y, arms, predicted):
        v = y[:, 3:6] - start[3:6]
        return np.column_stack(
            (
                np.minimum(0.0, predicted[:, 0] - 0.145) / 0.035,
                np.maximum(0.0, predicted[:, 1] + 0.075) / 0.14,
                np.maximum(0.0, np.abs(predicted[:, 2]) - 1.98) / 0.30,
                v / [4.0, 1.25, 3.4],
                y[:, 0] / 0.0015,
                (y[:, 1:3] - start[1:3]) / [0.021, 0.016],
                np.maximum(0.0, radius(y) - 0.80) / 0.05,
                np.maximum(0.0, margins(arms, limits) - 0.065) / 0.019,
                np.minimum(0.0, y[:, 13] - 11.0) / 0.8,
                np.maximum(0.0, y[:, 5] + 0.5) / 0.9,
            )
        )

    action = zero[0]
    residual = objective(raw, start_arms, before[None])[0]
    first = best = float(residual @ residual)
    eps = 0.004
    selected = None
    for _ in range(rounds):
        y, arms = probe.arm(np.vstack([action + eps * eye, action - eps * eye]))
        r = objective(y, arms, corridors(probe, y, drag, frame))
        jac = ((r[:14] - r[14:]) / (2.0 * eps)).T.clip(-1100.0, 1100.0)
        if diagnostics is not None and "jac" not in diagnostics:
            diagnostics["jac"] = jac.copy()
        update = np.linalg.solve(
            jac.T @ jac + 78.0 * eye, -jac.T @ residual - 19.0 * action
        )
        update *= min(1.0, 0.28 / max(1.0e-8, np.linalg.norm(update)))
        values = (action + np.array([1.0, 0.65, 0.37, 0.17])[:, None] * update).clip(
            -0.30, 0.30
        )
        y, arms = probe.arm(values)
        pred = corridors(probe, y, drag, frame)
        errs = objective(y, arms, pred)
        costs = (errs**2).sum(1) + 19.0 * (values**2).sum(1)
        peak = margins(arms, limits).max(1)
        valid = (
            (radius(y) <= max(0.94, float(radius(start)) + 0.012))
            & (np.abs(y[:, 0]) <= max(0.0022, abs(start[0]) + 0.0002))
            & (pred[:, 0] > min(0.066, before[0] - 0.01))
            & (peak <= max(0.085, danger + 0.008))
            & (np.abs(y[:, 3]) >= min(29.0, abs(start[3]) - 1.0))
            & (y[:, 13] >= 7.0)
        )
        costs[~valid] = np.inf
        i = int(costs.argmin())
        if not costs[i] < best - 0.025:
            break
        action, best, residual = values[i], float(costs[i]), errs[i]
        selected = (
            action,
            dict(
                before=before.tolist(),
                after=pred[i].tolist(),
                loss=[first, best],
                peak=float(peak[i]),
                delta=(y[i, 3:6] - start[3:6]).tolist(),
            ),
        )
        if pred[i, 0] > 0.122 and pred[i, 1] < 0.02 and abs(pred[i, 2]) < 2.02:
            break
    return selected


def enabled(response):
    """Near, fast attacks only. Use the plan, never the measured outcome."""
    return (
        abs(response.desired[0]) > 32.0
        and response.desired[2] < 0.0
        and abs(response.goal[0]) < 4.42
    )


WIDTH = 145
VERSION = "g1_swing_depth_1"
SCALE = 0.30


def context(p):
    return getattr(p, "court_frame", getattr(p, "frame", None))


def inputs(probe, y, space, peak, drag):
    """One nominal preview and the swing already chosen by the player."""
    x = np.r_[features(probe, y), space, peak, drag].astype(np.float32)
    if x.shape != (WIDTH,) or not np.isfinite(x).all():
        raise ValueError("Invalid swing depth inputs")
    return x


class Teacher:
    """Use alternative motor proposals for supervision or a separate baseline."""

    def __init__(self, window=4, strength=1.0, *, collect=False):
        if not 2 <= window <= 6 or not 0.0 <= strength <= 1.5:
            raise ValueError("Expected a 20 to 60 ms correction and bounded gain")
        self.window, self.strength, self.collect = window, strength, collect
        self.sample = None

    def apply(self, p, response, j, state):
        if not enabled(response):
            return
        if response.stop - j != self.window:
            raise ValueError("Invalid swing clock")
        probe = Projection(p, response, j, state, braking=True)
        drag = response.tracker.drag
        diagnostic = {} if self.collect else None
        result = solve(probe, drag, context(p), diagnostics=diagnostic)
        if self.collect:
            x = inputs(
                probe,
                np.asarray(diagnostic["initial"]),
                diagnostic["before"],
                diagnostic["initial_peak"],
                drag,
            )
            take = result is not None
            amplitude = result[0] if take else np.zeros(14)
            self.sample = dict(
                x=x,
                teacher=amplitude.astype(np.float32),
                active=take,
                jac=np.asarray(diagnostic.get("jac", np.zeros((19, 14))), np.float32),
                loss=np.asarray(result[1]["loss"] if take else [0.0, 0.0], np.float32),
            )
        if result is not None:
            amplitude, record = result
            apply(p, j, response.stop, probe, amplitude * self.strength)
            return record


def network(hidden):
    from torch import nn

    return nn.Sequential(
        nn.Linear(WIDTH, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Linear(hidden, 80),
        nn.SiLU(),
        nn.Linear(80, 15),
    )


def infer(models, x):
    import torch

    out = torch.stack([net(x) for net in models])
    return out[:, :, 0].sigmoid().mean(0), SCALE * out[:, :, 1:].tanh().mean(0)


class Policy:
    """One nominal contact projection, one ensemble inference, no search."""

    def __init__(self, path, threshold=0.4, strength=1.0):
        import torch

        if not 0.0 <= threshold <= 1.0 or not 0.0 <= strength <= 1.5:
            raise ValueError("Invalid learned pitch controls")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            data["version"] != VERSION
            or not data["models"]
            or not 2 <= data["window"] <= 6
        ):
            raise ValueError("Expected a learned swing-depth controller")
        self.window = data["window"]
        self.mean, self.scale = data["mean"], data["scale"]
        if (
            not all(
                a.shape == (WIDTH,) and a.isfinite().all()
                for a in (self.mean, self.scale)
            )
            or not (self.scale > 0.0).all()
        ):
            raise ValueError("Invalid depth normalizer")
        self.models = []
        for weights in data["models"]:
            model = network(data["hidden"])
            model.load_state_dict(weights)
            self.models.append(model.eval())
        self.threshold, self.strength = threshold, strength

    def action(self, observation):
        import torch

        with torch.inference_mode():
            x = (torch.from_numpy(observation) - self.mean) / self.scale
            gate, action = infer(self.models, x[None].clamp(-7.0, 7.0))
        if not torch.isfinite(gate).all() or not torch.isfinite(action).all():
            raise ArithmeticError("Invalid late arm command")
        return float(gate[0]), action[0].numpy() * self.strength

    def apply(self, p, response, j, state):
        if not enabled(response):
            return
        if response.stop - j != self.window:
            raise ValueError("Invalid swing clock")
        probe = Projection(p, response, j, state, braking=True)
        drag = response.tracker.drag
        nominal, arms = probe.arm(np.zeros((1, 14)))
        start = nominal[0]
        limits = probe.model.jnt_range[probe.dof + 1 : probe.dof + 8]
        risk = margins(arms, limits)[0].max()
        space = corridors(probe, nominal, drag, context(p))[0]
        if not needs_adjustment(start, space, probe.goal):
            return
        confidence, amplitude = self.action(inputs(probe, start, space, risk, drag))
        active = bool(confidence >= self.threshold and self.strength)
        if active:
            apply(p, j, response.stop, probe, amplitude)
        return dict(probability=confidence, active=active, margin=space.tolist())
