"""Offer fast early returns and reward verified forward takeoff in training.

An offer supplies an action to the existing ranked proposal set. No answer
is forced. Neither evaluation nor action generation reads training credits.
"""

from __future__ import annotations

import numpy as np


def propose(forecast, base, drag):
    """One extra flat-attack intent from the measured flight in court axes.

    The receiver may move while the shot travels. The target is a free-flight
    estimate used to rank candidate aims, never a constraint on the shuttle.
    """
    forecast, base = np.asarray(forecast), np.asarray(base)
    if (
        forecast.shape != (6,)
        or base.shape != (3,)
        or not np.isfinite(forecast).all()
        or not np.isfinite(base).all()
        or not 0.05 <= drag <= 0.55
    ):
        raise ValueError("Invalid incoming observation or velocity")
    if (
        abs(base[0]) < 32.0
        or base[2] >= -0.25
        or forecast[0] * base[0] >= 0.0
        or not 0.60 < abs(forecast[0]) < 4.12
        or not 1.75 < forecast[2] < 3.2
    ):
        return
    from .g1_cycle_duel import project
    from .g1_cycle_intent import aim
    from .g1_cycle_rk import flight

    v = aim(forecast, base, drag, 0.94)
    # Vary pitch and power locally. Leave choice of straight/cross-court
    # direction, pace, spin-free exit and the actual motion to the actor.
    factors = np.array([1.0, 0.95, 0.9, 0.85])
    raw = np.repeat(v[None].astype(float), 7 * len(factors), axis=0)
    raw[:, :2] *= np.repeat(factors, 7)[:, None]
    raw[:, 2] = np.minimum(
        -0.45, raw[:, 2] + np.tile([1.0, 0.0, -0.8, -1.6, -2.4, -3.2, -4.0], 4)
    )
    landing = project(np.broadcast_to(forecast[:3], raw.shape), raw, drag)
    depth = np.abs(landing[:, 0])
    adjustment = np.linalg.norm(raw - base, axis=1)
    valid = (
        (landing[:, 0] * forecast[0] < 0.0)
        & (depth > 1.3)
        & (depth < 6.54)
        & (np.abs(landing[:, 1]) < 2.40)
        & (landing[:, 3] > 1.63)
        & (adjustment < 8.2)
    )
    if not valid.any():
        return
    cost = (
        0.105 * adjustment
        + 0.85 * np.maximum(0.0, depth - 5.9)
        + 5.0 * np.maximum(0.0, 1.72 - landing[:, 3])
    )
    i = int(np.where(valid, cost, np.inf).argmin())
    duration = float(0.68 * landing[i, 2])
    end = forecast[:3] + flight(raw[i], duration, k=drag, steps=32)[0]
    if end[0] * forecast[0] >= 0.0 or end[2] <= 0.15:
        return
    yield (
        raw[i],
        dict(
            style="attack",
            flight=duration,
            cluster=-1,
            rank=0,
            confidence=float(0.55 * np.exp(-cost[i])),
            predicted_intercept=end,
        ),
    )


def eligible(x):
    """Mark planned fast downward attacks in side-normalized duel features.

    This predicate is evaluated before a stroke. It never decides whether
    takeoff or impact has occurred. The physical labels are computed later.
    """
    from .g1_cycle_duel import WIDTH

    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] < WIDTH or not np.isfinite(x).all():
        raise ValueError("Expected finite duel proposals")
    return (
        (x[:, 11] * 25.0 > 29.)
        & (x[:, 13] < 0.)
        & (x[:, 5] * 5.0 > -4.42)
        & (x[:, 5] < 0.)
        & (x[:, 7] * 2.5 >= 1.65)
        & (x[:, 22] > 0.)
        & (x[:, 22] <= 1.)
        & (np.abs(x[:, 23]) <= 1.)
        & (x[:, 25] * 2.0 >= 1.54)
    )


def distance(side, start, end):
    """Signed progress to the net between measured start and takeoff."""
    if side not in (0, 1) or not np.isfinite([start, end]).all():
        raise ValueError("Invalid approach measurement")
    return float((1 - 2 * side) * (end - start))


def forward_jump(stroke):
    """Require the same stroke to pass the jump, contact and recovery checks."""
    return bool(
        stroke.get("planned")
        and stroke.get("legal")
        and stroke.get("stable")
        and stroke.get("bilateral_cycle")
        and stroke.get("advance_m", 0.0) >= 0.45
    )


def movement_credit(row, i):
    """Bounded reward for an executed launch or the preceding playable shot."""
    cycles = row["cycles"]
    if i >= len(cycles):
        return 0.0
    event = cycles[i]
    if not (event.get("planned") and event.get("legal") and event.get("stable")):
        return 0.0
    side = event["side"]
    audit = row["motor_audit"][side]
    if (
        audit["joint_excess_rad"] > 0.10
        or audit["self_depth_m"] > 0.02
        or audit["ground_depth_m"] > 0.04
        or not row["side_ok"][side]
    ):
        return 0.0
    launch = forward_jump(event)
    response = cycles[i + 1] if i + 1 < len(cycles) else {}
    other = response.get("side") == 1 - side and forward_jump(response)
    next_shot = cycles[i + 2] if i + 2 < len(cycles) else {}
    follow = (
        launch
        and response.get("legal")
        and next_shot.get("side") == side
        and next_shot.get("legal")
        and next_shot.get("planned")
        and next_shot.get("stable")
    )
    return float(launch) + 0.40 * float(other) + 0.55 * float(bool(follow))
