"""Move while the other G1 is receiving a measured shot.

The action starts after the same recovery interval used for scoring the
previous stroke. It never changes the grade, pose or clock of that stroke.
Its time and resulting nominal translation constrain the *next* decision.
"""

from __future__ import annotations

import numpy as np

from .g1_cycle_route import refresh_points
from .g1_cycle_tread import approach

WAIT = 50


def plan(current, target, steps, budget):
    """Choose a complete learned step over staying put, including a time cost."""
    gain = 0.072
    winner = None
    delta = target - current
    baseline = np.linalg.norm(delta)
    for s in steps:
        t = 0.01 * s.ticks
        if t > budget:
            continue
        score = baseline - np.linalg.norm(delta - s.offset) - 0.15 * t
        if score > gain:
            gain, winner = score, s
    return winner


def apply(p, step):
    """Book the next motor targets. Preserve all measured states and controls so far."""
    start = p.step
    end = start + step.ticks
    entry = p.latest
    if (
        not p.in_play
        or start < p.free + WAIT
        or entry is None
        or "cover" in entry
        or end >= len(p.u)
        or start < round(100 * entry["free"]) + WAIT
    ):
        raise ValueError("Cannot interrupt an active shot or book twice")
    b = approach(p, step)
    home = p.stance + p.translation
    span = slice(start, end)
    p.nom[span] = b["q"][:-1]
    p.nom[span, :2] += home - step.origin
    p.speed[span] = b["v"][:-1]
    p.K[span] = b["K"]
    p.u[span] = b["ctrl"]
    p.translation = p.translation + step.offset
    p.nom[end:, :2] = home + step.offset
    p.active = False
    p.free = end
    refresh_points(p)
    entry["cover"] = dict(step=step.name, start=start * 0.01, stop=end * 0.01, delta=step.offset.copy())


def enabled(p):
    return getattr(p, "cover_policy", None) is not None or bool(getattr(p, "cover_gain", 0.0))


def consider(p, j):
    if (
        not enabled(p)
        or not p.in_play
        or j != p.step
        or j != p.free + WAIT
        or p.latest is None
        or "cover" in p.latest
        or j != round(100.0 * p.latest["free"]) + WAIT
    ):
        return False
    # The estimate uses the previous *request*, not the measured future
    # landing time or the other robot's planned interception.
    from .g1_cycle_duel import project
    from .video_flight import DRAG

    prev = p.latest
    if not prev.get("shot") or not p.steps or "requested" not in prev:
        return False
    request = np.asarray(prev["requested"])
    if request[2] < 3.0:
        return False
    projected = project(
        np.asarray(prev["predicted"])[None, :3], request[None, :], prev.get("decision_drag", DRAG)
    )[0]
    budget = min(0.65, projected[2] - (0.01 * j - prev["impact"]) - 0.13)
    if budget < 0.25:
        return False
    body = p.body if p.frame is not None else p
    q, v = body.d.qpos, body.d.qvel
    if np.linalg.norm(v[:3]) > 0.35 or q[2] < 0.62 or np.linalg.norm(q[4:6]) > 0.16:
        return False
    if getattr(p, "cover_policy", None) is not None:
        decision = p.cover_policy.choose(p, projected, budget, p.cover_min)
        if decision is None:
            return False
        step, score = decision
        if j + step.ticks >= len(p.u):
            return False
        apply(p, step)
        prev["cover"].update(seconds=float(budget), estimated_gain=score)
        return True
    # Bias the recovery base toward the side the G1 is covering. Clipping
    # prevents an extreme out-of-court estimate causing an extended chase.
    home = np.array([np.copysign(3.56, q[0]), p.cover_lateral + 0.18 * np.clip(projected[1], -1.8, 1.8)])
    delta = (home - q[:2]) * p.cover_gain
    if p.frame is not None:
        delta = delta @ p.frame.R[:2, :2]
    current = p.stance + p.translation
    step = plan(current, current + delta, p.steps, budget)
    if step is None or j + step.ticks >= len(p.u):
        return False
    apply(p, step)
    prev["cover"].update(seconds=float(budget), target=home)
    return True


def configure(players, args):
    gain = getattr(args, "cover_gain", 0.0)
    lateral = getattr(args, "cover_lateral", -0.24)
    if not 0.0 <= gain <= 1.5 or not -1.5 <= lateral <= 1.5:
        raise ValueError("Invalid recovery step gain or lateral base")
    source = getattr(args, "cover_policy", None)
    threshold = getattr(args, "cover_min", 0.015)
    if gain and source or not 0.0 <= threshold <= 1.0:
        raise ValueError("Invalid off-ball policy or threshold")
    if (gain or source) and (
        not args.relative_starts or not args.position_sensor or not all(p.steps for p in players)
    ):
        raise ValueError("Off-ball footwork needs position measurements, relative starts and a step library")
    policy = None
    if source:
        from .g1_cycle_cover_fit import Student

        policy = Student(source)
    for p in players:
        p.cover_policy = policy
        p.cover_min = threshold
        p.cover_gain = gain
        p.cover_lateral = lateral
