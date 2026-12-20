"""Post-game attribution of contact, floor and joint limits at 200 Hz.

An attempt starts at the first committed footwork command and ends when
the same player begins another movement or 0.5 s after its nominal recovery,
whichever comes first. Idle intervals remain in the full-match audit.
"""

from __future__ import annotations

import numpy as np


def assess(players, decisions, hits):
    """Return one entry per decision, including a committed swing that missed."""
    result = [None] * len(decisions)
    for side, p in enumerate(players):
        ids = [i for i, d in enumerate(decisions) if d["side"] == side and d.get("shot")]
        if not ids or not p.motion_log.samples:
            continue
        t, q, _, sole, _, _ = p.motion_log.arrays()
        depth = np.asarray(p.motion_log.self_depth)
        if (depth.shape != t.shape or len(t) == 0 or not np.isfinite(depth).all()
                or np.any(np.diff(t) <= 0.)):
            raise ValueError("Misaligned self contacts")
        lo, hi = p.m.jnt_range[1:].T
        excess = np.maximum(0., np.maximum(lo - q[:, 7:], q[:, 7:] - hi))
        floor = np.maximum(0., -sole.min(1))
        starts = [decisions[i].get("approach", decisions[i]["start"]) for i in ids]
        for order, i in enumerate(ids):
            d = decisions[i]
            stop = d["free"] + .5
            if order + 1 < len(ids):
                stop = min(stop, starts[order + 1])
            a, b = np.searchsorted(t, np.array([starts[order], stop]) - 1.e-7)
            observed = i < len(hits) and hits[i]["side"] == side
            stamp = hits[i]["time"] if observed else d["impact"]
            if a >= b:
                # A player can commit to a future swing just before a fall.
                # There is no evidence for an as yet unexecuted approach.
                continue
            row, col = np.unravel_index(excess[a:b].argmax(), excess[a:b].shape)
            joint_t = a + row
            body_t = a + depth[a:b].argmax()
            floor_t = a + floor[a:b].argmax()
            joint, body, ground = excess[joint_t, col], depth[body_t], floor[floor_t]

            def delay(index, value):
                return float(t[index] - stamp) if value > 0. else None

            result[i] = dict(
                start_s=float(starts[order]), end_s=float(min(stop, t[-1] + .005)), samples=int(b-a),
                observed=observed, impact_s=float(stamp), self_depth_m=float(body),
                joint_excess_rad=float(joint), ground_depth_m=float(ground),
                joint=p.m.joint(int(col) + 1).name if joint else None,
                relative_s=dict(joint=delay(joint_t, joint), body=delay(body_t, body),
                                ground=delay(floor_t, ground)),
                within=bool(joint <= .10 and body <= .02 and ground <= .04),
            )
    return result

