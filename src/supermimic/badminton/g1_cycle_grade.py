"""Grade runs, jumps and braking inside a continuous two-robot exchange."""

from __future__ import annotations

import numpy as np

from .g1_audit import jump, propulsion
from .g1_benchmark import jump_smash
from .g1_cycle_contacts import ContactAudit


class MotionLog:
    """Non-invasive 200 Hz readings. mj_step leaves the solved contact
    forces for its input state, so pair them with the pre-step sample."""

    def __init__(self, p):
        self.meter = ContactAudit(p.m, p.mot.foot_capsules)
        self.samples = []
        self.pending = None
        self.depth = 0.0
        self.self_depth = []
        self.worst = None

    def observe(self, p, k):
        if k % 10 == 0:
            self.pending = (k * p.dt, p.d.qpos.copy(), p.d.qvel.copy())
        elif k % 10 == 1 and self.pending is not None:
            load, gap, depth, pair = self.meter.measure(p.d)
            self.self_depth.append(depth)
            if depth > self.depth:
                self.depth = depth
                self.worst = dict(t=self.pending[0], parts=[p.m.geom(x).name for x in pair])
            self.samples.append((*self.pending, p.mot.sole_clearance(p.d), load, gap))
            self.pending = None

    def diagnostics(self, p):
        if not self.samples:
            return None
        t, q, v, sole, _, nonfoot = self.arrays()
        lo, hi = p.m.jnt_range[1:].T
        error = np.maximum(0.0, np.maximum(lo - q[:, 7:], q[:, 7:] - hi))
        j, k = np.unravel_index(error.argmax(), error.shape)
        return dict(
            hz=200,
            self_depth_m=self.depth,
            self_contact=self.worst,
            ground_depth_m=float(max(0.0, -sole.min())),
            nonfoot_m=float(nonfoot.max()),
            joint_excess_rad=float(error[j, k]),
            at_s=float(t[j]),
            joint=p.m.joint(int(k) + 1).name,
            peak_joint_speed=float(abs(v[:, 6:]).max()),
        )

    def arrays(self):
        return tuple(map(np.stack, zip(*self.samples, strict=True)))


def grade(players, info, trace):
    """Score observed returns only. The feed and missed decisions earn zero."""
    decisions = info["aim"]
    strokes = []
    if not info["hits"]:
        return strokes
    logs = [p.motion_log.arrays() for p in players]
    end_ball = trace["ball"][-1, :3]
    for j, hit in enumerate(info["hits"]):
        side = hit["side"]
        p = players[side]
        t, q, v, sole, load, depth = logs[side]
        entry = decisions[j] if j < len(decisions) else {}
        if entry.get("side") != side or not entry.get("shot"):
            strokes.append(
                dict(side=side, time=hit["time"], planned=False, complete=False, bilateral_cycle=False)
            )
            continue
        chosen = entry["shot"]
        doc = p.docs[p.names.index(chosen)]
        home = np.asarray(doc["finish_home"]) + entry.get("displacement", 0.0)
        if getattr(p, "frame", None) is not None:
            home = p.frame.global_position(np.r_[home, 0.0])[:2]
        air = jump(t, sole, hit["time"])
        push = propulsion(t, load, air)
        at = air["takeoff_s"] or hit["time"]
        start = min(len(t) - 1, max(0, t.searchsorted(entry.get("approach", entry["start"]) - 1.0e-7)))
        stop = min(len(t) - 1, t.searchsorted(at))
        peak = float(np.linalg.norm(v[start : max(start + 1, stop + 1), :2], axis=1).max())
        distance = float(np.linalg.norm(q[stop, :2] - q[start, :2]))
        upcoming = [
            e.get("approach", e["start"]) for e in decisions[j + 1 :] if e["side"] == side and e.get("shot")
        ]
        deadline = min(entry["free"] + 0.5, *upcoming) if upcoming else entry["free"] + 0.5
        final = max(start + 1, t.searchsorted(deadline - 1.0e-7))
        portion = slice(max(0, final - 20), final)
        support = load[portion].mean(0)
        speed = float(np.linalg.norm(v[portion, :3], axis=1).max())
        stable = bool(
            t[-1] >= deadline - 0.01
            and t[final - 1] > hit["time"]
            and support.min() > 20.0
            and speed < 0.45
            and q[portion, 2].min() > 0.59
            and np.linalg.norm(q[portion, 4:6], axis=1).max() < np.sin(0.185)
            and np.linalg.norm(q[final - 1, :2] - home) < 0.29
            and q[start:final, 2].min() > 0.33
            and np.linalg.norm(q[start:final, 4:6], axis=1).max() < np.sin(0.695)
            and depth[start:final].max() < 0.005
        )
        crossed = j < len(info["nets"])
        # A return intercepted by the opposing racket before falling is live.
        # The last one must land inside the other singles half.
        opposing = j + 1 < len(info["hits"]) and info["hits"][j + 1]["side"] != side
        legal = bool(
            crossed
            and (
                opposing
                or (
                    info["fault"] == "ground"
                    and 0.0 < (1.0 - 2.0 * side) * end_ball[0] <= 6.70
                    and abs(end_ball[1]) <= 2.59
                )
            )
        )
        smash = jump_smash(hit, air)
        landed = air["landing_s"] is not None and air["landing_s"] < deadline - 0.1
        complete = bool(legal and stable and peak >= 2.0 and distance >= 0.8 and smash and landed)
        strokes.append(
            dict(
                side=side,
                shot=chosen,
                time=hit["time"],
                planned=True,
                approach_m=distance,
                peak_mps=peak,
                root_at_launch=q[stop, :3].tolist(),
                root_at_hit=q[np.argmin(abs(t - hit["time"])), :3].tolist(),
                flight_s=air["flight_s"],
                low_foot_m=min(air["left_m"], air["right_m"]),
                push=push,
                impact_height=float(hit["point"][2]),
                exit_error=float(np.linalg.norm(hit["outgoing"] - entry["requested"])),
                stable=stable,
                speed_after=speed,
                support=support.tolist(),
                legal=legal,
                jump_smash=smash,
                complete=complete,
                bilateral_cycle=bool(complete and push["bilateral"]),
            )
        )
        if "attack_candidates" in entry:
            from .g1_cycle_attack import distance as advance

            strokes[-1]["advance_m"] = advance(side, q[start, 0], q[stop, 0])
    return strokes
