"""Runtime follow-through and separately selectable lateral reversal assistance."""
from time import perf_counter

import mujoco
import numpy as np

from supermimic.badminton import native_duel
from supermimic.badminton.scene import HALF_WIDTH, PHYSICS_DT, SIDES


def face_risk(relative, velocity, normal):
    """Current linear estimate of the cork approaching either face of the racket."""
    z = float(relative @ normal)
    close = float(velocity @ normal)
    if abs(z) < 0.024 or abs(close) < 0.25 or z * close >= 0:
        return False
    eta = (abs(z) - 0.024) / abs(close)
    if eta > 0.052:
        return False
    future = relative + eta * velocity
    inline = future - (future @ normal) * normal
    return bool(np.linalg.norm(inline) < 0.147)


def install(mode):
    if mode not in ("follow", "inertia", "control"):
        raise ValueError(mode)
    base_match = native_duel.DuelCourt.match_class
    base_planner = native_duel.DuelPlanner
    drive = native_duel.DuelCourt.drive

    class RecoveryPlanner(base_planner):
        def start_turn(self, data, side, previous, rng):
            self.inertia_plan = None
            if not hasattr(self, "inertia_events"):
                self.inertia_events = []
            super().start_turn(data, side, previous, rng)
            if mode != "inertia" or not self.returning or self.court.jump_side is not None:
                return
            court = self.court
            root = court.pelves[side]
            lateral = float(court.goals[side, 1] - data.xpos[root, 1])
            v = court.walkers[side].angular - 2
            vy = float(data.qvel[v])
            eta = court.arrival_time - data.time
            if abs(lateral) < .55 or abs(vy) < .14 or lateral * vy >= 0 or eta < .32 or data.xmat[root, 8] < .95:
                return
            self.inertia_plan = dict(side=side, begin=float(data.time), direction=float(np.sign(lateral)))
            court.next_command = data.time
            court.walkers[side].next_update = data.time
            self.inertia_events.append(dict(
                side=SIDES[side], time_s=data.time-court.point_start_time,
                velocity_y_mps=vy, goal_error_y_m=lateral, remaining_s=eta,
            ))

    class FollowMatch(base_match):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.release_events = []
            self.guard_events = []
            self.retouch_events = []
            self.current_release = None
            self.guard_shadow = mujoco.MjData(self.model) if mode == "follow" else None
            self.guard_wall = 0.0
            self.next_forecast = -np.inf
            self.end_guard = -np.inf
            self.next_retract = -np.inf
            self.last_face_checks = 0

        def measure_face(self, side):
            d = self.data
            arm = self.court.planner.arms[side]
            relative = d.qpos[self.bq:self.bq+3] - d.site_xpos[arm.site]
            twist = np.empty(6)
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, arm.site, twist, 0)
            vball = d.qvel[self.bv:self.bv+3]
            v = vball - (twist[3:] + np.cross(twist[:3], relative))
            normal = d.site_xmat[arm.site].reshape(3, 3)[:, 2]
            return arm, relative, v, normal

        def projected_second(self, ctrl, side):
            """Integrate a bounded, held-command hypothesis from the measured state."""
            start = perf_counter()
            shadow = self.guard_shadow
            mujoco.mj_copyData(shadow, self.model, self.data)
            shadow.ctrl[:] = ctrl
            answer = None
            for tick in range(round(0.052 / PHYSICS_DT)):
                mujoco.mj_step(self.model, shadow)
                if shadow.sensordata[self.sensors[side]] > 0:
                    answer = (tick + 1) * PHYSICS_DT
                    break
                if shadow.sensordata[self.sensors[2:]].any():
                    break
            self.last_face_checks += 1
            self.guard_wall += perf_counter() - start
            return answer

        def guard(self, ctrl):
            if self.current_release is None or self.reason or self.court.jump_side is not None:
                return ctrl
            d = self.data
            side, released, index = self.current_release
            elapsed = d.time - released
            if elapsed > 0.095 or self.judge.receiver.item() == side or not self.judge.need_cross.item():
                return ctrl
            arm, relative, velocity, normal = self.measure_face(side)
            gap = float(np.linalg.norm(relative))
            if not .001 < gap < .43:
                return ctrl
            if d.time >= self.next_forecast - 1e-8 and d.time >= self.end_guard - 1e-8:
                self.next_forecast = d.time + .012
                analytic = face_risk(relative, velocity, normal)
                near_plane = abs(relative @ normal) <= .29
                hit = self.projected_second(ctrl, side) if near_plane else None
                if analytic or hit is not None:
                    self.end_guard = min(d.time + .073, released + .095)
                    self.next_retract = d.time
                    self.guard_events.append(dict(
                        side=SIDES[side], contact_index=index, time_s=d.time-self.start,
                        elapsed_s=elapsed, gap_m=gap, radial_m_s=float(relative @ velocity / gap),
                        normal_speed_m_s=float(velocity @ normal), face_normal=normal.tolist(),
                        analytical=analytic, predicted_touch_in_s=hit,
                    ))
            if d.time >= self.end_guard:
                return ctrl
            if d.time >= self.next_retract - 1e-8:
                jac = np.empty((3, self.model.nv))
                mujoco.mj_jacSite(self.model, d, jac, None, arm.site)
                j = jac[:, arm.v]
                desired = -0.10 * relative / gap
                dq = j.T @ np.linalg.solve(j @ j.T + .015 * np.eye(3), desired)
                self.retract = np.clip(d.qpos[arm.q] + arm.offset + np.clip(dq, -.35, .35),
                                       arm.low, arm.high)
                self.next_retract = d.time + .02
            result = ctrl.copy()
            weight = min(1.0, (self.end_guard - d.time) / .02)
            result[arm.a] = (1 - weight) * ctrl[arm.a] + weight * self.retract
            return result

        def step(self, ctrl):
            old_contact = self.last_contact
            super().step(self.guard(ctrl) if mode == "follow" else ctrl)
            if not self.strokes or self.strokes[-1].get("kind") == "service":
                return
            last = self.strokes[-1]
            d = self.data
            if old_contact and not self.last_contact and "outgoing_velocity" in last and (
                    self.current_release is None or self.current_release[2] != len(self.strokes)):
                side = SIDES.index(last["side"])
                arm, relative, v, normal = self.measure_face(side)
                self.current_release = side, d.time, len(self.strokes)
                self.next_forecast = self.end_guard = self.next_retract = -np.inf
                self.release_events.append(dict(
                    side=last["side"], time_s=d.time-self.start, touch_s=last["time"],
                    index=len(self.strokes), ball_xyz=d.qpos[self.bq:self.bq+3].tolist(),
                    racket_xyz=d.site_xpos[arm.site].tolist(), relative_v_m_s=v.tolist(),
                    normal=normal.tolist(), face_gap_m=float(np.linalg.norm(relative)),
                ))
            if self.reason and self.current_release is not None:
                side, released, index = self.current_release
                if len(self.strokes) == index and f"{SIDES[side]}/strings" in self.terminal_geoms:
                    self.retouch_events.append(dict(
                        side=SIDES[side], release_s=released-self.start, time_s=d.time-self.start,
                        after_release_s=d.time-released, shot=index,
                        xyz=d.qpos[self.bq:self.bq+3].tolist(),
                    ))

        def motion_report(self):
            rows = super().motion_report()
            rows.update(releases_live=self.release_events, same_face_retouch=self.retouch_events,
                        followthrough_checks=self.last_face_checks, guard_wall_s=self.guard_wall,
                        guard_events=self.guard_events, inertia_events=self.court.planner.inertia_events)
            return rows

    def momentum_drive(court, data, ctrl):
        plan = getattr(court.planner, "inertia_plan", None)
        if plan is None or court.jump_side is not None:
            return drive(court, data, ctrl)
        side = plan["side"]
        rest = plan["begin"] + .30 - data.time
        if court.active_receiver != side or rest <= 0 or data.xmat[court.pelves[side], 8] < .94:
            return drive(court, data, ctrl)
        v = court.walkers[side].angular - 2
        reverse = min(0., data.qvel[v] * plan["direction"])
        tilt = court.turning
        old = tilt.travel_angle, tilt.brake_before_turn
        goal = court.goals[side, 1]
        court.goals[side, 1] = np.clip(goal - plan["direction"] * np.clip(.29 * reverse, -.27, 0),
                                      -HALF_WIDTH+.12, HALF_WIDTH-.12)
        tilt.travel_angle, tilt.brake_before_turn = min(old[0], .30), min(old[1], .20)
        try:
            return drive(court, data, ctrl)
        finally:
            court.goals[side, 1] = goal
            tilt.travel_angle, tilt.brake_before_turn = old

    native_duel.DuelPlanner = RecoveryPlanner
    native_duel.DuelCourt.match_class = FollowMatch
    if mode == "inertia":
        native_duel.DuelCourt.drive = momentum_drive
