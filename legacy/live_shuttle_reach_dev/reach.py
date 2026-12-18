"""Opt-in reach-aware native interception and verified defensive return."""
from dataclasses import replace
from time import perf_counter

import mujoco
import numpy as np

from supermimic.badminton import native_duel
from supermimic.badminton.fullcourt import launch_velocity
from supermimic.badminton.scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT, SIDES
from supermimic.badminton.stroke import StrokePlanner


def select_projection(rows):
    admissible = [i for i, r in enumerate(rows) if r["up"] >= 0.90 and
                  r["miss"] + 0.035 < rows[0]["miss"] and r["score"] + 0.025 < rows[0]["score"]]
    return min(admissible, key=lambda i: rows[i]["score"]) if admissible else 0


def reachable_targets(side, destination):
    sign = 1 - 2 * side
    depth = sign * destination[0]
    return np.array([[sign * np.clip(depth + .55, 1.45, 5.75), destination[1] * .80],
                     [sign * np.clip(depth * .74 + .55, 1.45, 5.20), destination[1] * .53]])


def install(mode):
    if mode not in ("reach", "block", "lane", "ready", "shape", "withdraw"):
        raise ValueError(mode)
    older = native_duel.DuelPlanner
    match = native_duel.DuelCourt.match_class
    drive = native_duel.DuelCourt.drive

    class ReachPlanner(older):
        def start_turn(self, data, side, previous, rng):
            self.reach_last = -np.inf
            self.last_reach = None
            self.wide = False
            self.cover_stop = None
            if not hasattr(self, "reach_events"):
                self.reach_events = []
            super().start_turn(data, side, previous, rng)

        def shadow_pose(self, data, side, point, eta, goal):
            court = self.court
            m, shadow = self.model, self.preview
            walkers = court.walkers
            saved = [w.snapshot() for w in walkers]
            cmd, due = court.commands.copy(), court.next_command
            goal0, t0, intercept0 = court.goals[side].copy(), court.arrival_time, self.interception
            mujoco.mj_copyData(shadow, m, data)
            control = data.ctrl.copy()
            court.goals[side], court.arrival_time, self.interception = goal, data.time + eta, point
            try:
                remaining = max(1, round(eta / PHYSICS_DT))
                while remaining:
                    court.drive(shadow, control)
                    shadow.ctrl[:] = control
                    next_update = min(court.next_command, *(w.next_update for w in walkers))
                    n = min(remaining, max(1, round((next_update - shadow.time) / PHYSICS_DT)))
                    mujoco.mj_step(m, shadow, nstep=n)
                    remaining -= n
            finally:
                for w, saved_w in zip(walkers, saved, strict=True):
                    w.restore(saved_w)
                court.commands[:], court.next_command = cmd, due
                court.goals[side], court.arrival_time, self.interception = goal0, t0, intercept0
            return shadow

        def projection(self, data, side, point, eta, goal):
            shadow = self.shadow_pose(data, side, point, eta, goal)
            root = self.court.pelves[side]
            arm = self.arms[side]
            up = float(shadow.xmat[root, 8])
            incoming = data.qvel[self.bv:self.bv + 3] * np.exp(-1.15 * eta)
            normal = self.outgoing(side, point) - incoming
            normal /= max(1e-8, np.linalg.norm(normal))
            target, _ = arm.inverse(shadow, point, normal, data.qpos[arm.q])
            miss = float(np.linalg.norm(arm.scratch.site_xpos[arm.site] - point))
            face = arm.scratch.site_xmat[arm.site].reshape(3, 3)[:, 2]
            head = 1 - abs(float(face @ normal))
            max_wrist_delta = float(np.max(abs(target[4:] - data.qpos[arm.q[4:]])))
            wrist = max(0.0, max_wrist_delta - 4.5 * eta)
            drift = float(abs(shadow.xpos[root, 1] - goal[1]))
            score = miss + 0.15 * head + 0.045 * drift + 0.08 * wrist + 1.7 * max(0, 0.94 - up)
            return dict(up=up, miss=miss, score=score, eta_s=float(eta), xyz=point.tolist(),
                        shadow_pelvis=shadow.xpos[root].tolist(), goal_xy=goal.tolist(),
                        lateral_gap_m=drift, wrist_angle_change_rad=max_wrist_delta)

        def refresh_window(self, data, side):
            if mode in ("block", "shape"):
                return super().refresh_window(data, side)
            if self.last_reach is None:
                super().refresh_window(data, side)
            if data.time - self.reach_last < 0.27:
                return
            nominal = self.court.arrival_time - data.time
            if not 0.29 <= nominal <= 1.45 or self.court.jump_side is not None:
                return
            pelvis = data.xpos[self.court.pelves[side], :2]
            self.wide = abs(self.court.goals[side, 1] - pelvis[1]) >= 0.65
            if not self.wide and abs(self.interception[2] - 1.18) < 0.24:
                return
            self.reach_last = data.time
            self.last_reach = nominal
            times = np.unique(np.clip(nominal + np.array([-.19, -.10, 0, .105, .21]), 0.24, 1.55))
            projected = self.ball_window(data, times)
            base = self.projection(data, side, self.interception, nominal, self.court.goals[side].copy())
            rows = [base]
            for eta, point in zip(times, projected, strict=True):
                own_depth = (2 * side - 1) * point[0]
                if not (0.47 <= own_depth <= HALF_LENGTH - 0.10
                        and abs(point[1]) <= HALF_WIDTH and 0.68 <= point[2] <= 1.92):
                    continue
                goal = self.goal_for(data, side, point, eta)
                if abs(eta - nominal) < 0.015:
                    # Place the free base closer to the cross-body line when
                    # the measured shoulder and wrist have limited extension.
                    lateral_trim = np.clip(point[1] - pelvis[1], -0.22, 0.22)
                    goal[1] = np.clip(goal[1] + lateral_trim, -HALF_WIDTH + .15, HALF_WIDTH - .15)
                rows.append(self.projection(data, side, point, eta, goal))
            k = select_projection(rows)
            if k:
                change = rows[k]
                self.interception = np.asarray(change["xyz"])
                self.court.goals[side] = change["goal_xy"]
                self.court.arrival_time = data.time + change["eta_s"]
            self.reach_events.append(dict(
                stage="window", time_s=data.time - self.court.point_start_time,
                side=SIDES[side], selected=k, projections=rows,
            ))

        def repair_contact(self, data, side, basis, flight, params, info, loss, prior):
            original = super().repair_contact(data, side, basis, flight, params, info, loss, prior)
            if not self.returning or self.court.jump_side is not None:
                return original
            base, residual, outcome, error = original
            chosen = getattr(self, "rescue_schedule", None)
            if chosen is not None and chosen[0] is base:
                return original  # Prior rescue already passed the full physical gate.
            if outcome[0] and outcome[6] >= 1.58 and self.legal_projection(data, side, base, residual, flight):
                return original
            begin = perf_counter()
            hint = self.arms[side].hint.copy()
            saved = self.interception, self.court.goals[side].copy(), self.court.arrival_time
            times = np.unique(np.clip(flight + np.array([-.045, 0, .060, .115]), .045, .28))
            forecasts = self.ball_window(data, times)
            steps = []
            best = None
            try:
                for k in np.argsort(abs(times - flight)):
                    eta, point = float(times[k]), forecasts[k]
                    if not ((2 * side - 1) * point[0] > 0.43 and abs(point[1]) <= HALF_WIDTH
                            and 0.52 <= point[2] <= 1.98):
                        continue
                    _, actual, incoming, _, _, _ = self.prepare_at_time(data, side, eta, hint)
                    horizon = np.linalg.norm(actual[:2] - data.xpos[self.court.pelves[side], :2])
                    if horizon > 0.92 + eta * 1.4:
                        continue
                    goal = self.goal_for(data, side, actual, eta)
                    self.interception, self.court.goals[side], self.court.arrival_time = actual, goal, data.time + eta
                    shadow = self.shadow_pose(data, side, actual, eta, goal)
                    targets = reachable_targets(side, self.destination)
                    if mode == "shape":
                        sign = 1 - 2 * side
                        other_y = data.xpos[self.court.pelves[1 - side], 1]
                        straight_y = np.clip(.76 * actual[1] - .22 * other_y, -1.45, 1.45)
                        targets = np.vstack((targets, [sign * 3.10, straight_y],
                                             [sign * 4.25, straight_y]))
                    for rank, xy in enumerate(targets):
                        arc = np.clip(0.86 + 0.075 * np.linalg.norm(xy - actual[:2]) + 0.10 * rank, 1.10, 1.55)
                        outgoing = launch_velocity(self.shuttle, actual, np.r_[xy, 0.055], arc)
                        delta = outgoing - incoming
                        normal = delta / np.linalg.norm(delta)
                        speed = np.clip(incoming @ normal + np.linalg.norm(delta) / 1.63, 2.2, 10.5)
                        alt = StrokePlanner.basis(self, shadow, side, actual, normal, speed)
                        wrist = self.arms[side]
                        pose_gap = float(np.linalg.norm(wrist.scratch.site_xpos[wrist.site] - actual))
                        if pose_gap > .30:
                            steps.append(dict(eta_s=eta, xyz=actual.tolist(), landing_intent=xy.tolist(),
                                              pose_gap_m=pose_gap, rejected="wrist_ik_gap"))
                            continue
                        if mode == "shape":
                            aim_state = self.destination, self.target_x, self.intent
                            self.destination = xy
                            self.target_x = max(.85, abs(xy[0]) - .68)
                            if self.intent is not None:
                                self.intent = replace(self.intent, receive_height=0.94,
                                                      crossing_height=1.80)
                        try:
                            trial, trial_out, trial_loss = self.choose(data, side, alt, eta, prior=prior)
                            valid = bool(trial_out[0] and self.legal_projection(data, side, alt, trial, eta))
                        finally:
                            if mode == "shape":
                                self.destination, self.target_x, self.intent = aim_state
                        steps.append(dict(eta_s=eta, xyz=actual.tolist(), landing_intent=xy.tolist(),
                                          pose_gap_m=pose_gap, pred_contact=bool(trial_out[0]),
                                          pred_net_height_m=float(trial_out[6]), strict_valid=valid))
                        if valid:
                            best = alt, trial, trial_out, trial_loss, eta
                            break
                    if best is not None:
                        break
            finally:
                if best is None:
                    self.interception, self.court.goals[side], self.court.arrival_time = saved
                    self.arms[side].hint = hint
            self.reach_events.append(dict(
                stage="defensive_return", time_s=data.time - self.court.point_start_time,
                side=SIDES[side], base_contact=bool(outcome[0]), accepted=best is not None,
                candidates=steps, wall_s=perf_counter() - begin,
            ))
            if best is None:
                return original
            self.rescue_schedule = (best[0], best[4])
            return best[:4]

    class ReachMatch(match):
        def step(self, ctrl):
            if mode == "withdraw":
                ctrl = self.separation_control(ctrl)
            super().step(ctrl)
            p, court = self.court.planner, self.court
            side = court.active_receiver
            if (mode == "ready" and not self.reason and side is not None
                    and not getattr(p, "returning", False) and p.cover_stop is None
                    and self.judge.receiver.item() == side
                    and 0.04 < court.arrival_time - self.data.time < .40):
                waiting = 1 - side
                p.cover_stop = float(self.data.xpos[court.pelves[waiting], 1])
                p.reach_events.append(dict(
                    stage="ready_brake", time_s=self.data.time - self.start,
                    side=SIDES[waiting], old_y=float(court.goals[waiting, 1]), stopped_y=p.cover_stop,
                ))

        def separation_control(self, ctrl):
            if len(self.strokes) < 4 or self.court.jump_side is not None:
                return ctrl
            last = self.strokes[-1]
            since = self.data.time - self.start - last["time"]
            if "outgoing_velocity" not in last or not 0 < since <= 0.095:
                return ctrl
            hitter = SIDES.index(last["side"])
            if self.judge.receiver.item() == hitter:
                return ctrl
            arm = self.court.planner.arms[hitter]
            ball = self.data.qpos[self.bq:self.bq + 3]
            shift = self.data.site_xpos[arm.site] - ball
            gap = np.linalg.norm(shift)
            if not 0.001 < gap < 0.42:
                return ctrl
            if len(self.strokes) != getattr(self, "withdraw_stroke", None):
                self.withdraw_stroke = len(self.strokes)
                self.withdraw_next = -np.inf
            if self.data.time + 1e-8 >= self.withdraw_next:
                jac = np.empty((3, self.model.nv))
                mujoco.mj_jacSite(self.model, self.data, jac, None, arm.site)
                j = jac[:, arm.v]
                direction = 0.10 * shift / gap
                dq = j.T @ np.linalg.solve(j @ j.T + .015 * np.eye(3), direction)
                self.withdraw_targets = np.clip(self.data.qpos[arm.q] + arm.offset +
                                                np.clip(dq, -.35, .35), arm.low, arm.high)
                self.withdraw_next = self.data.time + .02
                self.court.planner.reach_events.append(dict(
                    stage="withdraw_after_face_release", time_s=self.data.time - self.start,
                    side=SIDES[hitter], gap_m=float(gap), preceding_contact_s=last["time"],
                ))
            ctrl = ctrl.copy()
            ctrl[arm.a] = self.withdraw_targets
            return ctrl

        def motion_report(self):
            r = super().motion_report()
            r["reach_events"] = self.court.planner.reach_events
            return r

    def lateral_drive(court, data, ctrl):
        p = court.planner
        side = court.active_receiver
        if (mode == "ready" and side is not None and not getattr(p, "returning", False)
                and p.cover_stop is not None and court.jump_side is None
                and 0.04 < court.arrival_time - data.time < .40):
            other = 1 - side
            old_goal = court.goals[other].copy()
            court.goals[other, 1] = p.cover_stop
            try:
                return drive(court, data, ctrl)
            finally:
                court.goals[other] = old_goal
        if (side is None or not getattr(p, "wide", False) or court.jump_side is not None
                or court.arrival_time - data.time <= .25 or data.xmat[court.pelves[side], 8] < .965):
            return drive(court, data, ctrl)
        turning = court.turning
        old = turning.travel_angle, turning.brake_before_turn, turning.strike_angle
        turning.travel_angle, turning.brake_before_turn = min(.40, old[0]), min(.16, old[1])
        if mode == "ready":
            turning.strike_angle = min(.35, old[2])
        try:
            return drive(court, data, ctrl)
        finally:
            turning.travel_angle, turning.brake_before_turn, turning.strike_angle = old

    native_duel.DuelPlanner = ReachPlanner
    native_duel.DuelCourt.match_class = ReachMatch
    if mode in ("lane", "ready", "withdraw"):
        native_duel.DuelCourt.drive = lateral_drive
