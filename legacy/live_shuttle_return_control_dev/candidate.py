"""Opt-in, live interception and ground swing recovery for native_duel.episode."""
from time import perf_counter

import mujoco
import numpy as np

from supermimic.badminton import native_duel
from supermimic.badminton.curved_net import curved_model, net_top
from supermimic.badminton.fullcourt import launch_velocity
from supermimic.badminton.scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT, SIDES
from supermimic.badminton.stroke import StrokePlanner, state_of

NativePlanner = native_duel.DuelPlanner
NativeDrive = native_duel.DuelCourt.drive


def contact_priority(info):
    info = np.asarray(info)
    return np.where(info[..., 0] == 0, 0, np.where(info[..., 6] > 1.58, 2, 1))


def rank_windows(points, eta, pelvis, velocity, offset):
    drift = np.clip(velocity, -1.5, 1.5) * np.minimum(eta[:, None], 0.24)
    delta = points[:, :2] - (pelvis + offset + drift)
    available = np.maximum(eta[:, None] - 0.13, 0) * [1.11, 0.75]
    unserved = np.maximum(np.abs(delta) - available - [0.21, 0.25], 0)
    return (unserved**2) @ [1.7, 2.5] + (delta**2) @ [0.06, 0.10] + (
        1.7 * (points[:, 2] - 1.18)**2 + 0.035 * eta
    )


class LiveReturnPlanner(NativePlanner):
    mode = "live"

    def start_turn(self, data, side, previous, rng):
        self.returning = bool(previous is not None and previous.get("kind") != "service")
        if self.mode == "early":
            self.strike_horizon = 0.23 if self.returning else 0.115
        super().start_turn(data, side, previous, rng)
        self.last_preview = -np.inf
        if not hasattr(self, "return_control_events"):
            self.return_control_events = []
        if self.mode in ("cover", "guarded"):
            self.cover_from_distribution(data, side)
        if self.returning and self.mode in ("pursuit", "cover", "guarded"):
            self.court.walkers[side].stride_input = (1, 0.015, 0.36)
        if self.returning and self.mode != "rescue":
            self.refresh_window(data, side)

    def cover_from_distribution(self, data, hitter):
        defender = 1 - hitter
        own = data.xpos[self.court.pelves[defender], :2]
        weights = self.actors[hitter, :, :len(native_duel.ZONES)]
        probability = native_duel.distribution(weights, self.observation_for(data, hitter))
        # The defender sees the public incoming intercept and positions.
        # The opponent's sampled action and tactical destination are not read.
        candidates = (1 - 2 * hitter) * native_duel.ZONES - self._pelvis_offset(defender)
        axes = np.linspace(-0.95, 0.95, 9)
        reachable = own + np.stack(np.meshgrid(axes, axes), axis=-1).reshape(-1, 2)
        residual = np.maximum(abs(reachable[:, None] - candidates[None]) - [0.64, 0.60], 0.0)
        risk = ((residual**2) @ [0.8, 1.3]) @ probability + 0.24 * np.sum((reachable - own)**2, axis=1)
        goal = reachable[risk.argmin()]
        original = self.court.goals[defender].copy()
        if self.mode == "guarded":
            if abs(goal[0] - original[0]) < 0.35 or np.linalg.norm(original - own) < 0.48:
                goal = original.copy()
            else:
                goal[1] = original[1]
        self.court.goals[defender] = goal
        self.return_control_events.append(dict(
            stage="cover", time_s=data.time - self.court.point_start_time,
            side=SIDES[defender], original_xy=original.tolist(), goal_xy=goal.tolist(),
            zone_prior=probability.tolist(),
        ))

    def ball_window(self, data, eta):
        self.free.qpos[:] = data.qpos[self.bq:self.bq + 7]
        self.free.qvel[:] = data.qvel[self.bv:self.bv + 6]
        mujoco.mj_forward(self.shuttle, self.free)
        last = 0
        points = []
        for horizon in eta:
            tick = round(horizon / PHYSICS_DT)
            mujoco.mj_step(self.shuttle, self.free, nstep=tick - last)
            points.append(self.free.qpos[:3].copy())
            last = tick
        return np.asarray(points)

    def goal_for(self, data, side, point, eta):
        offset = self._pelvis_offset(side)
        if self.court.turning is not None:
            offset = self.court.turning.intercept_offset(self.court, data, side, point, eta, offset)
        sign = 2 * side - 1
        goal = point[:2] - offset
        return np.array([sign * np.clip(sign * goal[0], 0.50, HALF_LENGTH - 0.20),
                         np.clip(goal[1], -HALF_WIDTH + 0.12, HALF_WIDTH - 0.12)])

    def refresh_window(self, data, side):
        nominal = self.court.arrival_time - data.time
        if nominal <= self.strike_horizon + 0.02:
            return
        eta = np.arange(0.15, min(1.65, nominal + 0.36), 0.02)
        if not len(eta):
            return
        points = self.ball_window(data, eta)
        depth = (2 * side - 1) * points[:, 0]
        valid = ((depth >= 0.48) & (depth < HALF_LENGTH - 0.06)
                 & (np.abs(points[:, 1]) < HALF_WIDTH)
                 & (points[:, 2] >= 0.65) & (points[:, 2] <= 1.95))
        if not valid.any():
            return
        points, eta = points[valid], eta[valid]
        pelvis = data.xpos[self.court.pelves[side], :2]
        v = self.court.walkers[side].angular - 3
        ranks = rank_windows(points, eta, pelvis, data.qvel[v:v + 2], self._pelvis_offset(side))
        ranks += 0.12 * abs(eta - nominal)
        if self.mode in ("pursuit", "cover", "guarded"):
            # Later, lower windows preserve room for the arm while the base can move.
            ranks += 0.63 * np.maximum(points[:, 2] - 1.42, 0) ** 2
        k = int(ranks.argmin())
        if self.mode == "preview":
            if data.time - self.last_preview < 0.21:
                return
            self.last_preview = data.time
            k = self.preview_window(data, side, points, eta, ranks)
        point, when = points[k], eta[k]
        self.interception = point
        self.court.goals[side] = self.goal_for(data, side, point, when)
        self.court.arrival_time = data.time + when
        self.return_control_events.append(dict(
            stage="intercept_refresh", time_s=data.time - self.court.point_start_time,
            side=SIDES[side], eta_s=float(when), previous_eta_s=float(nominal),
            xyz=point.tolist(), goal_xy=self.court.goals[side].tolist(),
        ))

    def preview_window(self, data, side, points, eta, ranks):
        """Compare actual feedback-gait rollouts at several physical ball windows."""
        ranked = np.argsort(ranks)
        shortlist = []
        for k in ranked:
            if all(abs(eta[k] - eta[j]) >= 0.10 for j in shortlist):
                shortlist.append(k)
            if len(shortlist) == 5:
                break
        court = self.court
        arm = self.arms[side]
        root = court.pelves[side]
        original = self.interception, court.goals[side].copy(), court.arrival_time
        best = (np.inf, shortlist[0])
        audits = []
        try:
            incoming0 = data.qvel[self.bv:self.bv + 3]
            for k in shortlist:
                when, xyz = float(eta[k]), points[k]
                self.interception = xyz
                court.goals[side] = self.goal_for(data, side, xyz, when)
                court.arrival_time = data.time + when
                controls = np.broadcast_to(data.ctrl, (round(when / PHYSICS_DT), self.model.nu)).copy()
                self.preview_drive(data, controls)
                pred = self.preview
                # IK errors are evaluated in the shadow floating-base frame.
                normal = self.outgoing(side, xyz) - incoming0 * np.exp(-1.25 * when)
                normal /= np.linalg.norm(normal)
                arm.inverse(pred, xyz, normal, data.qpos[arm.q])
                sweet_error = np.linalg.norm(arm.scratch.site_xpos[arm.site] - xyz)
                face = arm.scratch.site_xmat[arm.site].reshape(3, 3)[:, 2]
                face_error = 1 - abs(face @ normal)
                posture = max(0.0, 0.94 - pred.xmat[root, 8])
                score = 9 * sweet_error**2 + 0.35 * face_error + 6 * posture + 0.18 * ranks[k]
                audits.append(dict(eta_s=when, xyz=xyz.tolist(), sweet_error_m=float(sweet_error),
                                   face_error=float(face_error), ground_score=float(score)))
                if pred.xmat[root, 8] > 0.75 and score < best[0]:
                    best = (score, k)
        finally:
            self.interception, court.goals[side], court.arrival_time = original
        self.return_control_events.append(dict(
            stage="physical_reach_preview", time_s=data.time - court.point_start_time,
            side=SIDES[side], tested=audits, selected_eta_s=float(eta[best[1]]),
        ))
        return best[1]

    def basis(self, data, side, point, normal, speed):
        if self.mode != "early" or not self.returning:
            return super().basis(data, side, point, normal, speed)
        self.contact_xyz = point.copy()
        ticks = round(np.clip(self.strike_eta, 0.045, 0.25) / PHYSICS_DT)
        controls = np.broadcast_to(data.ctrl, (ticks, self.model.nu)).copy()
        self.preview_drive(data, controls)
        return StrokePlanner.basis(self, self.preview, side, point, normal, speed)

    def legal_projection(self, data, side, basis, params, flight):
        controls = self.controls(side, basis, params[None], flight)
        states, signals = self.pool.rollout(
            self.model, self.work, state_of(self.model, data), controls,
            initial_warmstart=data.qacc_warmstart,
        )
        state, signal = states[0], signals[0]
        faces = signal[:, self.contact[side]] > 0
        any_touch = signal[:, self.any_contact] > 0
        if not faces.any() or (any_touch & ~faces).any():
            return False
        sign = 1 - 2 * side
        z = self.free
        z.qpos[:] = state[-1, 1 + self.bq:1 + self.bq + 7]
        v = 1 + self.model.nq + self.bv
        z.qvel[:] = state[-1, v:v + 6]
        mujoco.mj_forward(self.shuttle, z)
        previous = z.qpos[:3].copy()
        cleared = False
        for _ in range(130):
            mujoco.mj_step(self.shuttle, z, nstep=20)
            point = z.qpos[:3].copy()
            if sign * previous[0] <= 0 < sign * point[0]:
                net = previous + (point - previous) * (-previous[0] / (point[0] - previous[0]))
                cleared = bool(abs(net[1]) < HALF_WIDTH
                               and net[2] > net_top(net[1], curved_model(self.model)) + 0.013)
            if point[2] <= 0.013:
                return bool(cleared and 0 < sign * point[0] < HALF_LENGTH and abs(point[1]) < HALF_WIDTH)
            if sign * point[0] > HALF_LENGTH + 0.2 or abs(point[1]) > HALF_WIDTH + 0.2:
                return False
            previous = point
        return False

    def repair_contact(self, data, side, basis, flight, params, info, loss, prior):
        base = super().repair_contact(data, side, basis, flight, params, info, loss, prior)
        if not self.returning or self.court.jump_side is not None or contact_priority(base[2]) >= 2:
            return base
        # match.play_match supplies flight separately. For non-nominal strike lengths,
        # control generation must recover the exact duration associated with the basis.
        begin = perf_counter()
        root = self.court.pelves[side]
        lead = self.court.walkers[side].angular - 3
        hint = self.arms[side].hint.copy()
        saved = self.interception.copy(), self.court.goals[side].copy(), self.court.arrival_time
        eta = np.unique(np.clip(flight + np.array([-.050, .045, .095, .145, .195, .255, .315]), .045, .38))
        points = self.ball_window(data, eta)
        order = np.argsort(rank_windows(points, eta, data.xpos[root, :2], data.qvel[lead:lead + 2],
                                       self._pelvis_offset(side)))
        if self.mode in ("pursuit", "cover", "preview", "early", "guarded"):
            order = order[:4]
        attempts = []
        best = None
        try:
            for k in order:
                when, point = float(eta[k]), points[k]
                if not ((2 * side - 1) * point[0] > 0.45 and 0.55 < point[2] < 1.95
                        and abs(point[1]) < HALF_WIDTH):
                    continue
                self.interception = point
                self.court.goals[side] = self.goal_for(data, side, point, when)
                self.court.arrival_time = data.time + when
                _, actual, incoming, normal, speed, _ = self.prepare_at_time(data, side, when, hint)
                ticks = round(when / PHYSICS_DT)
                self.preview_drive(data, np.broadcast_to(data.ctrl, (ticks, self.model.nu)).copy())
                options = [(normal, min(speed, 7.5), "tactical")]
                if self.mode in ("cover", "lift", "preview", "early"):
                    # A compact lift into the same tactical zone uses a face normal
                    # derived from the live incoming velocity and a higher clearance arc.
                    target = np.r_[self.destination, 0.06]
                    target[0] += (1 - 2 * side) * 0.65
                    duration = float(np.clip(0.77 + 0.055 * np.linalg.norm(target[:2] - actual[:2]), 0.95, 1.35))
                    outgoing = launch_velocity(self.shuttle, actual, target, duration)
                    delta = outgoing - incoming
                    # launch_velocity uses a separate shuttle data instance.
                    lift_normal = delta / np.linalg.norm(delta)
                    lift_speed = np.dot(incoming, lift_normal) + np.linalg.norm(delta) / 1.63
                    options.append((lift_normal, float(np.clip(lift_speed, 2.2, 10.5)), "lift"))
                for face, drive_speed, family in options:
                    alt = StrokePlanner.basis(self, self.preview, side, actual, face, drive_speed)
                    alt_params, alt_info, alt_loss = self.choose(data, side, alt, when, prior=prior)
                    legal = bool(contact_priority(alt_info) >= 2
                                 and self.legal_projection(data, side, alt, alt_params, when))
                    attempts.append(dict(eta_s=when, xyz=actual.tolist(), model=family,
                                         contact=bool(alt_info[0]), predicted_net_m=float(alt_info[6]),
                                         legal_projection=legal))
                    if legal:
                        best = alt, alt_params, alt_info, alt_loss, when
                        break
                if best is not None:
                    break
        finally:
            if best is None:
                self.interception, self.court.goals[side], self.court.arrival_time = saved
                self.arms[side].hint = hint
        self.return_control_events.append(dict(
            stage="swing_rescue", time_s=data.time - self.court.point_start_time,
            side=SIDES[side], original_eta_s=flight, original_contact=bool(base[2][0]),
            attempts=attempts, accepted=best is not None, wall_s=perf_counter() - begin,
        ))
        if best is None:
            return base
        alt, alt_params, alt_info, alt_loss, when = best
        self.rescue_schedule = (alt, when)
        return alt, alt_params, alt_info, alt_loss

    def controls(self, side, basis, params, time_to_hit):
        chosen = getattr(self, "rescue_schedule", None)
        if chosen is not None and basis is chosen[0]:
            self.rescue_schedule = None
            time_to_hit = chosen[1]
        return super().controls(side, basis, params, time_to_hit)


def install(mode):
    if mode not in ("live", "rescue", "pursuit", "cover", "lift", "preview", "early", "guarded"):
        raise ValueError(mode)
    LiveReturnPlanner.mode = mode
    native_duel.DuelPlanner = LiveReturnPlanner
    observer = native_duel.DuelCourt.match_class
    native_duel.DuelCourt.drive = NativeDrive
    if mode in ("pursuit", "cover", "guarded"):
        native_drive = NativeDrive

        def pursuit_drive(court, data, ctrl):
            side = court.active_receiver
            planner = court.planner
            if (side is None or not getattr(planner, "returning", False)
                    or court.jump_side is not None):
                return native_drive(court, data, ctrl)
            old_speed = court.speed_limits[side]
            old_brake = court.turning.brake_before_turn
            up = data.xmat[court.pelves[side], 8]
            remaining = court.arrival_time - data.time
            if up > 0.98 and remaining > 0.21:
                court.speed_limits[side] = max(old_speed, 1.28)
                court.turning.brake_before_turn = min(old_brake, 0.27)
            try:
                return native_drive(court, data, ctrl)
            finally:
                court.speed_limits[side] = old_speed
                court.turning.brake_before_turn = old_brake

        native_duel.DuelCourt.drive = pursuit_drive

    class LiveMatch(observer):
        def prepare(self, ctrl, steps):
            p = self.court.planner
            if (mode == "rescue" or not p.returning or self.court.jump_side is not None
                    or steps <= 200 or steps >= round(1.7 / PHYSICS_DT)):
                return super().prepare(ctrl, steps)
            side = self.judge.receiver.item()
            while not self.reason and self.judge.receiver.item() == side:
                eta = self.court.arrival_time - self.data.time
                remaining = round((eta - p.strike_horizon) / PHYSICS_DT)
                if remaining <= 0:
                    break
                super().prepare(ctrl, min(remaining, 160))
                if self.reason or self.judge.receiver.item() != side:
                    break
                p.refresh_window(self.data, side)
                ctrl = p.prepare(self.data, side, p.arms[side].hint)[-1]

        def motion_report(self):
            report = super().motion_report()
            report["return_control_events"] = getattr(self.court.planner, "return_control_events", [])
            return report

    native_duel.DuelCourt.match_class = LiveMatch
