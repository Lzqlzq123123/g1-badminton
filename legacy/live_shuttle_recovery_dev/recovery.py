"""Opt-in physical handover, public racket cues and conditional rollout work."""
from time import perf_counter

import mujoco
import numpy as np

from supermimic.badminton import native_duel
from supermimic.badminton.curved_net import curved_model, net_top
from supermimic.badminton.scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT, SIDES


def racket_hit_mask(faces, touches):
    starts = faces[:, 0].astype(int) + np.count_nonzero(faces[:, 1:] & ~faces[:, :-1], axis=1)
    return (starts == 1) & ~(touches & ~faces).any(axis=1)


class ConditionalFlight:
    """Skip downstream free-ball simulation for physically rejected swings."""

    def __init__(self, pool, planner):
        self.pool = pool
        self.planner = planner
        self.side = None
        self.active = None
        self.requested = 0
        self.executed = 0
        self.flight_wall = 0.0
        self.swing_wall = 0.0

    def close(self):
        self.pool.close()

    def rollout(self, model, data, initial, *args, **kwargs):
        if self.side is None:
            return self.pool.rollout(model, data, initial, *args, **kwargs)
        p = self.planner
        if model is p.model:
            start = perf_counter()
            states, signal = self.pool.rollout(model, data, initial, *args, **kwargs)
            self.swing_wall += perf_counter() - start
            self.active = racket_hit_mask(signal[:, :, p.contact[self.side]] > 0,
                                          signal[:, :, p.any_contact] > 0)
            return states, signal
        mask = self.active
        if model is not p.shuttle or mask is None or len(mask) != len(initial):
            return self.pool.rollout(model, data, initial, *args, **kwargs)
        self.active = None
        self.requested += len(mask)
        self.executed += int(mask.sum())
        start = perf_counter()
        if mask.all():
            result = self.pool.rollout(model, data, initial, *args, **kwargs)
        else:
            steps = kwargs["nstep"]
            if mask.any():
                flights, signals = self.pool.rollout(model, data, initial[mask], *args, **kwargs)
                paths = np.zeros((len(mask), steps, initial.shape[-1]), dtype=flights.dtype)
                sensors = np.zeros((len(mask), steps, model.nsensordata), dtype=signals.dtype)
                paths[mask], sensors[mask] = flights, signals
            else:
                paths = np.broadcast_to(0.0, (len(mask), steps, initial.shape[-1]))
                sensors = np.broadcast_to(0.0, (len(mask), steps, model.nsensordata))
            result = paths, sensors
        self.flight_wall += perf_counter() - start
        return result

    def report(self):
        return dict(flight_requested=self.requested, flight_executed=self.executed,
                    flight_wall_s=self.flight_wall, swing_wall_s=self.swing_wall)


def install(mode):
    if mode not in ("budget", "handoff", "recover", "cache", "recover_cache"):
        raise ValueError(mode)
    planner_cls = native_duel.DuelPlanner
    match_cls = native_duel.DuelCourt.match_class

    class RecoveryPlanner(planner_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.pool = ConditionalFlight(self.pool, self)
            self.cue_ball = mujoco.MjData(self.shuttle)
            self.phase_records = []
            self.threat_events = []
            self.reused_rollouts = 0
            self.memo = None

        def start_turn(self, data, side, previous, rng):
            super().start_turn(data, side, previous, rng)
            self.cue_anchor = self.court.goals[1 - side].copy()
            self.last_cue_s = -np.inf
            self.cue_active = False
            if self.returning:
                t = data.time - self.court.point_start_time
                self.phase_records.append(dict(
                    phase="turn_started", side=SIDES[side], time_s=t,
                    previous_touch_s=previous["time"], delay_s=t - previous["time"],
                    pelvis_xy=data.xpos[self.court.pelves[side], :2].tolist(),
                    goal_xy=self.court.goals[side].tolist(),
                    eta_s=self.court.arrival_time - data.time,
                ))

        def choose(self, data, side, basis, time_to_hit, prior=None, verbose=False):
            if mode in ("cache", "recover_cache"):
                self.memo = {}
            try:
                return super().choose(data, side, basis, time_to_hit, prior, verbose)
            finally:
                self.memo = None

        def predict(self, data, side, basis, params, time_to_hit):
            self.pool.side = side
            try:
                if self.memo is None:
                    return super().predict(data, side, basis, params, time_to_hit)
                keys = [row.tobytes() for row in params]
                unique = {}
                for i, key in enumerate(keys):
                    if key not in self.memo:
                        unique.setdefault(key, i)
                if unique:
                    cost, info = super().predict(data, side, basis,
                                                 params[list(unique.values())], time_to_hit)
                    self.memo.update(zip(unique, zip(cost, info, strict=True), strict=True))
                self.reused_rollouts += len(keys) - len(unique)
                chosen = [self.memo[key] for key in keys]
                return np.asarray([r[0] for r in chosen]), np.stack([r[1] for r in chosen])
            finally:
                self.pool.side = None
                self.pool.active = None

        def update_cue(self, data, striker):
            if data.time - self.last_cue_s < 0.04:
                return
            self.last_cue_s = data.time
            court, other = self.court, 1 - striker
            eta = court.arrival_time - data.time
            if not 0 < eta < 0.24 or court.jump_side is not None:
                return
            ball = data.qpos[self.bq:self.bq + 3]
            iv = data.qvel[self.bv:self.bv + 3]
            racket = self.arms[striker].site
            offset = ball - data.site_xpos[racket]
            gap = np.linalg.norm(offset)
            if not 0.06 < gap < 0.67:
                return
            twist = np.empty(6)
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_SITE,
                                     racket, twist, 0)
            normal = data.site_xmat[racket].reshape(3, 3)[:, 2]
            face_speed = np.dot(twist[3:], offset / gap)
            closure = -np.dot(iv - twist[3:], offset / gap)
            if face_speed < 0.30 or closure < 2.5 or abs(normal @ (iv - twist[3:])) < 1.5:
                return
            # A hypothetical reflection of the measured local racket face.
            # Neither the other player's plan nor future live states are read.
            velocity = iv - 1.55 * (normal @ (iv - twist[3:])) * normal
            sign = 1 - 2 * striker
            speed = np.linalg.norm(velocity)
            if sign * velocity[0] < 2.5 or speed < 1e-8:
                return
            velocity = velocity * min(1.0, 22 / speed)
            free = self.cue_ball
            free.qpos[:3] = ball + min(0.07, gap / closure) * iv
            mujoco.mju_quatZ2Vec(free.qpos[3:7], -velocity / np.linalg.norm(velocity))
            free.qvel[:] = np.r_[velocity, [0, 0, 0]]
            mujoco.mj_forward(self.shuttle, free)
            clear = False
            previous = free.qpos[:3].copy()
            target = None
            for _ in range(55):
                mujoco.mj_step(self.shuttle, free, nstep=40)
                p = free.qpos[:3].copy()
                if sign * previous[0] < 0 <= sign * p[0]:
                    net = previous + (p - previous) * (-previous[0] / (p[0] - previous[0]))
                    clear = bool(abs(net[1]) < HALF_WIDTH
                                 and net[2] > net_top(net[1], curved_model(self.model)) + 0.013)
                if clear and 0.75 < sign * p[0] < HALF_LENGTH - 0.30 and 0.75 < p[2] < 1.7:
                    target = p[:2] - self._pelvis_offset(other)
                if p[2] < 0.45 or abs(p[1]) > HALF_WIDTH + 0.15:
                    break
                previous = p
            if target is not None:
                delta = np.clip(target - self.cue_anchor, [-0.18, -0.35], [0.18, 0.35])
                court.goals[other] = self.cue_anchor + delta
                self.cue_active = True
                self.threat_events.append(dict(
                    time_s=data.time - court.point_start_time, waiting=SIDES[other],
                    ball_gap_m=float(gap), measured_racket_speed_m_s=float(np.linalg.norm(twist[3:])),
                    predicted_release_velocity=velocity.tolist(), target_xy=court.goals[other].tolist(),
                ))

    class RecoveryMatch(match_cls):
        def step(self, ctrl):
            p = self.court.planner
            if mode in ("recover", "recover_cache") and len(self.strokes) >= 2 and getattr(p, "returning", False):
                p.update_cue(self.data, self.judge.receiver.item())
            return super().step(ctrl)

        def run(self, controls):
            if mode in ("budget", "cache") or self.court.jump_side is not None:
                return super().run(controls)
            n = len(self.strokes)
            start_side = self.judge.receiver.item()
            p, court = self.court.planner, self.court
            observed = np.empty(self.model.nu)
            for control in controls:
                if self.reason:
                    break
                court.drive(self.data, observed)
                if p.cue_active and self.judge.receiver.item() == start_side:
                    control = control.copy()
                    axes = court.walkers[1 - start_side].actuators
                    control[axes] = observed[axes]
                self.step(control)
                if len(self.strokes) > n and len(self.strokes) >= 2 and self.strokes[-1].get("outgoing_velocity") is not None:
                    p.phase_records.append(dict(
                        phase="release_handover", time_s=self.data.time - self.start,
                        side=self.strokes[-1]["side"], touch_s=self.strokes[-1]["time"],
                    ))
                    break

        def motion_report(self):
            report = super().motion_report()
            p = self.court.planner
            report.update(handover=p.phase_records, public_cues=p.threat_events,
                          budget=dict(**p.pool.report(), reused_rollouts=p.reused_rollouts))
            return report

    native_duel.DuelPlanner = RecoveryPlanner
    native_duel.DuelCourt.match_class = RecoveryMatch
