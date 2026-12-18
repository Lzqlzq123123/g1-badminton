"""Measured landing replant and live interception policies scoped to this run."""

from dataclasses import replace

import mujoco
import numpy as np

from supermimic.badminton import native_duel
from supermimic.badminton.scene import HALF_LENGTH, HALF_WIDTH


def install_replant(prior, enabled, loading=False, net_facing=False):
  base = prior.Recovery

  class ReplantRecovery(base):
    def __init__(self, court, side, profile):
      super().__init__(court, side, profile)
      self.first_foot_load = [None, None]
      self.replant_since = None
      self.replant_peak_rad = 0.0
      self.replant_delta = np.zeros(12)
      self.jacobian = np.empty((3, court.model.nv))
      self.replant_time = None
      self.actual_side = side

    def observe(self, court, data):
      fresh = self.last_time != data.time
      super().observe(court, data)
      if not fresh or self.touchdown is None:
        return
      row = self.rows[-1]
      for foot, force in enumerate(row[5:7]):
        if force >= 1.0 and self.first_foot_load[foot] is None:
          self.first_foot_load[foot] = float(data.time)
      if not enabled or self.release is None or self.first_stable is not None:
        self.replant_delta *= 0.996
        return
      if self.replant_time is not None and data.time < self.replant_time + 0.005 - 1e-9:
        return
      self.replant_time = float(data.time)
      goal = np.zeros(12)
      elapsed = data.time - self.touchdown["time"]
      load = self.load_filtered
      foot = int(np.argmin(load))
      gap = row[7 + foot]
      if (
        0.105 <= elapsed <= 0.72
        and row[4] > 0.92
        and (-0.008 if loading else 0.004) < gap < 0.095
        and load[1 - foot] >= 45.0
      ):
        geoms = self.motor.jump.feet[foot]
        lowest = (
          data.geom_xpos[geoms, 2]
          - court.model.geom_size[geoms, 0]
          - (court.model.geom_size[geoms, 1] * np.abs(data.geom_xmat[geoms, 8]))
        )
        geom = int(geoms[lowest.argmin()])
        mujoco.mj_jacGeom(court.model, data, self.jacobian, None, geom)
        ids = slice(foot * 6, foot * 6 + 6)
        jac = self.jacobian[:, self.walk.dq[ids]]
        fraction = load[foot] / max(1.0, load.sum())
        seating = (
          0.018 * np.clip((0.40 - fraction) / 0.40, 0.0, 1.0) if loading else 0.0
        )
        correction = np.array([0.0, 0.0, -min(0.055, max(0.0, 1.25 * gap + seating))])
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.027**2 * np.eye(3), correction)
        goal[ids] = np.clip(delta, -0.27, 0.27)
        if self.replant_since is None:
          self.replant_since = float(data.time)
      self.replant_delta += 0.30 * (goal - self.replant_delta)
      self.replant_peak_rad = max(
        self.replant_peak_rad, float(np.max(abs(self.replant_delta)))
      )

    def apply(self, court, data, cmd):
      super().apply(court, data, cmd)
      if self.replant_since is None:
        return
      ids = self.walk.actuators[:12]
      cmd[ids] = np.clip(
        cmd[ids] + self.replant_delta, *court.model.actuator_ctrlrange[ids].T
      )

    def evidence(self, origin):
      before = super().evidence(origin)
      before.update(
        first_left_load_s=(
          None if self.first_foot_load[0] is None else self.first_foot_load[0] - origin
        ),
        first_right_load_s=(
          None if self.first_foot_load[1] is None else self.first_foot_load[1] - origin
        ),
        replant_onset_s=(
          None if self.replant_since is None else self.replant_since - origin
        ),
        replant_max_rad=self.replant_peak_rad,
      )
      return before

  prior.Recovery = ReplantRecovery
  old_drive = prior.TrialCourt.drive

  def drive(court, data, ctrl):
    recovery = court.recovery
    if (
      recovery is not None
      and data is court.recovery_data
      and recovery.first_stable is not None
      and court.active_receiver == recovery.actual_side
      and hasattr(recovery.profile, "quiet_s")
      and recovery.profile.quiet_s
      and recovery.touchdown is not None
    ):
      elapsed = data.time - recovery.touchdown["time"]
      if elapsed < recovery.profile.quiet_s:
        recovery.profile = replace(recovery.profile, quiet_s=max(0.0, elapsed))
    turning = court.turning
    held = getattr(court, "net_facing_recontact", None)
    if not net_facing or turning is None or held is None:
      return old_drive(court, data, ctrl)
    native_command = turning.command

    def face_net(active, sample, side):
      if side == held and active.active_receiver == side:
        return active.heading[side], 1.55
      return native_command(active, sample, side)

    turning.command = face_net
    try:
      return old_drive(court, data, ctrl)
    finally:
      del turning.command

  if enabled or net_facing:
    prior.TrialCourt.drive = drive


def install_continuation(
  enabled,
  high_tactics,
  forehand_lift=False,
  lane_cover=False,
  defensive_clear=False,
  repair_next=False,
  net_facing=False,
):
  base = native_duel.DuelPlanner

  class LivePlanner(base):
    def start_turn(self, data, side, previous, rng):
      court = self.court
      self.new_first_receive = bool(
        high_tactics and previous and previous.get("kind") == "service"
      )
      previous_air = previous and previous.get("jump_selection_mode") in {
        "live_air_option",
        "live_air_transfer",
      }
      self.returning_real_air = bool(enabled and previous_air)
      if previous_air:
        self.air_chain_side = 1 - side
      chain_side = getattr(self, "air_chain_side", None)
      self.continuation_phase = bool(enabled and chain_side is not None)
      court.duel_repair_face = self.continuation_phase
      court.net_facing_recontact = None
      super().start_turn(data, side, previous, rng)
      if (
        net_facing
        and self.continuation_phase
        and not self.returning_real_air
        and side == chain_side
      ):
        p = data.xpos[court.pelves[side], :2]
        delta = self.interception[:2] - p
        if (1 - 2 * side) * delta[0] < -0.12 and abs(delta[1]) < 0.55:
          court.net_facing_recontact = side
          self.turns[-1]["net_facing_retreat"] = True
      if enabled and previous and previous.get("kind") != "service":
        vz = data.qvel[self.bv + 2]
        high = self.opportunity(data, side) if vz > 4.5 else None
        if high is not None:
          defender = 1 - side
          direction = 2 * defender - 1
          cover_y = (
            float(np.clip(0.65 * high[2][1], -0.95, 0.95)) if lane_cover else 0.0
          )
          neutral = np.array([direction * 2.42, cover_y])
          court.goals[defender] = neutral
          if lane_cover and data.xmat[court.pelves[defender], 8] > 0.96:
            court.walkers[defender].stride_input = (1, 0.016, 0.36)
          self.turns[-1]["observed_high_ball_defensive_base"] = neutral.tolist()
      if self.continuation_phase:
        self.alternate_live_intercept(data, side)
        if lane_cover and data.xmat[court.pelves[side], 8] > 0.95:
          delta = court.goals[side] - data.xpos[court.pelves[side], :2]
          eta = court.arrival_time - data.time
          if eta > 0.25 and np.linalg.norm(delta) / eta > 1.2:
            court.walkers[side].stride_input = (1, 0.026, 0.48)
      if defensive_clear and self.returning_real_air and self.intent.family == "lift":
        remaining = court.arrival_time - data.time
        if 0.24 < remaining < 0.66:
          sign = 1 - 2 * side
          x, y = data.xpos[court.pelves[1 - side], :2]
          depth = np.clip(abs(x) + 0.40, 2.55, 3.25)
          target = np.array([sign * depth, np.clip(0.40 * y, -0.75, 0.75)])
          self.destination[:] = target
          self.tactical_destination[:] = target
          self.target_x = abs(target[0])
          self.launch_cache.clear()
          self.turns[-1]["observed_defensive_high_tactic"] = target.tolist()
      if self.new_first_receive:
        # Choose a neutral return lane as policy intent. Native IK and
        # the opposed racket collision still determine release and flight.
        sign = 1 - 2 * side
        x, y = data.xpos[court.pelves[1 - side], :2]
        if forehand_lift:
          opponent = court.jump_planners[1 - side]
          depth = np.clip(abs(x) - 0.30, 2.05, 3.00)
          lane = np.clip(y + 0.36 * opponent.frame[1], -1.6, 1.6)
        else:
          depth = np.clip(abs(x) + 0.15, 2.25, 3.45)
          lane = np.clip(0.55 * y, -1.4, 1.4)
        self.destination[:] = (sign * depth, lane)
        self.tactical_destination[:] = self.destination
        self.target_x = abs(self.destination[0])
        self.launch_cache.clear()

    def choose_intent(self, data, side, point, lateral, speed, history, rng):
      original = super().choose_intent(data, side, point, lateral, speed, history, rng)
      defensive_lift = self.returning_real_air and point[2] < 1.26
      if not defensive_lift and (not self.new_first_receive or point[2] > 1.53):
        return original
      return replace(
        original,
        family="lift",
        direction="middle",
        crossing_height=2.56,
        receive_height=1.38,
      )

    def repair_contact(self, data, side, basis, flight, params, info, loss, prior):
      result = super().repair_contact(
        data, side, basis, flight, params, info, loss, prior
      )
      if (
        not repair_next
        or not self.continuation_phase
        or side != self.air_chain_side
        or result[2][1]
      ):
        return result
      hint = self.arms[side].hint.copy()
      _, point, _, normal, speed, _ = self.prepare_at_time(data, side, flight, hint)
      best = result
      # Change only native actuator candidates for a measured contact state.
      # The same match integrator and legality judge decide whether it really lands.
      for lateral, vertical in (
        (0.0, 0.24),
        (0.0, -0.25),
        (0.30, 0.14),
        (-0.30, 0.14),
        (0.0, 0.48),
        (0.35, -0.22),
        (-0.35, -0.22),
      ):
        face = normal + [0.0, lateral, vertical]
        face /= np.linalg.norm(face)
        candidate = self.basis(data, side, point, face, speed)
        action, prediction, cost = self.choose(
          data, side, candidate, flight, prior=prior
        )
        legal = bool(prediction[1] and prediction[6] > 1.58)
        self.turns[-1].setdefault("next_face_trials", []).append(
          dict(
            lateral=lateral,
            vertical=vertical,
            physical_contact=bool(prediction[0]),
            legal_crossing=legal,
            native_cost=float(cost),
          )
        )
        if cost < best[3] or legal and not best[2][1]:
          best = candidate, action, prediction, cost
        if legal:
          break
      return best

    def alternate_live_intercept(self, data, side):
      court = self.court
      sign = 1 - 2 * side
      d = self.free
      d.qpos[:] = data.qpos[self.bq : self.bq + 7]
      d.qvel[:] = data.qvel[self.bv : self.bv + 6]
      mujoco.mj_forward(self.shuttle, d)
      w = court.walkers[side]
      pelvis = data.xpos[w.pelvis, :2]
      vel = data.qvel[w.angular - 3 : w.angular - 1]
      best = None
      for k in range(144):
        t = k * 0.008
        x = d.qpos[:3]
        if x[2] < 0.42:
          break
        if 0.135 < t and 0.68 < x[2] < 1.77 and -0.25 > sign * x[0]:
          nominal = self._pelvis_offset(side)
          offset = (
            nominal
            if court.net_facing_recontact == side
            else court.turning.intercept_offset(court, data, side, x, t, nominal)
          )
          goal = x[:2] - offset
          support_prediction = pelvis + min(t, 0.16) * vel
          distance = np.abs(goal - support_prediction)
          excess = np.maximum(distance - np.array([1.24, 0.99]) * max(t - 0.13, 0.0), 0)
          score = (
            3.0 * excess[0] ** 2
            + 2.7 * excess[1] ** 2
            + 0.34 * (x[2] - 1.13) ** 2
            - 0.14 * t
          )
          if best is None or score < best[0]:
            best = score, t, x.copy(), goal
        mujoco.mj_step(self.shuttle, d, nstep=16)
      if best is None:
        return
      score, t, self.interception, goal = best
      court.goals[side, 0] = -sign * np.clip(-sign * goal[0], 0.5, HALF_LENGTH - 0.2)
      court.goals[side, 1] = np.clip(goal[1], -HALF_WIDTH + 0.12, HALF_WIDTH - 0.12)
      court.arrival_time = data.time + t
      self.turns[-1]["continuation_intercept"] = dict(
        time_to_contact_s=t,
        point=self.interception.tolist(),
        goal_xy=court.goals[side].tolist(),
        predicted_residual_cost=float(score),
      )

  if enabled or high_tactics:
    native_duel.DuelPlanner = LivePlanner


def install_state_budget(prior):
  """Use the short candidate budget only for a supported reachable launch."""
  from supermimic.badminton import native_air_option

  base = native_air_option.AirOption

  class StateBudget(base):
    def play(self, planner, env, side, previous):
      court = planner.court
      count = len(self.events)
      if court.jump_side is not None or not previous:
        return super().play(planner, env, side, previous)
      motor = court.jump_planners[side]
      data = env.data
      load = prior.Soles(motor.jump).load(court.model, data)
      chance = planner.opportunity(data, side)
      before = court.jump_iterations
      chosen = before
      measured = None
      if chance is not None:
        _, eta, point = chance
        hip = data.xpos[motor.jump.pelvis]
        error = float(
          np.linalg.norm(point[:2] - hip[:2] - motor.frame[:2] * [0.24, 0.35])
        )
        upright = float(data.xmat[motor.jump.pelvis, 8])
        if (
          0.9 <= eta <= 1.0 and error <= 0.25 and upright >= 0.98 and load.max() >= 50.0
        ):
          chosen = min(2, before)
        measured = dict(
          window_s=eta,
          lateral_depth_residual_m=error,
          upright=upright,
          actual_foot_load_n=load.tolist(),
          rounds=chosen,
        )
      court.jump_iterations = chosen
      try:
        result = super().play(planner, env, side, previous)
      finally:
        court.jump_iterations = before
      if measured is not None and len(self.events) > count:
        self.events[-1]["state_budget"] = measured
      return result

  native_air_option.AirOption = StateBudget
