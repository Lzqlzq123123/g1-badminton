"""Choose an interception window from a shadow rollout of the native G1 gait."""

import mujoco
import numpy as np

from .court_turn import rotate, yaw_of
from .native_duel_receive import Reception
from .scene import HALF_LENGTH, HALF_WIDTH
from .stroke import STRIKE_Z


class ReachPreviewReception(Reception):
  def choose(self, planner, data, side):
    super().choose(planner, data, side)
    court = planner.court
    if (
      "incoming_service_contact_xyz" in planner.observation
      or not court.predict_intercept_pose
      or court.jump_side is not None
    ):
      return
    nominal = court.arrival_time - data.time
    if nominal < 0.30:
      return
    # The low-level preview keeps the observed upper-body command and the
    # actual walker memory. Only its pelvis trajectory is used for ranking.
    trial = planner.preview
    mujoco.mj_copyData(trial, planner.model, data)
    ball = mujoco.MjData(planner.shuttle)
    ball.qpos[:] = data.qpos[planner.bq : planner.bq + 7]
    ball.qvel[:] = data.qvel[planner.bv : planner.bv + 6]
    ctrl = data.ctrl.copy()
    pelvis = court.pelves[side]
    offset = planner._pelvis_offset(side)
    basis_yaw = court.heading[side]
    dt = planner.model.opt.timestep
    saved = [walker.snapshot() for walker in court.walkers]
    next_cmd, commands = court.next_command, court.commands.copy()
    # Include the exact originally selected time as a reference, then sample
    # every 20 ms for a few tenths of a second on either side of it.
    nominal_tick = round(nominal / dt)
    stride = round(0.02 / dt)
    targets = {nominal_tick + k * stride for k in range(-13, 15)}
    targets = sorted(t for t in targets if t * dt >= 0.14)
    options = []
    current = 0
    try:
      for stop in targets:
        while current < stop:
          court.drive(trial, ctrl)
          trial.ctrl[:] = ctrl
          due = min(court.next_command, *(w.next_update for w in court.walkers))
          count = min(stop - current, max(1, round((due - trial.time) / dt)))
          mujoco.mj_step(planner.model, trial, nstep=count)
          current += count
        mujoco.mj_step(planner.shuttle, ball, nstep=stop - (options[-1][0] if options else 0))
        p = ball.qpos[:3].copy()
        yaw = yaw_of(trial, pelvis) - basis_yaw
        expected = trial.xpos[pelvis, :2] + rotate(offset, yaw)
        h = STRIKE_Z + trial.xpos[pelvis, 2] - 0.74
        error = float(np.sqrt(np.sum((p[:2] - expected) ** 2) + 1.5 * (p[2] - h) ** 2))
        valid = (0.75 <= p[2] <= 1.82 and (2 * side - 1) * p[0] >= 0.45
                 and abs(p[1]) < HALF_WIDTH and trial.xmat[pelvis, 8] > 0.76)
        options.append((stop, error, p, valid))
    finally:
      for walker, state in zip(court.walkers, saved, strict=True):
        walker.restore(state)
      court.next_command = next_cmd
      court.commands[:] = commands
    original = next(o for o in options if o[0] == nominal_tick)
    available = [o for o in options if o[3]]
    if not available:
      return
    best = min(available, key=lambda o: o[1] + 0.18 * abs(o[0] - nominal_tick) * dt)
    accepted = original[1] > 0.36 and best[1] + 0.10 < original[1]
    self.decisions[-1]["reach_preview"] = dict(
      nominal_error_m=original[1], proposed_error_m=best[1],
      shift_s=(best[0] - nominal_tick) * dt, accepted=accepted
    )
    if accepted:
      when, _, point, _ = best
      planner.interception = point
      if court.turning is not None:
        offset = court.turning.intercept_offset(court, data, side, point, when * dt, offset)
      sign = 2 * side - 1
      goal = point[:2] - offset
      court.goals[side] = [sign * np.clip(sign * goal[0], 0.5, HALF_LENGTH - 0.2),
                          np.clip(goal[1], -HALF_WIDTH + 0.12, HALF_WIDTH - 0.12)]
      court.arrival_time = data.time + when * dt
