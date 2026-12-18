"""Test a candidate with a freely walking shadow opponent and a physical return."""

import copy

import mujoco
import numpy as np

from .footwork import G1Footwork
from .scene import HALF_WIDTH, NET_HEIGHT, PHYSICS_DT, SIDES
from .stroke import StrokePlanner, state_of


class ReturnLookahead:
  def __init__(self, court):
    self.court = copy.copy(court)
    for field in ("goals", "commands", "height"):
      setattr(self.court, field, getattr(court, field).copy())
    self.court.walkers = [G1Footwork(court.model, s) for s in SIDES]
    self.court.jump_side = None
    self.engine = StrokePlanner(self.court, workers=1)
    self.data = mujoco.MjData(court.model)
    self.preview = mujoco.MjData(court.model)
    self.perturb = np.vstack(
      (
        np.zeros((1, 6)),
        np.eye(6) * [0.035, 0.04, 0.035, 0.12, 0.13, 0.13],
        -np.eye(6) * [0.035, 0.04, 0.035, 0.12, 0.13, 0.13],
      )
    )

  def test(self, planner, data, side, basis, params, flight, info):
    if not info[9]:
      return (False, False)
    # The real defender does not know the holder's next random tactical
    # decision. Its proxy aims one neutral return from the predicted state.
    receiver = 1 - side
    world = self.court
    eng = self.engine
    d = self.data
    m = world.model
    world.goals[:] = planner.court.goals
    world.commands[:] = planner.court.commands
    world.height[:] = planner.court.height
    world.next_command = planner.court.next_command
    world.active_receiver = planner.court.active_receiver
    world.arrival_time = planner.court.arrival_time
    if hasattr(planner.court, "stride_opportunity"):
      world.stride_opportunity = planner.court.stride_opportunity
    for target, source in zip(world.walkers, planner.court.walkers, strict=True):
      target.restore(source.snapshot())
    mujoco.mj_copyData(d, m, data)
    sending = planner.controls(side, basis, params[None], flight)[0]
    # Integrate the same selected physical action and keep the defender gait
    # observation history up to date. The current live dataset is read only.
    scratch = np.empty(m.nu)
    for command in sending:
      world.drive(d, scratch)
      d.ctrl[:] = command
      mujoco.mj_step(m, d)
    eta = max(0.085, float(info[10]) - 0.045)
    target = info[11:14]
    world.goals[receiver] = target[:2] - planner._pelvis_offset(receiver)
    world.active_receiver = receiver
    world.arrival_time = d.time + eta
    desired = eng.prepare_at_time(d, receiver, eta, None)
    ctrl = desired[-1]
    ticks = max(0, round((eta - 0.115) / PHYSICS_DT))
    for _ in range(ticks):
      world.drive(d, ctrl)
      d.ctrl[:] = ctrl
      mujoco.mj_step(m, d)
    eta -= ticks * PHYSICS_DT
    arm = eng.arms[receiver]
    _, p, v, n, speed, _ = eng.prepare_at_time(d, receiver, eta, arm.hint)
    next_basis = eng.basis(d, receiver, p, n, speed)
    sign = 1 - 2 * receiver
    f = np.r_[
      sign * p[1] * arm.handed,
      p[2],
      sign * v[0],
      sign * v[1] * arm.handed,
      v[2],
      d.qpos[arm.q] * arm.joint_mirror,
    ]
    prior = planner.stroke_model.base.predict(f)
    probes = np.row_stack((prior + self.perturb, np.zeros(6)))
    controls = eng.controls(receiver, next_basis, probes, eta)
    mujoco.mj_copyData(self.preview, m, d)
    for k, command in enumerate(controls[0]):
      world.drive(self.preview, command)
      self.preview.ctrl[:] = command
      mujoco.mj_step(m, self.preview)
      for w in world.walkers:
        controls[:, k, w.actuators] = command[w.actuators]
    state, signal = eng.pool.rollout(
      m, eng.work, state_of(m, d), controls, initial_warmstart=d.qacc_warmstart
    )
    face = signal[:, :, eng.contact[receiver]] > 0
    good = face.any(1) & ~((signal[:, :, eng.any_contact] > 0) & ~face).any(1)
    if not good.any():
      return (False, False)
    last = state[good, -1]
    bq = eng.bq
    bv = eng.bv
    free = np.column_stack(
      (
        np.zeros(len(last)),
        last[:, 1 + bq : 8 + bq],
        last[:, 1 + m.nq + bv : 7 + m.nq + bv],
      )
    )
    paths, _ = eng.pool.rollout(
      eng.shuttle, eng.flight_work, free, nstep=round(1.15 / PHYSICS_DT)
    )
    px = sign * paths[:, :, 1]
    j = (px > 0).argmax(1)
    i = np.arange(len(paths))
    over = (
      (j > 0)
      & (paths[i, j, 3] > NET_HEIGHT + 0.022)
      & (np.abs(paths[i, j, 2]) < HALF_WIDTH)
    )
    return (True, bool(over.any()))

  def close(self):
    self.engine.__exit__()
