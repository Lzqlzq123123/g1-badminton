"""Predict the incoming shuttle and optimise a short, motor-driven stroke."""

from dataclasses import replace

import mujoco
import numpy as np
from mujoco import rollout
from scipy.optimize import least_squares

from .athletes import (
  DIRECTIONS,
  FAMILIES,
  SHOT_TARGETS,
  classify_contact,
  classify_height,
)
from .scene import HALF_LENGTH, NET_HEIGHT, PHYSICS_DT, SIDES, shuttle_spec

FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS
STRIKE_X = 2.05
STRIKE_Z = 1.26
FOREHAND_Y = 0.46
ARM = (
  "shoulder_pitch",
  "shoulder_roll",
  "shoulder_yaw",
  "elbow",
  "wrist_roll",
  "wrist_pitch",
  "wrist_yaw",
)


def receiving_lanes(from_y):
  # Straight retains the hitter's lateral lane. Cross swaps the two reachable
  # wings of this local exchange; targets are in the receiving racket frame.
  inner, outer = 0.255, 0.525
  same = np.clip(from_y, inner, outer)
  return np.array([same, (inner + outer) / 2, inner + outer - same])


def state_of(model, data):
  state = np.empty(mujoco.mj_stateSize(model, FULL))
  mujoco.mj_getState(model, data, state, FULL)
  return state


class RacketArm:
  def __init__(self, court, side):
    self.model = m = court.model
    self.scratch = mujoco.MjData(m)
    self.site = m.site(f"{side}/sweet_spot").id
    hand = court.hands[SIDES.index(side)]
    self.handed = 1 if hand == "right" else -1
    self.joint_mirror = np.array(
      [1, self.handed, self.handed, 1, self.handed, 1, self.handed]
    )
    joints = [m.joint(f"{side}/{hand}_{j}_joint").id for j in ARM]
    self.q, self.v = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    self.a = np.array([m.actuator(f"{side}/{hand}_{j}_joint").id for j in ARM])
    self.low, self.high = m.jnt_range[joints].T
    self.offset = court.ready[self.a] - m.key_qpos[0, self.q]
    self.lead = -m.actuator_biasprm[self.a, 2] / m.actuator_gainprm[self.a, 0]
    self.jac = np.empty((6, m.nv))

  def inverse(self, data, point, normal, hint=None):
    d, m = self.scratch, self.model
    d.qpos[:] = data.qpos
    reference = np.clip(
      data.qpos[self.q] if hint is None else hint, self.low + 1e-6, self.high - 1e-6
    )
    base = m.key_qpos[0, self.q]
    best = None
    for face_sign in (-1, 1):
      for start in (
        reference,
        base,
        np.array([-0.55, -0.6, 0.4, 1.0, 0.4, 0.4, 0.0]) * self.joint_mirror,
      ):

        def residual(q, face_sign=face_sign):
          d.qpos[self.q] = q
          mujoco.mj_kinematics(m, d)
          face = face_sign * d.site_xmat[self.site].reshape(3, 3)[:, 2]
          return np.r_[
            d.site_xpos[self.site] - point,
            0.34 * (face - normal),
            0.012 * (q - reference),
          ]

        def jacobian(q, face_sign=face_sign):
          residual(q)
          mujoco.mj_comPos(m, d)
          mujoco.mj_jacSite(m, d, self.jac[:3], self.jac[3:], self.site)
          face = face_sign * d.site_xmat[self.site].reshape(3, 3)[:, 2]
          return np.vstack(
            (
              self.jac[:3, self.v],
              0.34 * np.cross(self.jac[3:, self.v].T, face).T,
              0.012 * np.eye(7),
            )
          )

        fit = least_squares(
          residual,
          np.clip(start, self.low + 1e-6, self.high - 1e-6),
          jac=jacobian,
          bounds=(self.low, self.high),
          max_nfev=45,
          ftol=1e-6,
          gtol=1e-6,
        )
        score = np.dot(fit.fun, fit.fun)
        if best is None or score < best[0]:
          twist = fit.jac[:6]
          best = (
            score,
            fit.x.copy(),
            twist.T @ np.linalg.inv(twist @ twist.T + 0.00035 * np.eye(6)),
          )
        if best[0] < 0.00022:
          break
      if best[0] < 0.00022:
        break
    d.qpos[self.q] = best[1]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_jacSite(m, d, self.jac[:3], self.jac[3:], self.site)
    pos = self.jac[:3, self.v]
    self.linear_inverse = pos.T @ np.linalg.inv(pos @ pos.T + 0.001 * np.eye(3))
    return best[1], best[2]


class StrokePlanner:
  def __init__(self, court, workers=8, stroke_model=None, profiles=None):
    self.profiles = profiles
    self.intent = None
    self.stroke_model = stroke_model
    self.candidates = 0
    self.balance_offset = np.zeros(court.model.nu)
    self.court = court
    self.model = m = court.model
    spec = shuttle_spec()
    spec.option.timestep = m.opt.timestep
    spec.option.density = m.opt.density
    spec.option.integrator = m.opt.integrator
    self.shuttle = spec.compile()
    self.free = mujoco.MjData(self.shuttle)
    self.ball_joint = m.joint("shuttle/root")
    self.bq = self.ball_joint.qposadr[0]
    self.bv = self.ball_joint.dofadr[0]
    self.arms = [RacketArm(court, s) for s in SIDES]
    self.support_motors = []
    for side, hand in zip(SIDES, court.hands, strict=True):
      off = "right" if hand == "left" else "left"
      names = [
        f"{off}_shoulder_pitch",
        *[
          f"{leg}_{j}"
          for leg in ("left", "right")
          for j in ("hip_pitch", "knee", "ankle_pitch")
        ],
      ]
      self.support_motors.append(
        [m.actuator(f"{side}/{name}_joint").id for name in names]
      )
    self.work = [mujoco.MjData(m) for _ in range(workers)]
    self.flight_work = [mujoco.MjData(self.shuttle) for _ in range(workers)]
    self.pool = rollout.Rollout(nthread=workers)
    self.sweet = [m.sensor(s + "_sweet_position").adr[0] for s in SIDES]
    self.contact = [m.sensor(s + "_contact").adr[0] for s in SIDES]
    self.any_contact = m.sensor("any_contact").adr[0]
    self.free_steps = round(1.35 / PHYSICS_DT)
    self.strike_horizon = 0.115
    self.max_stroke_speed = 6.0
    self.rng = np.random.default_rng(37211)

  def lanes(self, source_y):
    if self.court.exchange == "sustained":
      return np.array([FOREHAND_Y + 0.055, FOREHAND_Y, FOREHAND_Y - 0.055])
    return receiving_lanes(source_y)

  def target_distance(self, side):
    return STRIKE_X

  def receiver_y(self, side):
    sign = (1 - 2 * side) * self.arms[1 - side].handed
    offset = self.intent.lateral_offset if self.intent else 0.0
    return sign * (FOREHAND_Y - offset)

  def contact_lateral(self, data, side, point):
    return (1 - 2 * side) * self.arms[side].handed * point[1]

  def choose_intent(self, data, side, point, lateral, speed, history, rng):
    return self.profiles[side].decide(
      lateral,
      point[2],
      speed,
      history,
      rng,
      rear_court=abs(point[0]) >= HALF_LENGTH * 2 / 3,
    )

  def start_turn(self, data, side, previous, rng):
    self.balance_offset.fill(0)
    if self.profiles is None:
      self.intent = None
      return
    _, point, velocity = self.intercept(data, side)
    lateral = self.contact_lateral(data, side, point)
    speed, height = abs(velocity[0]), point[2]
    history = None
    is_service = previous is not None and previous.get("kind") == "service"
    if (
      previous is not None and not is_service and self.predicted_net_height is not None
    ):
      # Estimate the opposing shot solely from its measured post-impact flight.
      # The opponent's selected intent is private, including when it mishits.
      error = ((SHOT_TARGETS[:, 0] - self.predicted_net_height) / 0.15) ** 2 + (
        (SHOT_TARGETS[:, 1] - speed) / 0.45
      ) ** 2
      family = FAMILIES[int(np.argmin(error))]
      center_sign = (2 * side - 1) * self.arms[side].handed
      choices = self.lanes(center_sign * previous["position"][1])
      received_y = center_sign * point[1]
      direction = (
        "middle"
        if np.ptp(choices) < 0.05
        else DIRECTIONS[int(np.argmin(np.abs(choices - received_y)))]
      )
      history = (family, direction)
    self.observation = dict(
      contact_class=classify_contact(lateral, height),
      height_bin=classify_height(height),
      incoming_family=history[0] if history else None,
      incoming_line=history[1] if history else None,
      intercept_height=float(height),
      intercept_lateral=float(lateral),
      incoming_speed=float(speed),
      predicted_net_height=self.predicted_net_height,
    )
    if is_service:
      # The known serve is outside the seven rally-shot classes in the fitted
      # history table. Preserve its measured impact for first-return telemetry.
      self.observation["incoming_is_service"] = True
      self.observation["incoming_service_contact_xyz"] = list(previous["position"])
      self.observation["incoming_service_outgoing_velocity"] = list(
        previous["outgoing_velocity"]
      )
    chosen = self.choose_intent(data, side, point, lateral, speed, history, rng)
    receiver_sign = (1 - 2 * side) * self.arms[1 - side].handed
    target = self.lanes(receiver_sign * point[1])[DIRECTIONS.index(chosen.direction)]
    self.intent = replace(chosen, lateral_offset=float(FOREHAND_Y - target))

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    self.pool.close()

  def intercept(self, data, side):
    d, m = self.free, self.shuttle
    d.qpos[:] = data.qpos[self.bq : self.bq + 7]
    d.qvel[:] = data.qvel[self.bv : self.bv + 6]
    sign = 1 - 2 * side
    self.predicted_net_height = None
    for t in range(0, 4400, 5):
      if self.predicted_net_height is None and sign * d.qpos[0] <= 0:
        self.predicted_net_height = float(d.qpos[2])
      if sign * d.qpos[0] <= -STRIKE_X or d.qpos[2] < 0.15:
        return t * PHYSICS_DT, d.qpos[:3].copy(), d.qvel[:3].copy()
      mujoco.mj_step(m, d, nstep=5)
    return 2.2, d.qpos[:3].copy(), d.qvel[:3].copy()

  def stance(self, side):
    ctrl = self.court.ready.copy()
    if self.intent:
      k = self.intent.knee_bias
      ctrl[self.support_motors[side]] += [
        self.intent.offhand_pitch,
        -k / 2,
        k,
        -k / 2,
        -k / 2,
        k,
        -k / 2,
      ]
    return ctrl

  def prepare(self, data, side, hint=None):
    flight, point, incoming = self.intercept(data, side)
    return self.arm_preparation(data, side, flight, point, incoming, hint)

  def prepare_at_time(self, data, side, seconds, hint):
    steps = max(1, round(seconds / PHYSICS_DT))
    self.free.qpos[:] = data.qpos[self.bq : self.bq + 7]
    self.free.qvel[:] = data.qvel[self.bv : self.bv + 6]
    mujoco.mj_step(self.shuttle, self.free, nstep=steps)
    return self.arm_preparation(
      data,
      side,
      steps * PHYSICS_DT,
      self.free.qpos[:3].copy(),
      self.free.qvel[:3].copy(),
      hint,
    )

  def outgoing(self, side, point):
    sign = 1 - 2 * side
    outgoing = np.array(
      [
        sign * 9.1,
        2.0 * (self.receiver_y(side) - point[1]),
        4.8 - 0.7 * (point[2] - STRIKE_Z),
      ]
    )
    if self.intent:
      outgoing[0] += sign * 0.65 * (self.intent.receive_speed - 3.7)
      outgoing[2] += 1.3 * (self.intent.crossing_height - 1.90)
    return outgoing

  def arm_preparation(self, data, side, flight, point, incoming, hint):
    diff = self.outgoing(side, point) - incoming
    normal = diff / np.linalg.norm(diff)
    speed = np.dot(incoming, normal) + np.linalg.norm(diff) / 1.63
    arm = self.arms[side]
    qhit, _ = arm.inverse(data, point, normal, hint)
    arm.hint = qhit
    backswing = self.intent.backswing if self.intent else 0.19
    posture = np.zeros(len(ARM))
    if self.intent:
      posture[0] = self.intent.shoulder_bias
      posture[3] = self.intent.elbow_bias
      speed *= self.intent.speed_gain
    qpre = np.clip(
      qhit + posture - np.clip(arm.linear_inverse @ (backswing * normal), -0.65, 0.65),
      arm.low,
      arm.high,
    )
    ctrl = self.stance(side)
    ctrl[arm.a] = qpre + arm.offset
    return (
      flight,
      point,
      incoming,
      normal,
      float(np.clip(speed, 2.2, self.max_stroke_speed)),
      ctrl,
    )

  def basis(self, data, side, point, normal, speed):
    arm = self.arms[side]
    sign = 1 - 2 * side
    q, inverse = arm.inverse(data, point, normal, arm.hint)
    lateral = np.array([0.0, sign * arm.handed, 0.0])
    vertical = np.array([0.0, 0.0, 1.0])
    forward = np.array([sign, 0.0, 0.0])
    if getattr(self.court, "turn_live", False) and self.court.turning.oriented(side):
      r = data.xmat[self.court.pelves[side]].reshape(3, 3)
      yaw = np.arctan2(r[1, 0], r[0, 0])
      forward = np.array([np.cos(yaw), np.sin(yaw), 0])
      lateral = arm.handed * np.array([-np.sin(yaw), np.cos(yaw), 0])
    axes = np.zeros((6, 5))
    axes[:3, :3] = np.stack((forward, lateral, vertical), axis=1)
    axes[3:, 3:] = 0.34 * np.stack(
      (
        lateral - normal * np.dot(normal, lateral),
        vertical - normal * np.dot(normal, vertical),
      ),
      axis=1,
    )
    return q + arm.offset, inverse @ axes, arm.linear_inverse @ (speed * normal)

  def controls(self, side, basis, params, time_to_hit):
    arm = self.arms[side]
    q, offsets, drive = basis
    length = max(1, round((time_to_hit + 0.045) / PHYSICS_DT))
    t = np.arange(length) * PHYSICS_DT - time_to_hit
    t = np.clip(t, -0.125, 0.052)
    qs = q + params[:, :5] @ offsets.T
    qv = (1 + params[:, 5:6]) * drive
    motors = qs[:, None] + (t[:, None] + arm.lead) * qv[:, None]
    if self.intent:
      motors[:, :, 3] += np.interp(t, [-0.13, -0.065, 0.0], self.intent.elbow_phase)
    ctrl = np.broadcast_to(
      self.stance(side) + self.balance_offset, (len(params), length, self.model.nu)
    ).copy()
    ctrl[:, :, arm.a] = np.clip(motors, arm.low - 0.12, arm.high + 0.12)
    return ctrl

  def predict(self, data, side, basis, params, time_to_hit):
    self.candidates += len(params)
    ctrl = self.controls(side, basis, params, time_to_hit)
    state, sensors = self.pool.rollout(
      self.model,
      self.work,
      state_of(self.model, data),
      ctrl,
      initial_warmstart=data.qacc_warmstart,
    )
    faces = sensors[:, :, self.contact[side]] > 0
    other = (sensors[:, :, self.any_contact] > 0) & ~faces
    starts = np.count_nonzero(faces[:, 1:] & ~faces[:, :-1], axis=1) + faces[
      :, 0
    ].astype(int)
    hits = (starts == 1) & ~other.any(axis=1)
    bq = state[:, -1, 1 + self.bq : 1 + self.bq + 7]
    bv = state[:, -1, 1 + self.model.nq + self.bv : 1 + self.model.nq + self.bv + 6]
    init = np.column_stack((np.zeros(len(ctrl)), bq, bv))
    paths, _ = self.pool.rollout(
      self.shuttle, self.flight_work, init, nstep=self.free_steps
    )
    sign = 1 - 2 * side
    x = paths[:, :, 1] * sign
    y, z = paths[:, :, 2], paths[:, :, 3]
    net = (x >= 0).argmax(axis=1)
    target_x = self.target_distance(side)
    crossing = (x >= target_x).argmax(axis=1)
    row = np.arange(len(ctrl))
    got = (crossing > 0) & hits
    max_air = np.max(np.where(z > 0, x, -10), axis=1)
    reach = np.maximum(target_x - max_air, 0)
    yerr = sign * self.arms[side].handed * (y[row, crossing] - self.receiver_y(side))
    zerr = z[row, crossing] - (self.intent.receive_height if self.intent else STRIKE_Z)
    net_z = z[row, net]
    vx = sign * paths[row, crossing, 8]
    vz = paths[row, crossing, 10]
    k = self.sweet[side]
    distance = np.linalg.norm(
      sensors[:, :, k : k + 3] - state[:, :, 1 + self.bq : 1 + self.bq + 3], axis=2
    ).min(axis=1)
    miss = 2 * distance
    loss = np.where(
      got,
      yerr**2
      + zerr**2
      + 0.002 * (vx - 3.7) ** 2
      + 0.003 * (vz + 3.6) ** 2
      + 8 * np.maximum(NET_HEIGHT + 0.08 - net_z, 0) ** 2,
      7 + 2 * reach + np.maximum(0, NET_HEIGHT - net_z) + miss,
    )
    if self.intent:
      loss += (
        0.16 * (net_z - self.intent.crossing_height) ** 2
        + 0.015 * (vx - self.intent.receive_speed) ** 2
      )
    loss = np.where(hits, loss, 40 + 110 * distance)
    loss += 0.0004 * (params**2).sum(axis=1)
    return loss, np.column_stack((hits, got, yerr, zerr, vx, vz, net_z, max_air))

  def trajectory_residual(self, info):
    coords = info[..., 2:4]
    if not self.intent or self.court.exchange == "sustained":
      return coords
    return np.concatenate(
      (
        coords,
        0.40 * (info[..., 6:7] - self.intent.crossing_height),
        0.12 * (info[..., 4:5] - self.intent.receive_speed),
      ),
      axis=-1,
    )

  def acceptable(self, loss, flight):
    return (
      loss < 0.018
      and np.linalg.norm(flight[2:4]) < 0.07
      and flight[6] > NET_HEIGHT + 0.045
      and (
        not self.intent
        or self.court.exchange == "sustained"
        or (
          abs(flight[6] - self.intent.crossing_height) < 0.17
          and abs(flight[4] - self.intent.receive_speed) < 0.65
        )
      )
    )

  def target_updates(
    self, data, side, basis, time_to_hit, best, flight, sigma, offsets
  ):
    directions = np.vstack((np.eye(6), -np.eye(6)))
    displacements = np.vstack([directions * offset for offset in offsets])
    _, nearby = self.predict(data, side, basis, best + displacements, time_to_hit)
    updates = []
    for offset, group in zip(
      offsets, nearby.reshape(len(offsets), 12, -1), strict=True
    ):
      if np.all(group[:, 1]):
        errors = self.trajectory_residual(group)
        residual = self.trajectory_residual(flight)
        for dims in (2, 4) if errors.shape[1] == 4 else (2,):
          jac = (errors[:6, :dims] - errors[6:, :dims]).T / (2 * offset)
          delta = -np.linalg.pinv(jac, rcond=0.015) @ residual[:dims]
          delta = np.clip(delta, -2.5 * sigma, 2.5 * sigma)
          updates.extend(best + np.array([0.16, 0.4, 0.75, 1.0, 1.35])[:, None] * delta)
    return np.asarray(updates)

  def choose(self, data, side, basis, time_to_hit, prior=None, verbose=False):
    self.balance_offset = self.court.balance(data)
    center = np.zeros(6) if prior is None else np.asarray(prior).copy()
    sigma = np.array([0.07, 0.055, 0.06, 0.16, 0.20, 0.26])
    bound = np.array([0.20, 0.17, 0.19, 0.75, 0.72, 0.88])
    best_loss, best_info = np.inf, None
    best = center.copy()
    if prior is not None:
      probes = np.stack((np.clip(center, -bound, bound), np.zeros(6)))
      loss, info = self.predict(data, side, basis, probes, time_to_hit)
      i = int(np.argmin(loss))
      best_loss, best, best_info = loss[i], probes[i], info[i]
      # First refine the learned stroke locally. Contact is piecewise smooth;
      # verify every proposed update in the contact simulator before using it.
      for _ in range(4):
        if self.acceptable(best_loss, best_info):
          return best, best_info, float(best_loss)
        if not best_info[1] or np.linalg.norm(best_info[2:4]) > 2.5:
          break
        candidates = self.target_updates(
          data,
          side,
          basis,
          time_to_hit,
          best,
          best_info,
          sigma,
          (0.0003, 0.0015, 0.005),
        )
        if not len(candidates):
          break
        candidates = np.clip(candidates, -bound, bound)
        losses, estimates = self.predict(data, side, basis, candidates, time_to_hit)
        winner = int(np.argmin(losses))
        if losses[winner] >= best_loss - 1.0e-6:
          break
        best_loss, best, best_info = (
          losses[winner],
          candidates[winner],
          estimates[winner],
        )
      if self.acceptable(best_loss, best_info):
        return best, best_info, float(best_loss)
    for gen in range(10):
      n = 80 if gen < 4 else 56
      noise = self.rng.normal(size=(n, 6))
      samples = center + noise * sigma
      samples[n // 2 :] = best + noise[n // 2 :] * sigma * (0.35 if gen < 4 else 0.16)
      samples[0] = best
      if best_info is not None and best_info[1]:
        updates = self.target_updates(
          data, side, basis, time_to_hit, best, best_info, sigma, (0.0004, 0.002, 0.009)
        )
        if len(updates):
          samples = np.vstack((samples, updates))
      samples = np.clip(samples, -bound, bound)
      loss, info = self.predict(data, side, basis, samples, time_to_hit)
      ids = np.argsort(loss)
      if loss[ids[0]] < best_loss:
        best_loss, best, best_info = (
          loss[ids[0]],
          samples[ids[0]].copy(),
          info[ids[0]].copy(),
        )
      if verbose:
        print(
          "SEARCH",
          gen,
          round(best_loss, 3),
          best_info.round(2),
          np.sum(info[:, 0]),
          flush=True,
        )
      if self.acceptable(best_loss, best_info):
        break
      elite = samples[ids[:8]]
      center = 0.55 * best + 0.45 * elite.mean(axis=0)
      if best_info[0]:
        sigma = np.maximum(
          0.60 * sigma + 0.34 * elite.std(axis=0),
          [0.012, 0.012, 0.015, 0.03, 0.035, 0.04],
        )
    return best, best_info, float(best_loss)
