"""Physical two-G1 rally with opponent reachability scored along each trial flight."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.scripts.train_mobile_badminton import MobilePrior

from .athletes import PlayerStyle
from .curved_net import curved_model, net_top
from .footwork import KD, KP, WEIGHTS
from .fullcourt import launch_velocity
from .fullcourt_jump import JumpFullCourt, JumpMobileMatch
from .intent_rl import IntentPolicy
from .match import play_match
from .power_match import MobileLearnedSmash, RoleMatchPlanner, summarize
from .rally_value import RallyValue
from .recording import write_video
from .scene import HALF_LENGTH, HALF_WIDTH, NET_HEIGHT, PHYSICS_DT, SIDES
from .smash_rl import SCALE, StrikeActor
from .stroke import StrokePlanner


class FlightCapture:
  """Expose the existing free-shuttle forecast without a second simulator rollout."""

  def __init__(self, pool, shuttle):
    self.pool, self.shuttle = pool, shuttle
    self.path = None

  def rollout(self, model, *args, **kwargs):
    result = self.pool.rollout(model, *args, **kwargs)
    if model is self.shuttle:
      self.path = result[0][:, ::40, 1:4]
      self.outgoing_velocity = np.asarray(args[1])[:, 8:11].copy()
    return result

  def close(self):
    self.pool.close()


class ObservedRollouts:
  def __init__(self, pool):
    self.pool = pool
    self.last = None

  def rollout(self, *args, **kwargs):
    self.last = self.pool.rollout(*args, **kwargs)
    return self.last

  def close(self):
    self.pool.close()


class ReturnableSmash(MobileLearnedSmash):
  """Among legal airborne drives, favor a physically reachable defensive reply."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.pool = ObservedRollouts(self.pool)
    self.refine_release = False

  def rewards(self, parameters):
    base = super().rewards(parameters)
    states, sensors = self.pool.last
    side = 1 - self.side
    root = self.model.joint(SIDES[side] + "/floating_base_joint").qposadr[0]
    for index, (state, signal) in enumerate(zip(states, sensors, strict=True)):
      hits = np.flatnonzero(signal[:, self.touch] > 0)
      if not len(hits) or base[index] < 4.0:
        continue
      steps = np.arange(
        hits[-1] + round(0.08 / self.dt), len(state), round(0.01 / self.dt)
      )
      if not len(steps):
        continue
      xyz = state[steps, 1 + self.bq : 4 + self.bq]
      support = state[steps, 1 + root : 3 + root] + self.court.planner._pelvis_offset(
        side
      )
      seconds = (steps - hits[0]) * self.dt
      excess = np.maximum(
        np.abs(xyz[:, :2] - support)
        - np.maximum(seconds[:, None] - 0.12, 0) * [0.63, 0.48],
        0,
      )
      cost = 2.2 * (excess**2).sum(1) + 1.5 * (xyz[:, 2] - 1.08) ** 2
      valid = (
        (xyz[:, 0] * (1 - 2 * self.side) > 0.35)
        & (xyz[:, 2] > 0.66)
        & (xyz[:, 2] < 1.55)
        & (np.abs(xyz[:, 1]) < HALF_WIDTH)
      )
      if valid.any():
        base[index] += 2.4 * np.exp(-3.4 * cost[valid].min())
    return base

  def outcomes(self, parameters):
    self.rewards(parameters)
    states, signals = self.pool.last
    error = np.full((len(parameters), 4), 10.0)
    score = np.full(len(parameters), 100.0)
    other = 1 - self.side
    root = int(self.model.joint(SIDES[other] + "/floating_base_joint").qposadr[0])
    for i, (st, sig) in enumerate(zip(states, signals, strict=True)):
      hits = np.flatnonzero(sig[:, self.touch] > 0)
      if not len(hits):
        continue
      end = min(hits[-1] + 2, len(st) - 1)
      pv = 1 + self.model.nq + self.bv
      vel = st[end, pv : pv + 3] * self.frame
      pos = st[:, 1 + self.bq : 4 + self.bq] * self.frame
      net = np.flatnonzero(pos[end:, 0] > 0)
      if not len(net):
        continue
      k = end + net[0]
      p0, p1 = pos[k - 1 : k + 1]
      netxy = p0 + (p1 - p0) * (-p0[0] / max(p1[0] - p0[0], 1e-8))
      receiver = (
        st[k, 1 + root : 3 + root] + self.court.planner._pelvis_offset(other)
      ) * self.frame[:2]
      line = np.clip(
        (-p0[0] + pos[hits[0], 0]) / (-abs(receiver[0]) - abs(pos[hits[0], 0])), 0, 1
      )
      target_y = (1 - line) * pos[hits[0], 1] + line * receiver[1]
      error[i] = [
        3.2 * (netxy[2] - 1.62),
        0.65 * (netxy[1] - target_y),
        0.13 * (vel[0] - 16),
        0.23 * (vel[2] + 1.1),
      ]
      # Discrete tape/floor sensors take precedence over fitting the targets.
      tape = bool(
        sig[hits[0] : k + 1, self.model.sensor("net_contact").adr[0]].max() > 0
      )
      legal = (
        netxy[2] > net_top(netxy[1], curved_model(self.model)) + 0.022
        and abs(netxy[1]) < HALF_WIDTH
        and not tape
      )
      airborne = 0.0
      d = self.work[0]
      mujoco.mj_setState(
        self.model, d, st[hits[0]], mujoco.mjtState.mjSTATE_FULLPHYSICS
      )
      mujoco.mj_forward(self.model, d)
      if (
        not self.jump.feet_on_floor(d).any()
        and self.jump.sole_clearance(d).min() > 0.01
      ):
        airborne = 1.0
      score[i] = (
        error[i].dot(error[i])
        + 5 * (not legal)
        + 5 * (not airborne)
        + 5 * (vel[2] >= 0)
      )
    return error, score

  def correct_release(self, info):
    parameter = np.array(info["params"])
    eye = np.eye(len(parameter))
    base_error, base_score = self.outcomes(parameter[None])
    score = base_score[0]
    original = score
    for _ in range(5):
      eps = 0.05
      probes = parameter + np.vstack((eye, -eye)) * SCALE * eps
      trial_error, trial_score = self.outcomes(probes)
      jac = (trial_error[:7] - trial_error[7:]).T / (2 * eps)
      update = -np.linalg.solve(jac.T @ jac + 0.04 * np.eye(7), jac.T @ base_error[0])
      update = np.clip(update, -1.6, 1.6)
      directions = np.vstack(
        (
          np.array([0.22, 0.55, 1, 1.5])[:, None] * update,
          *[k * eye for k in (-0.33, 0.33)],
        )
      )
      extra = parameter + directions * SCALE
      more_error, more_score = self.outcomes(extra)
      candidates = np.vstack((probes, extra))
      errors = np.vstack((trial_error, more_error))
      scores = np.r_[trial_score, more_score]
      winner = int(scores.argmin())
      if scores[winner] >= score - 1e-5:
        break
      parameter, score, base_error = (
        candidates[winner],
        scores[winner],
        errors[winner : winner + 1],
      )
      if score < 4.8:
        controls = self.candidates(parameter[None])[0]
        projection = self.project(controls)
        if projection["accept"]:
          late_time = np.arange(len(controls), round(2.5 / self.dt)) * self.dt
          extension = self.jump.controls(self.court.ready, late_time)
          sequence = np.concatenate((controls, extension))
          states, signals = self.pool.rollout(
            self.model, self.work, self.initial, sequence
          )
          root = (
            1 + self.model.joint(SIDES[self.side] + "/floating_base_joint").qposadr[0]
          )
          stance = states[0, round(1.4 / self.dt) :: 20, root : root + 7]
          upright = np.min(1 - 2 * (stance[:, 4:6] ** 2).sum(1)) > np.cos(
            np.deg2rad(15)
          )
          floor = np.flatnonzero(
            signals[0, :, self.model.sensor("floor_contact").adr[0]] > 0
          )
          if not len(floor):
            continue
          floor_xy = states[0, floor[0], 1 + self.bq : 3 + self.bq] * self.frame[:2]
          inside = 0 < floor_xy[0] < HALF_LENGTH and abs(floor_xy[1]) <= HALF_WIDTH
          if not (upright and inside and np.min(stance[:, 2]) > 0.63):
            continue
          projection["predicted_upright_landing"] = True
          projection["predicted_floor_xy"] = floor_xy.tolist()
          return controls, dict(
            info,
            params=parameter.tolist(),
            projection=projection,
            accept_jump=True,
            numerical_release_refinement=True,
            original_error=float(original),
            refined_error=float(score),
          )
    return None

  def plan(self, data, rng, iterations, *, verify_stance_recovery=True):
    self.adapt_face_to_incoming = False
    ctrl, info = super().plan(
      data, rng, iterations, verify_stance_recovery=verify_stance_recovery
    )
    info["measured_incoming_face_retry"] = False
    if not info["accept_jump"] and self.refine_release:
      corrected = self.correct_release(info)
      if corrected is not None:
        return corrected
    if not info["accept_jump"]:
      self.adapt_face_to_incoming = True
      alternate, detail = super().plan(
        data, rng, iterations, verify_stance_recovery=verify_stance_recovery
      )
      detail["measured_incoming_face_retry"] = True
      detail["original_projection"] = info["projection"]
      ctrl, info = alternate, detail
    self.adapt_face_to_incoming = False
    return ctrl, info


class PlantMatch(JumpMobileMatch):
  def motion_report(self):
    result = super().motion_report()
    result["support_mode"] = (
      "HOMIE gait blended into physical double support when the intercept is within reach"
    )
    return result


class PlantCourt(JumpFullCourt):
  """Switch continuously between walking and a damped near-ball leg stance."""

  match_class = PlantMatch

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.support_k = np.array([640.0] * 12 + [245.0] * 3)
    self.support_d = np.array([24.0] * 12 + [10.5] * 3)

  def settle(self, data):
    for w in self.walkers:
      w.reset()
    self.height.fill(0.74)
    self.goals = data.xpos[self.pelves, :2].copy()
    self.next_command = data.time
    self.active_receiver = None
    for _ in range(round(0.50 / PHYSICS_DT)):
      self.drive(data, data.ctrl)
      mujoco.mj_step(self.model, data)
    self.goals = data.xpos[self.pelves, :2].copy()

  def drive(self, data, ctrl):
    super().drive(data, ctrl)
    for i, w in enumerate(self.walkers):
      if self.jump_side == i:
        continue
      # A nearby shot can be covered by the arm without starting a fresh
      # stride. The spring/damper works at the physics rate, through the
      # original actuator's force envelope and freely simulated support feet.
      delta = self.goals[i] - data.xpos[self.pelves[i], :2]
      speed = np.linalg.norm(data.qvel[w.angular - 3 : w.angular - 1])
      x = np.clip((0.49 - np.linalg.norm(delta)) / 0.30, 0, 1) * np.clip(
        (0.50 - speed) / 0.32, 0, 1
      )
      weight = x * x * (3 - 2 * x)
      if not weight:
        continue
      a = w.actuators
      measured = data.qpos[w.q[:15]]
      velocity = data.qvel[w.dq[:15]]
      torque = self.support_k * (self.ready[a] - measured) - self.support_d * velocity
      low, high = self.model.actuator_forcerange[a].T
      equivalent = measured + (np.clip(torque, low, high) + KD * velocity) / KP
      ctrl[a] = (1 - weight) * ctrl[a] + weight * equivalent


class ContinuationPlanner(RoleMatchPlanner):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.pool = FlightCapture(self.pool, self.shuttle)
    self.continuations = []
    self.lookahead = None
    self.defensive_lifts = False
    self.wide_repair = False
    self.high_family = False
    self.finalists = []

  def start_turn(self, data, side, previous, rng):
    self.high_family = False
    super().start_turn(data, side, previous, rng)
    self.finalists = []
    if previous is not None:
      print(
        f"stroke {len(self.decisions)} at {previous.get('time', 0):.3f}s", flush=True
      )
    other = 1 - side
    self.other_v = self.court.walkers[other].angular - 3
    remote = data.xpos[self.court.pelves[other], :2]
    self.support = remote + self._pelvis_offset(other)
    self.remote_velocity = data.qvel[self.other_v : self.other_v + 2].copy()
    self.fallback = False
    # Preserve the chosen line and selected region. Modulate how much of
    # the requested placement the recipient could cover during the flight.
    # There is no fixed world-space landing region or lead limit in this mode.
    if self.reach is None:
      displacement = self.tactical_destination - self.support
      travel = np.linalg.norm(displacement / np.array([0.94, 0.66]))
      available = 0.75 if self.intent.family in ("smash", "drive") else 1.05
      fraction = 1 / (1 + (travel / available) ** 2) ** 0.42
      self.destination = self.support + fraction * displacement
      self.target_x = abs(self.destination[0])
      self.max_stroke_speed = 7.8
    self.high_family = self.defensive_lifts and self.intent.family in ("lift", "clear")
    if self.high_family:
      # Aim the descending high point on the forward part of the receiver's stroke.
      # The following low intercept is also available if the receiver chooses a ground shot.
      self.destination[0] -= (1 - 2 * side) * 0.16
      self.target_x = abs(self.destination[0])
    self.continuations.append(
      dict(
        side=SIDES[side],
        family=self.intent.family,
        defensive_high_flight=self.high_family,
        line=self.intent.direction,
        chosen_zone=self.tactical_destination.tolist(),
        physical_request=self.destination.tolist(),
        receiver_measured_xy=remote.tolist(),
        positioning_policy="feasible flying shuttle interception",
      )
    )

  def play_jump_turn(self, env, side, previous, rng):
    if (
      self.defensive_lifts
      and previous
      and previous.get("intent", {}).get("family") in ("clear", "lift")
    ):
      chance = self.opportunity(env.data, side)
      self.continuations[-1]["defensive_return_observation"] = dict(
        previous_stroke_time_s=previous["time"],
        receiver_selected_family=self.intent.family,
        reachable_descending_high_point=chance is not None,
        predicted_contact_time_ahead_s=float(chance[1]) if chance else None,
        predicted_contact_xyz=chance[2].tolist() if chance else None,
      )
    return super().play_jump_turn(env, side, previous, rng)

  def outgoing(self, side, point):
    if not self.high_family:
      return super().outgoing(side, point)
    key = ("defensive", *np.round(point / 0.04).astype(int))
    if key not in self.launch_cache:
      span = np.linalg.norm(self.destination - point[:2])
      duration = np.clip(1.045 + 0.062 * (span - 4.1), 0.98, 1.35)
      if self.intent.family == "clear":
        duration += 0.035
      self.launch_cache[key] = launch_velocity(
        self.shuttle, point, np.r_[self.destination, 1.82], duration
      )
    return self.launch_cache[key]

  def basis(self, data, side, point, normal, speed):
    # A moving free pelvis changes the link origin between trigger and impact.
    self.contact_xyz = point.copy()
    vel = self.court.walkers[side].angular - 3
    qvel = data.qvel[vel : vel + 6]
    if np.linalg.norm(qvel[:2]) > 0.12 or np.linalg.norm(qvel[3:]) > 0.45:
      n = max(1, round(min(self.strike_eta, 0.145) / PHYSICS_DT))
      held = np.broadcast_to(data.ctrl, (n, self.model.nu)).copy()
      self.preview_drive(data, held)
      return StrokePlanner.basis(self, self.preview, side, point, normal, speed)
    return StrokePlanner.basis(self, data, side, point, normal, speed)

  def predict(self, data, side, basis, params, time_to_hit):
    base, info = super().predict(data, side, basis, params, time_to_hit)
    p = self.pool.path
    if self.high_family:
      original = info[:, 3].copy()
      info[:, 3] += self.intent.receive_height - 1.82
      base = np.where(info[:, 1] > 0, base - original**2 + info[:, 3] ** 2, base)
    sign = 1 - 2 * side
    time = 0.045 + np.arange(p.shape[1]) * 0.02
    center = data.xpos[self.court.pelves[1 - side], :2] + self._pelvis_offset(1 - side)
    drift = np.clip(data.qvel[self.other_v : self.other_v + 2], -1.0, 1.0) * 0.12
    delta = np.abs(p[:, :, :2] - (center + drift)[None, None, :])
    # Travel envelope omits a reaction/plant delay. The wrist can handle a
    # small residual at the end, with the sweet spot near torso height.
    stride = np.maximum(time - 0.20, 0)[:, None] * np.array([0.66, 0.53])
    excess = np.maximum(delta - stride[None], 0)
    target_z = self.intent.receive_height
    score = (
      4.5 * (excess**2).sum(axis=2)
      + 0.12 * (delta**2).sum(axis=2)
      + 2.5 * (p[:, :, 2] - target_z) ** 2
    )
    valid = (
      (p[:, :, 0] * sign > 0.45)
      & (p[:, :, 0] * sign < HALF_LENGTH - 0.12)
      & (np.abs(p[:, :, 1]) < HALF_WIDTH - 0.03)
      & (p[:, :, 2] > 0.78)
      & (p[:, :, 2] < 1.78)
    )
    score = np.where(valid, score, 20.0)
    t = score.argmin(axis=1)
    row = np.arange(len(p))
    best = score[row, t]
    # An opposing intercept can occur before/after the tactical destination.
    # Keep target-plane quality and net shape, then credit the best real window.
    legal = (info[:, 0] > 0) & (info[:, 6] > NET_HEIGHT + 0.025) & valid.any(1)
    net = (sign * p[:, :, 0] >= 0).argmax(1)
    legal &= (net > 0) & (np.abs(p[row, net, 1]) < HALF_WIDTH)
    if curved_model(self.model):
      legal &= info[:, 6] > net_top(p[row, net, 1], True) + 0.025
    high_error = np.zeros(len(p))
    if self.high_family:
      attacker = 1 - side
      jp = self.court.jump_planners[attacker]
      shoulder = data.xpos[self.court.pelves[attacker], :2] + jp.frame[:2] * [
        0.24,
        0.35,
      ]
      distance = np.linalg.norm(p[:, :, :2] - (shoulder + drift)[None, None], axis=2)
      descending = np.diff(p[:, :, 2], axis=1, prepend=p[:, :1, 2]) < -0.008
      eligible = (
        (time[None] > 0.835)
        & (p[:, :, 0] * sign > 0.45)
        & (p[:, :, 2] > 1.62)
        & (p[:, :, 2] < 2.02)
        & descending
      )
      high_cost = distance**2 + 1.7 * (p[:, :, 2] - 1.82) ** 2
      high_error = np.where(eligible, high_cost, 2.0).min(1)
    tactical_error = np.minimum(base, 3.0)
    loss = np.where(
      legal, 0.38 * tactical_error + 1.85 * best + 0.78 * high_error, base + 5.0
    )
    # Preserve the original info layout used by finite-difference optimization.
    return loss, np.column_stack(
      (info, best, legal, time[t], p[row, t], self.pool.outgoing_velocity)
    )

  def acceptable(self, loss, flight):
    return bool(
      len(flight) > 8
      and flight[9]
      and flight[8] < 0.095
      and np.linalg.norm(flight[2:4]) < 0.27
      and flight[6] > 1.62
      and loss < 0.19
    )

  def choose(self, data, side, basis, time_to_hit, prior=None, verbose=False):
    nominal = StrokePlanner.controls(self, side, basis, np.zeros((1, 6)), time_to_hit)[
      0
    ]
    self.preview_drive(data, nominal)
    self.schedules[(id(basis), len(nominal))] = (basis, nominal)
    self.balance_offset = self.court.balance(data)
    center = np.zeros(6) if prior is None else np.array(prior)
    bound = np.array([0.22, 0.18, 0.20, 0.73, 0.78, 0.89])
    sigma = np.array([0.07, 0.055, 0.06, 0.17, 0.21, 0.25])
    probes = np.array([center, np.zeros(6)]).clip(-bound, bound)
    losses, flights = self.predict(data, side, basis, probes, time_to_hit)
    i = losses.argmin()
    best, info, loss = probes[i], flights[i], losses[i]
    for gen in range(7):
      if self.acceptable(loss, info):
        break
      count = 32 if gen < 4 else 22
      noise = self.rng.normal(size=(count, 6))
      samples = center + noise * sigma
      samples[count // 2 :] = best + noise[count // 2 :] * sigma * 0.42
      if info[1] and np.linalg.norm(info[2:4]) < 2.2:
        corrections = self.target_updates(
          data, side, basis, time_to_hit, best, info, sigma, (0.001,)
        )
        if len(corrections):
          samples = np.vstack((samples, corrections))
      samples = samples.clip(-bound, bound)
      losses, flights = self.predict(data, side, basis, samples, time_to_hit)
      order = losses.argsort()
      win = order[0]
      if losses[win] < loss:
        best, info, loss = samples[win].copy(), flights[win].copy(), losses[win]
      elite = samples[order[:6]]
      center = 0.62 * best + 0.38 * elite.mean(0)
      if info[0]:
        sigma = np.maximum(
          0.68 * sigma + 0.22 * elite.std(0), [0.015, 0.015, 0.019, 0.038, 0.042, 0.052]
        )
    if self.lookahead is not None and info[9]:
      self.finalists.append((float(loss), basis, best.copy(), info.copy(), time_to_hit))
      if "order" in locals():
        for index in order:
          alternate = flights[index]
          if alternate[9] and np.linalg.norm(alternate[11:14] - info[11:14]) > 0.12:
            self.finalists.append(
              (
                float(losses[index]),
                basis,
                samples[index].copy(),
                alternate.copy(),
                time_to_hit,
              )
            )
            break
    return best, info, float(loss)

  def repair_contact(self, data, side, basis, flight, params, info, loss, prior):
    # A fresh inverse strike can rescue an edge contact. Test it against
    # exactly the same upcoming shuttle, G1 legs, servo limits and net.
    if not (info[9] and info[8] < 0.25):
      sign = 1 - 2 * side
      _, point, inc, normal, speed, _ = self.prepare_at_time(
        data, side, flight, self.arms[side].hint
      )
      neutral = np.array(
        [sign * 9.1, 2 * (self.support[1] - point[1]), 5.1 - 0.7 * (point[2] - 1.26)]
      )
      neutral[0] += sign * 1.3 * (abs(self.support[0] - point[0]) - 4.1)
      for blend in (0.65, 1.0):
        diff = neutral - inc
        face = (1 - blend) * normal + blend * diff / np.linalg.norm(diff)
        face /= np.linalg.norm(face)
        drive = np.clip(inc.dot(face) + np.linalg.norm(diff) / 1.63, 2.2, 8.5)
        alternate = self.basis(data, side, point, face, drive)
        correction, forecast, error = self.choose(data, side, alternate, flight, prior)
        if error < loss:
          basis, params, info, loss = alternate, correction, forecast, error
          self.fallback = True
        if info[9] and info[8] < 0.20:
          break
    corrective_faces = 0
    if self.wide_repair and not info[9] and info[0]:
      _, point, incoming, normal, speed, _ = self.prepare_at_time(
        data, side, flight, self.arms[side].hint
      )
      desired = self.outgoing(side, point)
      impulse = desired - incoming
      wanted = impulse / max(np.linalg.norm(impulse), 1e-6)
      recorded = info[14:17] - incoming
      produced = recorded / max(np.linalg.norm(recorded), 1e-6)
      bias = wanted - produced
      correction_drive = np.clip(
        speed + 0.24 * np.dot(desired - info[14:17], wanted), 2.2, 9.5
      )
      # A tip or edge contact can deflect far to the side. Estimate the
      # realized impulse orientation from those exact virtual dynamics and
      # compensate the face/arm tracking bias, then verify the trial again.
      for factor in (0.68, 1.15):
        face = normal + factor * bias
        face /= max(np.linalg.norm(face), 1e-6)
        alt = self.basis(data, side, point, face, correction_drive)
        action, forecast, error = self.choose(data, side, alt, flight, prior)
        corrective_faces += 1
        if error < loss:
          basis, params, info, loss = alt, action, forecast, error
        if info[9]:
          break
    record = self.continuations[-1]
    record["edge_impulse_face_retries"] = corrective_faces
    if self.lookahead is not None and self.court.jump_side is None:
      pool = [(loss, basis, params, info, flight)]
      pool.extend(
        sorted(
          (v for v in self.finalists if abs(v[-1] - flight) < 1e-6), key=lambda v: v[0]
        )
      )
      seen = set()
      selected = (False, False)
      outcomes = []
      for error, b, action, forecast, _ in pool:
        key = (id(b), action.tobytes())
        if key in seen:
          continue
        seen.add(key)
        opponent_hit, opponent_return = self.lookahead.test(
          self, data, side, b, action, flight, forecast
        )
        outcomes.append([opponent_hit, opponent_return])
        rank = (opponent_return, opponent_hit)
        if rank > selected:
          selected = rank
          loss, basis, params, info = error, b, action, forecast
        if opponent_return or len(outcomes) >= 3:
          break
      record["simulated_next_opponent_trials_hit_return"] = outcomes

    record.update(
      physical_forecast=bool(info[9]),
      intercept_cost=float(info[8]),
      next_window_s=float(info[10]),
      next_window_xyz=info[11:14].tolist(),
      selected_recovery_swing=self.fallback,
      net_center_height_m=float(info[6]),
    )
    return basis, params, info, loss


def run(a, seed):
  root = WEIGHTS.parent
  names = ("lin_dan", "lee_chong_wei")
  paths = [root / "athletes_intent_expanded" / (p + ".pt") for p in names]
  profiles = [root / "athletes_fullcourt" / (p + ".json") for p in names]
  strike = root / "power_rl/smash.pt"
  ground = root / "g1_moving_aligned.npz"
  cpath = root / "power_rally_offline/critic.npz"
  heads = [IntentPolicy.load(p) for p in paths]
  styles = [PlayerStyle.load(p) for p in profiles]
  actor = StrikeActor().eval()
  actor.load_state_dict(torch.load(strike, weights_only=True)["actor"])
  court = (PlantCourt if a.plant else JumpFullCourt)(
    jump_mode="policy",
    serve="standard",
    fast_approach=not a.reach,
    jump_factory=partial(
      ReturnableSmash if a.defensive_lifts or a.jump_rescue else MobileLearnedSmash,
      actor=actor,
      workers=a.workers,
      proposals=24 if a.defensive_lifts else 12,
    ),
  )
  if a.jump_rescue:
    for jp in court.jump_planners:
      jp.refine_release = True
  try:
    with ContinuationPlanner(
      court,
      a.workers,
      MobilePrior.load(ground),
      styles,
      heads,
      a.reach or None,
      critic=RallyValue.load(cpath),
    ) as planner:
      planner.defensive_lifts = a.defensive_lifts
      planner.wide_repair = a.wide_repair
      if a.two_ply:
        from .return_lookahead import ReturnLookahead

        planner.lookahead = ReturnLookahead(court)
      try:
        result = play_match(court, planner, seed, a.seconds, record=True)
      finally:
        if planner.lookahead is not None:
          planner.lookahead.close()
    frames = result.pop("frames")
    result.update(
      control_decisions=planner.decisions,
      continuations=planner.continuations,
      settings=dict(
        standard_serve=True,
        mode="policy",
        near_ball_plant=a.plant,
        simulated_opponent_strike=a.two_ply,
        defensive_lifts=a.defensive_lifts,
        measured_impulse_repair=a.wide_repair,
        refined_jump_release=a.jump_rescue,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        horizon=a.seconds,
        lead_cap_m=a.reach or None,
        weights_sha256={
          str(p): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in [*paths, *profiles, strike, ground, cpath]
        },
      ),
    )
    xy = np.asarray(result["pelvis_xy_10hz"])
    speed = (
      np.linalg.norm(
        np.diff(xy[:, 1:].reshape(-1, 2, 2), axis=0)
        / np.diff(xy[:, :1], axis=0)[:, :, None],
        axis=2,
      )
      if len(xy) > 1
      else np.zeros((1, 2))
    )
    result["peak_speed_10hz_mps"] = speed.max(axis=0).tolist()
    result["crossing_cork_clearance_m"] = [
      p["height"] - net_top(p["lateral_m"], curved_model(court.model)) - 0.013
      for p in result["crossings"]
    ]
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / f"{seed}.json").write_text(
      json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    write_video(court, frames, a.out / f"{seed}.mp4", styles, result["strokes"])
    print(json.dumps(summarize(result), ensure_ascii=False), flush=True)
  finally:
    court.close()


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--seeds", nargs="+", type=int, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--workers", type=int, default=1)
  p.add_argument("--seconds", type=float, default=30)
  p.add_argument(
    "--plant",
    action="store_true",
    help="Blend the gait into planted support within arm reach",
  )
  p.add_argument(
    "--two-ply",
    action="store_true",
    help="Physically verify a potential next return by a shadow opponent",
  )
  p.add_argument(
    "--defensive-lifts",
    action="store_true",
    help="Realize sampled clear/lift with a feasible descending high interception",
  )
  p.add_argument(
    "--wide-repair",
    action="store_true",
    help="Use the simulated impact impulse to repair an off-court edge return",
  )
  p.add_argument(
    "--jump-rescue",
    action="store_true",
    help="Correct predicted low or wide airborne releases through physical rollouts",
  )
  p.add_argument("--reach", type=float, default=0.0)
  a = p.parse_args()
  torch.set_num_threads(1)
  for seed in a.seeds:
    run(a, seed)


if __name__ == "__main__":
  main()
