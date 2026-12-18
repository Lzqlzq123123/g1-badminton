"""Plan an overhead stroke on a physical incoming lob during the G1 squat jump."""

import mujoco
import numpy as np
from mujoco import rollout

from .jump import JumpPrimitive
from .scene import NET_HEIGHT, SIDES, shuttle_spec
from .stroke import RacketArm, state_of


def ease(fraction):
  t = np.clip(fraction, 0, 1)
  return t * t * (3 - 2 * t)


class JumpSmashPlanner:
  """Observe a real shuttle and optimize only arm motor commands in forward rollouts."""

  def __init__(self, court, side, workers=6):
    self.court = court
    self.side = side
    self.jump = JumpPrimitive(court, side)
    self.arm = RacketArm(court, SIDES[side])
    self.model = m = court.model
    self.dt = m.opt.timestep
    self.horizon = 0.648
    self.desired_outgoing = np.array([14.5, 0.0, -0.3])
    self.min_downward = 0.12
    self.adapt_face_to_incoming = False
    # Canonical course uses a near-side left racket. Reflect to other handedness
    # and rotate into the far player's forward direction as appropriate.
    forward = 1 - 2 * side
    hand = 1 if court.hands[side] == "left" else -1
    self.frame = np.array([forward, forward * hand, 1])
    joint = m.joint("shuttle/root")
    self.bq, self.bv = joint.qposadr[0], joint.dofadr[0]
    self.sweet = m.sensor(f"{SIDES[side]}_sweet_position").adr[0]
    self.touch = m.sensor(f"{SIDES[side]}_contact").adr[0]
    spec = shuttle_spec()
    spec.option.timestep = self.dt
    spec.option.density = m.opt.density
    spec.option.integrator = m.opt.integrator
    self.shuttle_model = spec.compile()
    self.work = [mujoco.MjData(m) for _ in range(workers)]
    self.pool = rollout.Rollout(nthread=workers)

  def close(self):
    self.pool.close()

  def aim(self, data):
    """Predict the moving ball and floating racket base from the observed state."""
    ghost = mujoco.MjData(self.model)
    free = mujoco.MjData(self.shuttle_model)
    free.qpos[:] = data.qpos[self.bq : self.bq + 7]
    free.qvel[:] = data.qvel[self.bv : self.bv + 6]
    mujoco.mj_forward(self.shuttle_model, free)
    mujoco.mj_step(self.shuttle_model, free, nstep=round(self.horizon / self.dt))
    point = free.qpos[:3].copy()
    canonical_normal = np.array([1.0, -0.04, -0.04])
    if self.adapt_face_to_incoming:
      delta = self.desired_outgoing - self.frame * free.qvel[:3]
      canonical_normal = delta / np.linalg.norm(delta) + [0.0, -0.04, -0.20]
    normal = self.frame * canonical_normal
    normal /= np.linalg.norm(normal)
    self.time = np.arange(round(1.12 / self.dt)) * self.dt
    self.base = self.jump.controls(self.court.ready, self.time)
    self.initial = state_of(self.model, data)
    steps = round(self.horizon / self.dt)
    states, _ = self.pool.rollout(
      self.model, self.work, self.initial, self.base[:steps]
    )
    mujoco.mj_setState(
      self.model, ghost, states[0, -1], mujoco.mjtState.mjSTATE_FULLPHYSICS
    )
    mujoco.mj_forward(self.model, ghost)
    arm = self.arm
    q, self.inverse = arm.inverse(ghost, point, normal)
    self.impact = q + arm.offset
    self.velocity = np.clip(arm.linear_inverse @ (normal * 6.5), -15, 15)
    warm = np.clip(q - 0.10 * self.velocity, arm.low, arm.high) + arm.offset
    self.base[:, arm.a] = self.court.ready[arm.a] + ease((self.time - 0.03) / 0.25)[
      :, None
    ] * (warm - self.court.ready[arm.a])
    return point

  def candidates(self, params):
    """Construct drives without writing to either robot's free base or the ball."""
    arm, time = self.arm, self.time
    commands = np.broadcast_to(self.base, (len(params), *self.base.shape)).copy()
    blend = np.clip((time - 0.38) / 0.13, 0, 1)[:, None]
    recovery = ease((time - 0.712) / 0.35)[:, None]
    for cmd, p in zip(commands, params, strict=True):
      rotation = np.array([0.0, p[3], p[4]]) * np.prod(self.frame) * self.frame
      q = self.impact + self.inverse @ np.r_[self.frame * p[:3], 0.34 * rotation]
      lead = np.clip(time[:, None] - self.horizon + p[6] + arm.lead, -0.115, 0.08)
      target = np.clip(q + lead * p[5] * self.velocity, arm.low - 0.08, arm.high + 0.08)
      cmd[:, arm.a] += (target - cmd[:, arm.a]) * blend
      cmd[:, arm.a] += (self.court.ready[arm.a] - cmd[:, arm.a]) * recovery
    return commands

  def scores(self, params):
    states, sensors = self.pool.rollout(
      self.model, self.work, self.initial, self.candidates(params)
    )
    around = np.abs(self.time - self.horizon) < 0.10
    values = []
    for state, signal in zip(states, sensors, strict=True):
      position = state[:, 1 + self.bq : 4 + self.bq] * self.frame
      hit = np.flatnonzero(signal[:, self.touch] > 0)
      if not len(hit):
        delta = (
          position[around] - signal[around, self.sweet : self.sweet + 3] * self.frame
        )
        values.append(45 + 25 * np.linalg.norm(delta, axis=1).min())
        continue
      end = min(len(state) - 1, hit[-1] + 3)
      iv = 1 + self.model.nq + self.bv
      out = state[end, iv : iv + 3] * self.frame
      crossings = np.flatnonzero(position[end:, 0] > 0)
      if len(crossings):
        net_height = position[end + crossings[0], 2]
      else:
        # Give failed candidates a graded update toward a crossing.
        dt_net = np.expm1(0.19 * abs(position[end, 0])) / (0.19 * max(1, out[0]))
        net_height = min(1.51, position[end, 2] + out[2] * dt_net - 4.905 * dt_net**2)
      error = np.linalg.norm((out - self.desired_outgoing) * [0.13, 0.15, 0.3])
      score = error + abs(self.time[hit[0]] - self.horizon) * 0.3
      score += (
        max(0, NET_HEIGHT + 0.026 - net_height) * 10
        + max(0, out[2] + self.min_downward) * 1.4
      )
      values.append(float(score))
    return np.array(values)

  def plan(self, data, rng, iterations=6, *, verify_stance_recovery=True):
    point = self.aim(data)
    # Calibrated in one left-handed simulation; optimize afresh for each live feed.
    prior = np.array(
      [
        0.12603143,
        -0.12091378,
        -0.06970784,
        0.05218599,
        0.03176385,
        0.8429863,
        0.00399688,
      ]
    )
    center = prior.copy()
    scale = np.array([0.045, 0.045, 0.045, 0.23, 0.23, 0.21, 0.014])
    best_loss, best = np.inf, prior
    count = 0
    shortlist = {}
    for _ in range(iterations):
      params = np.vstack([center + scale * rng.normal(size=(12, 7)), center, best])
      losses = self.scores(params)
      order = np.argsort(losses)
      if losses[order[0]] < best_loss:
        best_loss, best = losses[order[0]], params[order[0]].copy()
      for i in order[:4]:
        shortlist[tuple(params[i])] = float(losses[i])
      top = params[order[:4]]
      center = top.mean(axis=0)
      scale = 0.7 * scale + 0.3 * top.std(axis=0)
      count += len(params)
    if not verify_stance_recovery:
      return self.candidates(best[None, :])[0], dict(
        predicted_contact_position=point.tolist(),
        candidates=count,
        selected_residual_params=best.tolist(),
        search_loss=float(best_loss),
        recovery_controller="mobile_gait_handover",
      )
    # Verify landing on a longer simulation before committing the strike.
    retained = sorted(shortlist, key=shortlist.get)[:10]
    choices = np.asarray(retained)
    drives = self.candidates(choices)
    tail_time = np.arange(len(self.time), round(2.7 / self.dt)) * self.dt
    tail = self.jump.controls(self.court.ready, tail_time)
    extended = np.concatenate(
      (drives, np.broadcast_to(tail, (len(drives), *tail.shape))), axis=1
    )
    states, _ = self.pool.rollout(self.model, self.work, self.initial, extended)
    root = self.model.joint(f"{SIDES[self.side]}/floating_base_joint").qposadr[0] + 1
    recovered = states[:, round(1.4 / self.dt) :: 20, root : root + 7]
    tilt = np.arccos(
      np.clip(1 - 2 * (recovered[:, :, 4] ** 2 + recovered[:, :, 5] ** 2), -1, 1)
    ).max(axis=1)
    low = recovered[:, :, 2].min(axis=1)
    costs = (
      [shortlist[p] for p in retained]
      + 25 * np.maximum(tilt - np.deg2rad(11), 0)
      + 40 * np.maximum(0.66 - low, 0)
    )
    winner = int(np.argmin(costs))
    best = choices[winner]
    best_loss = costs[winner]
    return drives[winner], dict(
      predicted_contact_position=point.tolist(),
      candidates=count,
      landing_rollouts=len(choices),
      predicted_recovered_max_lean_deg=float(np.rad2deg(tilt[winner])),
      selected_residual_params=best.tolist(),
      search_loss=float(best_loss),
    )
