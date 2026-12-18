"""Run one uninterrupted, independently served physical rally."""

from dataclasses import asdict

import mujoco
import numpy as np
import torch

from .curved_net import curved_model, net_top
from .rally import Rally
from .scene import HALF_WIDTH, PHYSICS_DT, SIDES


class Match:
  def __init__(self, court, seed, seconds, record, observer=None, control_log=None):
    self.court, self.model = court, court.model
    m = self.model
    self.ball = m.joint("shuttle/root")
    self.bq, self.bv = self.ball.qposadr[0], self.ball.dofadr[0]
    delivery = None
    if hasattr(court, "racket_serve_start"):
      delivery = court.racket_serve_start()
      self.data = d = delivery.data
      side = 1 - delivery.server
      p = d.qpos[self.bq : self.bq + 3].copy()
      self.serve_state = delivery.event.copy()
    else:
      rng = np.random.default_rng(seed)
      side = int(rng.integers(2))
      if hasattr(court, "set_initial_receiver"):
        court.set_initial_receiver(side)
      self.data = d = court.new_data()
      if hasattr(court, "settle"):
        court.settle(d)
      else:
        mujoco.mj_step(m, d, nstep=500)
      sign = 2 * side - 1
      u = rng.random(6)
      p = np.array(
        [
          -sign * (0.85 + 0.25 * u[0]),
          -sign * (0.08 + 0.45 * (u[1] - 0.5)),
          1.75 + 0.15 * u[2],
        ]
      )
      v = np.array([sign * (7.4 + 1.8 * u[3]), 0.55 * (u[4] - 0.5), 0.75 + 1.3 * u[5]])
      if hasattr(court, "serve_velocity"):
        p, v = court.serve_velocity(side, p, v)
      d.qpos[self.bq : self.bq + 3] = p
      mujoco.mju_quatZ2Vec(d.qpos[self.bq + 3 : self.bq + 7], -v / np.linalg.norm(v))
      d.qvel[self.bv : self.bv + 6] = np.r_[v, [0, 0, 0]]
      mujoco.mj_forward(m, d)
      self.serve_state = dict(
        receiver=SIDES[side], position=p.tolist(), velocity=v.tolist()
      )
    self.judge = Rally(1, "cpu", curved_model(m))
    self.judge.serve(
      torch.tensor([0]),
      torch.tensor([side]),
      torch.tensor(p[None], dtype=torch.float32),
    )
    if delivery and delivery.hit:
      self.judge.hits.fill_(1)
      self.judge.need_cross.fill_(True)
    self.terminal_geoms = []
    self.terminal_failed_crossing = False
    self.fallen_sides = []
    self.prev = p.copy()
    self.last_contact = False
    self.sensors = [
      m.sensor(s + "_contact").adr[0] for s in (*SIDES, "any", "floor", "net")
    ]
    self.root = [m.joint(s + "/floating_base_joint").qposadr[0] for s in SIDES]
    self.start = delivery.release_time if delivery else d.time
    self.finish = self.start + seconds
    self.strokes = [delivery.hit] if delivery and delivery.hit else []
    self.crossings = []
    self.reason = delivery.fault if delivery else ""
    self.record = record
    self.observer = observer
    self.control_log = control_log
    self.frames = list(delivery.frames) if record and delivery else []
    self.steps = 0
    self.minimum_height = 2.0
    self.maximum_lean = 0.0
    self.capture()

  def capture(self):
    if self.observer and not self.observer(self.data):
      self.reason = "viewer_closed"
    if self.record:
      self.frames.append(
        (self.data.qpos.copy(), len(self.strokes), len(self.crossings))
      )

  def step(self, ctrl):
    if self.reason:
      return
    d = self.data
    velocity_before = d.qvel[self.bv : self.bv + 3].copy()
    d.ctrl[:] = ctrl
    if self.control_log is not None:
      self.control_log.append(ctrl.copy())
    mujoco.mj_step(self.model, d)
    self.steps += 1
    p = d.qpos[self.bq : self.bq + 3]
    near, far, any_contact, floor, net = d.sensordata[self.sensors] > 0
    if self.strokes and self.steps % 10 == 0:
      last_shot = self.strokes[-1]
      last_shot["flight_apex_height_m"] = max(
        last_shot["flight_apex_height_m"], float(p[2])
      )
    if any_contact or self.last_contact or p[0] * self.prev[0] <= 0:
      j = self.judge
      j.prev_position[0] = torch.as_tensor(self.prev)
      old_hits, old_returns = j.hits.item(), j.returns.item()
      sign = 2 * j.receiver.item() - 1
      moving_across = self.prev[0] * sign <= 0 < p[0] * sign and j.need_cross.item()
      j.advance(
        torch.tensor(p[None], dtype=torch.float32),
        torch.tensor([[near, far]], dtype=torch.bool),
        torch.tensor([any_contact], dtype=torch.bool),
        torch.tensor([floor], dtype=torch.bool),
        torch.tensor([net], dtype=torch.bool),
      )
      if j.hits.item() > old_hits:
        side = 0 if near else 1
        arm_side = SIDES[side]
        site = self.model.site(arm_side + "/sweet_spot").id
        racket_velocity = np.empty(6)
        mujoco.mj_objectVelocity(
          self.model, d, mujoco.mjtObj.mjOBJ_SITE, site, racket_velocity, 0
        )
        elbow = self.model.joint(
          f"{arm_side}/{self.court.hands[side]}_elbow_joint"
        ).qposadr[0]
        if self.strokes:
          self.strokes[-1]["next_contact_xyz"] = p.tolist()
        self.strokes.append(
          dict(
            time=round(d.time - self.start, 4),
            side="near" if near else "far",
            position=p.tolist(),
            flight_apex_height_m=float(p[2]),
            incoming_velocity=velocity_before.tolist(),
            first_contact_velocity=d.qvel[self.bv : self.bv + 3].tolist(),
            racket_speed=round(float(np.linalg.norm(racket_velocity[3:])), 4),
            elbow_angle_rad=round(float(d.qpos[elbow]), 4),
          )
        )
      if j.returns.item() > old_returns:
        crossing = self.prev + (p - self.prev) * (-self.prev[0] / (p[0] - self.prev[0]))
        self.crossings.append(
          dict(
            time=round(d.time - self.start, 4),
            height=float(p[2]),
            lateral_m=float(p[1]),
            cork_clearance_m=float(
              crossing[2] - 0.013 - net_top(crossing[1], self.judge.curved)
            ),
            within_singles=bool(abs(crossing[1]) <= HALF_WIDTH),
          )
        )
      if self.last_contact and not any_contact and self.strokes:
        self.strokes[-1].setdefault("outgoing_velocity", velocity_before.tolist())
      if j.done.item():
        cork = self.model.geom("shuttle/cork").id
        self.terminal_geoms = [
          self.model.geom(int(b if a == cork else a)).name
          for a, b in d.contact.geom
          if cork in (a, b)
        ]
        self.reason = "floor" if floor else "illegal_contact_or_crossing"
        self.terminal_failed_crossing = bool(moving_across and j.need_cross.item())
        if floor and self.strokes:
          self.strokes[-1]["floor_contact_xyz"] = p.tolist()
          self.strokes[-1]["landed_in_opposing_singles_court"] = bool(
            j.landed_in.item()
          )
    self.last_contact = any_contact
    self.prev[:] = p
    if self.steps % 10 == 0:
      for side, a in zip(SIDES, self.root, strict=True):
        upright = 1 - 2 * (d.qpos[a + 4] ** 2 + d.qpos[a + 5] ** 2)
        self.minimum_height = min(self.minimum_height, float(d.qpos[a + 2]))
        self.maximum_lean = max(
          self.maximum_lean, float(np.arccos(np.clip(upright, -1, 1)))
        )
        if upright < 0.45 or d.qpos[a + 2] < 0.46:
          self.fallen_sides.append(side)
      if self.fallen_sides and not self.reason:
        self.reason = "fall"
    if self.steps % 40 == 0:
      self.capture()
    if not self.reason and d.time >= self.finish - 1e-9:
      self.reason = "time_limit"

  def prepare(self, ctrl, steps):
    if self.court.exchange == "sustained":
      self.run(np.broadcast_to(ctrl, (steps, len(ctrl))))
      return
    for index in range(0, steps, 40):
      if self.reason:
        break
      standing = ctrl + self.court.balance(self.data)
      self.run(np.broadcast_to(standing, (min(40, steps - index), len(ctrl))))

  def run(self, controls):
    for ctrl in controls:
      if self.reason:
        break
      self.step(ctrl)


def strike_features(planner, data, side, point, velocity):
  sign = 1 - 2 * side
  arm = planner.arms[side]
  features = np.r_[
    sign * point[1] * arm.handed,
    point[2],
    sign * velocity[0],
    sign * velocity[1] * arm.handed,
    velocity[2],
    data.qpos[arm.q] * arm.joint_mirror,
  ]
  if hasattr(planner, "stroke_features"):
    return planner.stroke_features(data, side, point, features)
  return features


def play_match(
  court,
  planner,
  seed,
  seconds=30.0,
  record=False,
  verbose=False,
  training_samples=None,
  observer=None,
  control_log=None,
  observed_stroke=None,
):
  match_class = getattr(court, "match_class", Match)
  env = match_class(court, seed, seconds, record, observer, control_log)
  examples = []
  planner.rng = np.random.default_rng(37211)
  initial_candidates = planner.candidates
  calls = 0
  style_rng = np.random.default_rng(np.random.SeedSequence([seed, 6207]))
  previous = (
    env.strokes[-1]
    if env.strokes and env.serve_state.get("type") == "native_racket_service"
    else None
  )
  retried = set()
  retry_turn = False
  while not env.reason:
    side = env.judge.receiver.item()
    n = len(env.strokes)
    if retry_turn:
      retry_turn = False
    else:
      planner.start_turn(env.data, side, previous, style_rng)
    if hasattr(planner, "play_jump_turn") and planner.play_jump_turn(
      env, side, previous, style_rng
    ):
      if len(env.strokes) > n:
        previous = env.strokes[-1]
      continue
    flight, _, _, _, _, ctrl = planner.prepare(env.data, side)
    env.prepare(ctrl, max(0, round((flight - planner.strike_horizon) / PHYSICS_DT)))
    if env.reason or env.judge.receiver.item() != side:
      continue
    flight, p, v, normal, speed, _ = planner.prepare(
      env.data, side, planner.arms[side].hint
    )
    flight = min(flight, planner.strike_horizon + 0.01)
    basis = planner.basis(env.data, side, p, normal, speed)
    features = strike_features(planner, env.data, side, p, v)
    prior = (
      planner.stroke_model.predict(features)
      if planner.stroke_model is not None
      else None
    )
    calls += 1
    params, info, loss = planner.choose(
      env.data, side, basis, flight, prior=prior, verbose=verbose
    )
    changed_intercept = 0.0
    if planner.intent and (
      not info[1] or np.linalg.norm(info[2:4]) > 0.16 or info[6] < 1.55
    ):
      nominal = flight
      hint = planner.arms[side].hint.copy()
      for offset in (-0.024, 0.020, -0.043):
        if nominal + offset < 0.045:
          continue
        alt_t, alt_p, alt_incoming, alt_n, alt_v, _ = planner.prepare_at_time(
          env.data, side, nominal + offset, hint
        )
        alt_basis = planner.basis(env.data, side, alt_p, alt_n, alt_v)
        alt_features = strike_features(planner, env.data, side, alt_p, alt_incoming)
        alt_prior = (
          planner.stroke_model.predict(alt_features)
          if planner.stroke_model is not None
          else None
        )
        alt_params, alt_info, alt_loss = planner.choose(
          env.data, side, alt_basis, alt_t, prior=alt_prior
        )
        if alt_loss < loss:
          basis, flight, params, info, loss = (
            alt_basis,
            alt_t,
            alt_params,
            alt_info,
            alt_loss,
          )
          changed_intercept = offset
          features, prior = alt_features, alt_prior
          p, v = alt_p, alt_incoming
        if info[1] and np.linalg.norm(info[2:4]) < 0.1 and info[6] > 1.6:
          break
    first_basis = basis
    if hasattr(planner, "repair_contact"):
      # Keep the contact state for the selected intercept, including any timing repair.
      planner.selected_incoming = (p, v)
      basis, params, info, loss = planner.repair_contact(
        env.data, side, basis, flight, params, info, loss, prior
      )
    if verbose:
      print(
        "STROKE",
        side,
        round(flight, 3),
        p.round(2),
        v.round(2),
        round(speed, 2),
        params.round(3),
        info.round(2),
        round(loss, 3),
        flush=True,
      )
    env.run(planner.controls(side, basis, params[None], flight)[0])
    if len(env.strokes) > n and planner.intent:
      env.strokes[n]["player"] = planner.profiles[side].name
      env.strokes[n]["intent"] = asdict(planner.intent)
      env.strokes[n]["observation"] = planner.observation
      env.strokes[n]["predicted_receiver_error_yz"] = info[2:4].tolist()
      env.strokes[n]["intercept_adjustment_seconds"] = changed_intercept
      env.strokes[n]["contact_basis_repaired"] = basis is not first_basis
      previous = env.strokes[n]
    if observed_stroke is not None and len(env.strokes) > n:
      observed_stroke(n, features, params, basis is first_basis)
    if (
      len(env.strokes) > n
      and basis is first_basis
      and info[1]
      and np.linalg.norm(info[2:4]) < 0.18
    ):
      examples.append((n, features, params))
    if len(env.strokes) == n and not env.reason:
      if hasattr(env, "missed_stroke") and env.missed_stroke(
        planner, side, n not in retried
      ):
        retried.add(n)
        retry_turn = True
        continue
      env.prepare(court.ready, round(1.8 / PHYSICS_DT))
  result = dict(
    seed=int(seed),
    seconds=round(env.data.time - env.start, 4),
    reason=env.reason,
    serves=1,
    exchange=court.exchange,
    initial_serve=env.serve_state,
    terminal_contact_geoms=env.terminal_geoms,
    terminal_failed_crossing=env.terminal_failed_crossing,
    fallen_sides=env.fallen_sides,
    hits=len(env.strokes),
    returns=len(env.crossings),
    minimum_pelvis_height=round(env.minimum_height, 4),
    maximum_pelvis_lean_deg=round(np.rad2deg(env.maximum_lean), 2),
    strokes=env.strokes,
    crossings=env.crossings,
  )
  if hasattr(env, "motion_report"):
    result.update(env.motion_report())
  if training_samples is not None:
    training_samples.extend((x, y) for i, x, y in examples if i < len(env.crossings))
  result["stroke_plans"] = calls
  result["candidate_rollouts"] = planner.candidates - initial_candidates
  if record:
    result["frames"] = env.frames
  return result
