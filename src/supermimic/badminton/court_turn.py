"""Heading policy for a free-base G1 moving to a live badminton interception."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def wrap(angle):
  return np.arctan2(np.sin(angle), np.cos(angle))


def yaw_of(data, pelvis):
  rotation = data.xmat[pelvis].reshape(3, 3)
  return np.arctan2(rotation[1, 0], rotation[0, 0])


def rotate(xy, theta):
  c, s = np.cos(theta), np.sin(theta)
  return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


@dataclass
class CourtTurnPolicy:
  """All angles are radians, time is seconds, distances are metres.

  Recompute the target from the observed pelvis, predicted real shuttle
  interception and time remaining. Planning and native previews are stateless.
  """

  travel_angle: float = 1.85
  strike_angle: float = 0.72
  max_yaw_rate: float = 2.75
  settle_time: float = 0.27
  threshold: float = 0.26
  onset_distance: float = 0.68
  recovery_angle: float = 0.68
  brake_before_turn: float = 0.0
  from_third: bool = True

  @classmethod
  def load(cls, path):
    config = json.loads(Path(path).read_text())
    if config.get("actor") == "contextual_turn_v1":
      policies = (
        tuple(cls(**p) if p is not None else None for p in config["policies"])
        if "policies" in config
        else None
      )
      actor = CourtTurnActor(config["weights"], policies=policies)
      actor.from_third = config.get("from_third", True)
      return actor
    return cls(**config)

  def save(self, path):
    Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

  def oriented(self, side):
    return True

  def angles(self, court, data, side, point):
    net = court.heading[side]
    base = data.xpos[court.pelves[side], :2]
    nominal = court.planner._pelvis_offset(side)
    relative = rotate(np.asarray(point)[:2] - base - nominal, -net)
    length = np.linalg.norm(relative)
    effort = np.clip((length - self.threshold) / self.onset_distance, 0, 1)
    if relative[0] < 0 and abs(relative[1]) < 0.12:
      # For a retreat directly down court keep the racket shoulder behind.
      relative[1] = 0.12 * (-court.planner.arms[side].handed)
    bearing = np.arctan2(relative[1], relative[0])
    travel = effort * np.clip(bearing, -self.travel_angle, self.travel_angle)
    # In the strike phase face partway towards the actual contact and preserve
    # a forward component to the net. No target court zones enter body heading.
    strike = effort * np.clip(bearing, -self.strike_angle, self.strike_angle)
    return travel, strike

  def translation_scale(self, court, data, side, target_heading):
    if (
      not self.brake_before_turn
      or not court.turn_live
      or getattr(court, "jump_side", None) == side
    ):
      return 1.0
    pelvis = court.pelves[side]
    angle = abs(wrap(target_heading - yaw_of(data, pelvis)))
    tilt = np.arccos(np.clip(data.xmat[pelvis, 8], -1, 1))
    # A fast leg swing while still broadside to the route destabilises this
    # WBC. Turn while shortening that step, then open the stride again.
    ramp = max(np.clip((angle - 0.36) / 1.0, 0, 1), np.clip((tilt - 0.24) / 0.34, 0, 1))
    return 1 - self.brake_before_turn * ramp

  def intercept_offset(self, court, data, side, point, eta, nominal):
    if not court.turn_live:
      return nominal
    _, strike = self.angles(court, data, side, point)
    yaw = wrap(yaw_of(data, court.pelves[side]) - court.heading[side])
    # Do not place the hip under a shoulder rotation outside the available time.
    reach_yaw = yaw + np.clip(
      wrap(strike - yaw), -self.max_yaw_rate * eta, self.max_yaw_rate * eta
    )
    return rotate(nominal, reach_yaw)

  def command(self, court, data, side):
    net = court.heading[side]
    if not court.turn_live or getattr(court, "jump_side", None) == side:
      return net, 0.95
    if court.active_receiver == side:
      eta = court.arrival_time - data.time
      travel, strike = self.angles(court, data, side, court.planner.interception)
      blend = np.clip((eta - 0.10) / self.settle_time, 0, 1)
      target = blend * travel + (1 - blend) * strike
    else:
      local = rotate(court.goals[side] - data.xpos[court.pelves[side], :2], -net)
      effort = np.clip((np.linalg.norm(local) - 0.35) / 0.85, 0, 1)
      target = effort * np.clip(
        np.arctan2(local[1], local[0]), -self.recovery_angle, self.recovery_angle
      )
    return net + target, self.max_yaw_rate


class CourtTurnActor:
  """Select the pursuit gait from the live interception once per incoming shot."""

  from_third = True
  nfeatures = 8
  # The ground controller receives its old heading for action zero. Action one
  # allows an intermediate side-on stance and action two a larger pursuit turn.
  policies = (
    None,
    CourtTurnPolicy(
      travel_angle=1.12,
      strike_angle=0.36,
      max_yaw_rate=1.90,
      settle_time=0.33,
      threshold=0.30,
      onset_distance=0.68,
      recovery_angle=0.35,
    ),
    CourtTurnPolicy(),
  )

  def __init__(self, weights, *, policies=None):
    if policies is not None:
      self.policies = policies
    self.weights = np.asarray(weights, dtype=float)
    if (
      self.weights.shape != (2, self.nfeatures, len(self.policies))
      or not np.isfinite(self.weights).all()
    ):
      raise ValueError("invalid pursuit actor weights")
    self.reset(0)

  def reset(self, seed):
    self.rng = [np.random.default_rng([seed, i, 8163]) for i in range(2)]
    self.current = [0, 0]
    self.decisions = []

  def begin(self, court, data, side, point, eta, nominal):
    own = data.xpos[court.pelves[side], :2]
    dx = rotate(point[:2] - own - nominal, -court.heading[side])
    root = court.walkers[side].angular - 3
    velocity = rotate(data.qvel[root : root + 2], -court.heading[side])
    obs = np.clip(
      [
        1,
        dx[0],
        dx[1],
        abs(dx[1]),
        np.linalg.norm(dx) / max(eta, 0.12),
        eta - 0.65,
        velocity[0],
        velocity[1],
      ],
      -3,
      3,
    )
    logits = obs @ self.weights[side]
    p = np.exp(logits - logits.max())
    p /= p.sum()
    action = int(self.rng[side].choice(len(p), p=p))
    self.current[side] = action
    self.decisions.append(
      dict(
        side=side,
        obs=obs.tolist(),
        action=action,
        time_s=float(
          data.time - getattr(court, "point_start_time", court.planner.time_origin)
        ),
      )
    )

  def oriented(self, side):
    return bool(self.current[side])

  def command(self, court, data, side):
    policy = self.policies[self.current[side]]
    return (
      (court.heading[side], 0.95)
      if policy is None
      else policy.command(court, data, side)
    )

  def intercept_offset(self, court, data, side, point, eta, nominal):
    policy = self.policies[self.current[side]]
    return (
      nominal
      if policy is None
      else policy.intercept_offset(court, data, side, point, eta, nominal)
    )

  def save(self, path):
    Path(path).write_text(
      json.dumps(
        dict(
          actor="contextual_turn_v1",
          from_third=self.from_third,
          policies=[asdict(p) if p is not None else None for p in self.policies],
          weights=self.weights.tolist(),
        ),
        indent=2,
      )
      + "\n"
    )
