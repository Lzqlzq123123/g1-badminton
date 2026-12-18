"""Live shuttle interception with free-base footwork and motor-driven strokes."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from .athletes import FAMILIES, PlayerStyle
from .cooperative import CooperativeCourt
from .footwork import CONTROL_DT, WEIGHTS, G1Footwork
from .match import Match, play_match
from .scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT, SIDES
from .spatial_tactics import SpatialPolicy
from .stroke import STRIKE_Z, StrokePlanner
from .stroke_model import StrokeModel


def launch_velocity(shuttle, origin, target, seconds):
  """Shoot a virtual shuttle through a 3D point using the simulator's own drag."""
  simulation = mujoco.MjData(shuttle)
  steps = round(seconds / shuttle.opt.timestep)
  initial = (target - origin) / seconds
  initial[:2] *= 1.8
  initial[2] += 5 * seconds

  def residual(v):
    simulation.qpos[:3] = origin
    mujoco.mju_quatZ2Vec(simulation.qpos[3:7], -v / np.linalg.norm(v))
    simulation.qvel[:] = [*v, 0, 0, 0]
    mujoco.mj_step(shuttle, simulation, nstep=steps)
    return simulation.qpos[:3] - target

  return least_squares(residual, initial, max_nfev=9, ftol=1e-6).x


class MobileMatch(Match):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    from .jump import JumpPrimitive

    self.sole_sensors = [JumpPrimitive(self.court, i) for i in range(2)]
    self.initial_xy = self.data.xpos[self.court.pelves, :2].copy()
    self.last_xy = self.initial_xy.copy()
    self.distance = np.zeros(2)
    self.min_xy = self.initial_xy.copy()
    self.max_xy = self.initial_xy.copy()
    self.samples = []
    self.misses = []
    self.turn_path = []
    self.duel_legs = None
    if getattr(self.court, "duel_leg_metrics", False):
      from .leg_measurement import LegRecorder

      self.duel_legs = LegRecorder(self.model)
      self.duel_legs.observe(self.data, self.data.time - self.start)

  def step(self, ctrl):
    n = len(self.strokes)
    super().step(ctrl)
    if self.duel_legs is not None and self.steps % 10 == 0:
      self.duel_legs.observe(self.data, self.data.time - self.start)
    if self.steps % 40 == 0:
      xy = self.data.xpos[self.court.pelves, :2]
      self.distance += np.linalg.norm(xy - self.last_xy, axis=1)
      self.last_xy[:] = xy
      self.min_xy = np.minimum(xy, self.min_xy)
      self.max_xy = np.maximum(xy, self.max_xy)
      if self.duel_legs is not None:
        from .court_turn import wrap, yaw_of

        yaws = [
          wrap(yaw_of(self.data, p) - heading)
          for p, heading in zip(self.court.pelves, self.court.heading, strict=True)
        ]
        desired = (
          [
            wrap(
              self.court.turning.command(self.court, self.data, s)[0]
              - self.court.heading[s]
            )
            for s in range(2)
          ]
          if self.court.turning is not None
          else [0.0, 0.0]
        )
        self.turn_path.append(
          [
            round(self.data.time - self.start, 4),
            *np.rad2deg(yaws).round(3),
            *np.rad2deg(desired).round(3),
          ]
        )
      if self.steps % 200 == 0:
        self.samples.append(
          [round(self.data.time - self.start, 3), *xy.ravel().round(4).tolist()]
        )
    if len(self.strokes) > n:
      hit = self.strokes[-1]
      side = SIDES.index(hit["side"])
      feet = self.sole_sensors[side]
      hit["striker_sole_clearance_m"] = feet.sole_clearance(self.data).tolist()
      hit["striker_foot_on_floor"] = feet.feet_on_floor(self.data).tolist()
      if self.duel_legs is not None:
        from .court_turn import wrap, yaw_of

        torso = self.model.body(f"{SIDES[side]}/torso_link").id
        for label, body in (("pelvis", self.court.pelves[side]), ("torso", torso)):
          hit[f"striker_{label}_yaw_from_net_deg"] = float(
            np.rad2deg(wrap(yaw_of(self.data, body) - self.court.heading[side]))
          )
      hit["pelvis_xy"] = self.data.xpos[self.court.pelves, :2].tolist()
      self.strokes[-1]["planned_interception_xy"] = self.court.goals[
        self.court.planner.side
      ].tolist()
      self.strokes[-1]["desired_receiver_contact_xy"] = (
        self.court.planner.destination.tolist()
      )
      self.strokes[-1]["tactical_receiver_contact_xy"] = (
        self.court.planner.tactical_destination.tolist()
      )

  def run(self, controls):
    observed = np.empty(self.model.nu)
    for control in controls:
      if self.reason:
        break
      self.court.drive(self.data, observed)
      self.step(control)

  def prepare(self, ctrl, steps):
    command = ctrl.copy()
    for tick in range(steps):
      # Refresh the backswing after sustained walking has changed the racket
      # mounting frame. The final swing has its own 0.115 s contact rollout.
      if (
        tick
        and tick % 260 == 0
        and steps - tick >= 60
        and self.court.planner.side == self.judge.receiver.item()
      ):
        pl = self.court.planner
        command[:] = pl.prepare(self.data, pl.side, pl.arms[pl.side].hint)[-1]
      if self.reason:
        break
      self.court.drive(self.data, command)
      self.step(command)

  def missed_stroke(self, planner, side, allow_retry):
    p = self.data.qpos[self.bq : self.bq + 3].copy()
    hand = self.data.site_xpos[planner.arms[side].site]
    retry = allow_retry and planner.retry_interception(self.data, side)
    self.misses.append(
      dict(
        time_s=self.data.time - self.start,
        side=SIDES[side],
        shuttle_xyz=p.tolist(),
        racket_distance_m=float(np.linalg.norm(hand - p)),
        pelvis_xy=self.data.xpos[self.court.pelves[side], :2].tolist(),
        retry_selected=bool(retry),
        remaining_contact_point=planner.interception.tolist() if retry else None,
      )
    )
    return retry

  def motion_report(self):
    report = dict(
      pelvis_path_length_m=self.distance.tolist(),
      depth_range_m=(self.max_xy - self.min_xy)[:, 0].tolist(),
      lateral_range_m=(self.max_xy - self.min_xy)[:, 1].tolist(),
      terminal_shuttle_xyz=self.data.qpos[self.bq : self.bq + 3].tolist(),
      miss_diagnostics=self.misses,
      pelvis_min_xy=self.min_xy.tolist(),
      pelvis_max_xy=self.max_xy.tolist(),
      pelvis_xy_10hz=self.samples,
    )
    if self.turn_path:
      a = np.asarray(self.turn_path)
      report["turn_motion"] = {
        "columns": [
          "seconds",
          "near_yaw_deg",
          "far_yaw_deg",
          "near_goal_deg",
          "far_goal_deg",
        ],
        "path_50hz": self.turn_path,
        "peak_yaw_deg": np.abs(a[:, 1:3]).max(axis=0).tolist(),
        "peak_goal_deg": np.abs(a[:, 3:5]).max(axis=0).tolist(),
      }
    if self.duel_legs is not None:
      from .gait_measurement import gait_report
      from .leg_measurement import summarize

      data = self.duel_legs.arrays()
      trace_path = getattr(self.court, "duel_leg_trace_path", None)
      if trace_path is not None:
        np.savez_compressed(trace_path, **data)
      measured = summarize(data, terminal_reason=self.reason)["sides"]
      report["duel_legs"] = {
        name: dict(
          step_m=[
            e["step_m"]
            for e in measured[name]["complete_swings"]
            if e["kind"] == "step"
          ],
          knee_excursion_deg=[
            e["knee_excursion_deg"]
            for e in measured[name]["complete_swings"]
            if e["kind"] == "step"
          ],
          bilateral_jumps=len(measured[name]["bilateral_jumps"]),
          gait=gait_report(data, SIDES.index(name), measured[name]),
        )
        for name in SIDES
      }
    return report


class FullCourt(CooperativeCourt):
  match_class = MobileMatch

  def __init__(
    self,
    hands=("left", "right"),
    weights_dir=WEIGHTS,
    gait_priors=None,
    serve="standard",
    fast_approach=False,
  ):
    if serve not in (
      "standard",
      "rear-left",
      "rear-right",
      "front-left",
      "front-right",
    ):
      raise ValueError("Unknown serve curriculum")
    self.serve = serve
    self.fast_approach = fast_approach
    self.start_at_base = False
    self.feed_time = None
    super().__init__(hands, exchange="sustained")
    self.exchange = "fullcourt"
    self.walkers = [G1Footwork(self.model, side, weights_dir) for side in SIDES]
    self.pelves = [w.pelvis for w in self.walkers]
    self.goals = np.zeros((2, 2))
    self.commands = np.zeros((2, 3))
    self.next_command = 0.0
    self.arrival_time = np.inf
    self.active_receiver = None
    self.heading = (0.0, np.pi)
    self.turning = None
    self.turn_live = False
    self.speed_limits = np.ones(2)
    self.recovery_depth = np.full(2, 2.8)
    self.recovery_gain = np.full(2, 0.18)
    self.height = np.full(2, 0.74)
    self.gait_source = (
      Path(gait_priors)
      if gait_priors
      else WEIGHTS.parents[1] / "athlete_data/footwork_priors.json"
    )
    self.gait = None
    self.gait_provenance = {}
    self.initial_receiver = 0

  def set_athletes(self, profiles):
    if not profiles:
      return
    for i, profile in enumerate(profiles):
      priors = profile.motor.get("footwork")
      if priors is None:
        if self.gait is None:
          self.gait = json.loads(self.gait_source.read_text())["train"]
        priors = self.gait[profile.name]
        self.gait_provenance[profile.name] = str(self.gait_source)
      else:
        self.gait_provenance[profile.name] = "athlete checkpoint"

      self.speed_limits[i] = np.clip(
        0.72 * priors["movement_speed_mps"]["p50"], 0.75, 1.15
      )
      self.recovery_gain[i] = np.clip(
        0.16 * priors["recovery_inward_speed_mps"]["p50"], 0.11, 0.26
      )
      # The broadcast views differ in court depth. Shrink their projected
      # depth estimates toward one shared physical ready position.
      self.recovery_depth[i] = 2.8 + 0.15 * (priors["base_xy_m"][1] - 3.7)

  def drive(self, data, ctrl):
    if data.time + 1e-8 >= self.next_command:
      for i, w in enumerate(self.walkers):
        limit = self.speed_limits[i]
        if self.fast_approach and self.active_receiver == i:
          dx = self.goals[i] - data.xpos[self.pelves[i], :2]
          d = np.linalg.norm(dx)
          # The walking controller needs up to 0.70 m to brake from a fast
          # backward run. Reserve that distance, even on a feasible intercept.
          if d > 0.70 and self.arrival_time - data.time > 0.30:
            limit += min(2.05 - limit, 1.6 * (d - 0.70))
        heading, yaw_limit = (
          self.turning.command(self, data, i)
          if self.turning is not None
          else (self.heading[i], 0.95)
        )
        if hasattr(self.turning, "translation_scale"):
          limit *= self.turning.translation_scale(self, data, i, heading)
        self.commands[i] = w.command_to(
          data,
          self.goals[i],
          heading,
          max_yaw_rate=yaw_limit,
          speed=limit,
          lateral_speed=0.80 * limit,
        )
      if self.active_receiver is not None:
        side = self.active_receiver
        eta = self.arrival_time - data.time
        error = np.linalg.norm(data.xpos[self.pelves[side], :2] - self.goals[side])
        if eta < 0.23 and error < 0.25:
          self.commands[side, :] = 0.0
        elif eta < 0.28 and error < 0.42:
          self.commands[side, :2] *= np.clip(eta / 0.28, 0.30, 1)
      self.next_command = data.time + CONTROL_DT
    for i, w in enumerate(self.walkers):
      w.apply(data, self.commands[i], ctrl, height=self.height[i])

  def set_initial_receiver(self, side):
    self.initial_receiver = side

  def feed_xy(self, receiver):
    side_sign = 2 * receiver - 1
    depth = 5.05 if self.serve.startswith("rear") else 1.15
    wing = 1 if self.serve.endswith("right") else -1
    return np.array([side_sign * depth, side_sign * wing * 1.2])

  def serve_velocity(self, side, origin, velocity):
    if self.serve == "standard":
      return origin, velocity
    sign = 2 * side - 1
    # Keep the quadrant reproducible while varying depth, width, release
    # height and hang time across seeds using the initial serve sampling.
    lateral_jitter = 0.60 * velocity[1]
    depth_jitter = 0.16 * (abs(velocity[0]) - 8.3) / 0.9
    release_jitter = origin[2] - 1.825
    target = np.r_[
      self.feed_xy(side) + [sign * depth_jitter, lateral_jitter], 1.29 + release_jitter
    ]
    # The shuttle is released exactly once. Correcting this simulated
    # initial serve uses only throw velocity, never subsequent ball state.
    origin = np.array([-sign * 1.25, 0.35 * target[1], 2.1 + release_jitter])
    travel_time = 1.25 if self.serve.startswith("rear") else 0.78
    if self.start_at_base:
      # A lofted opening feed gives a centrally positioned receiver time to move.
      travel_time = 1.52 if self.serve.startswith("rear") else 1.40
    if self.feed_time is not None:
      travel_time = self.feed_time
    seconds = travel_time + 0.065 * (velocity[2] - 1.4) / 0.65
    return origin, launch_velocity(self.planner.shuttle, origin, target, seconds)

  def settle(self, data):
    self.settling = True
    self.active_receiver = None
    self.arrival_time = np.inf
    for w in self.walkers:
      w.reset()
    for _ in range(round(0.50 / PHYSICS_DT)):
      for w in self.walkers:
        w.apply(data, (0, 0, 0), data.ctrl)
      mujoco.mj_step(self.model, data)
    self.height.fill(0.74)
    self.goals = data.xpos[self.pelves, :2].copy()
    self.next_command = data.time
    if self.serve != "standard":
      # Walk to the randomized-play start poses under foot contact before
      # feeding. Store this separately from running distance during the rally.
      for side in range(2):
        sign = 1 - 2 * side
        if self.start_at_base or side != self.initial_receiver:
          self.goals[side] = [-sign * 2.7, 0.0]
          continue
        point = self.feed_xy(side)
        self.goals[side] = point - self.planner._pelvis_offset(side)
        self.goals[side, 0] += sign * (0.56 if self.serve.startswith("rear") else -0.42)
        self.goals[side, 1] -= np.sign(point[1]) * 0.22
      for _ in range(round(9.0 / PHYSICS_DT)):
        self.drive(data, data.ctrl)
        mujoco.mj_step(self.model, data)
      self.goals = data.xpos[self.pelves, :2].copy()
    self.settling = False


class MovingStrokePlanner(StrokePlanner):
  """Choose a reachable live interception, then roll out the complete strike."""

  def __init__(self, court, *args, reach=0.40, **kwargs):
    super().__init__(court, *args, **kwargs)
    court.planner = self
    court.set_athletes(self.profiles)
    self.spatial = []
    for profile in self.profiles or ():
      state = getattr(profile, "spatial", None)
      policy = (
        SpatialPolicy(state)
        if state
        else SpatialPolicy.load(
          court.gait_source.parent / "spatial_policy.json", profile.name
        )
      )
      self.spatial.append(policy)
    self.receiver_zone = None
    self.reach = reach
    self.max_stroke_speed = 10.5
    self.launch_cache = {}
    if reach is not None and reach < 0:
      raise ValueError("Reach distance must be nonnegative")
    self.preview = mujoco.MjData(self.model)
    self.target_x = 2.05
    self.side = 0
    self.schedules = {}
    self.destination = np.zeros(2)
    self.tactical_destination = np.zeros(2)

  def target_distance(self, side):
    return self.target_x

  def receiver_y(self, side):
    return self.destination[1]

  def _pelvis_offset(self, side):
    sign = 1 - 2 * side
    return np.array([sign * 0.40, -sign * self.arms[side].handed * 0.34])

  def contact_lateral(self, data, side, point):
    if self.court.turn_live and self.court.turning.oriented(side):
      pelvis = self.court.pelves[side]
      relative = point - data.xpos[pelvis]
      return self.arms[side].handed * np.dot(
        relative, data.xmat[pelvis].reshape(3, 3)[:, 1]
      )
    relative_y = point[1] - data.xpos[self.court.pelves[side], 1]
    return (1 - 2 * side) * self.arms[side].handed * relative_y

  def choose_intent(self, data, side, point, lateral, speed, history, rng):
    policy = self.spatial[side]
    sign = 1 - 2 * side
    a, b = data.xpos[[self.court.pelves[side], self.court.pelves[1 - side]], :2]
    own = np.array([-sign * a[1], abs(a[0])])
    opp = np.array([sign * b[1], abs(b[0])])
    families, regions, weight, chosen = self.select_role_intent(
      policy, own, opp, side, point, lateral, speed, history, rng
    )
    fi = FAMILIES.index(chosen.family)
    # The broadcast head labels the outgoing line. The spatial head estimates
    # the receiver's feet. Convert the latter into representative contact lanes
    # and condition on the sampled line before selecting a zone.
    contact_lanes = np.array(
      [
        sign * policy.receiver_xy_m(i, 1)[0] + self._pelvis_offset(1 - side)[1]
        for i in range(3)
      ]
    )
    straight = point[1]
    cross = (
      -point[1] if abs(point[1]) >= 0.35 else -sign * self.arms[side].handed * 0.70
    )
    target_lane = {"straight": straight, "middle": 0.0, "cross": cross}[
      chosen.direction
    ]
    lane_weight = 0.18 + 0.82 * np.exp(
      -0.5 * ((contact_lanes - target_lane) / 0.60) ** 2
    )
    probs = (regions[fi] * lane_weight[:, None]).ravel()
    probs = probs / probs.sum()
    lane, depth = np.unravel_index(rng.choice(9, p=probs), (3, 3))
    right, away = policy.receiver_xy_m(lane, depth)
    self.receiver_zone = np.array([sign * away, sign * right])
    self.observation.update(
      spatial_head="next_receiver_ankle_zone",
      own_right_depth_m=own.tolist(),
      opponent_right_depth_m=opp.tolist(),
      spatial_family_probability=families.tolist(),
      spatial_family_multiplier=weight.tolist(),
      spatial_region_given_family=regions[fi].ravel().tolist(),
      selected_line_contact_target_y_m=float(target_lane),
      spatial_region_given_family_line=probs.tolist(),
      receiver_zone_lane_depth=[int(lane), int(depth)],
      predicted_receiver_feet_xy=self.receiver_zone.tolist(),
    )
    return chosen

  def select_role_intent(
    self, policy, own, opp, side, point, lateral, speed, history, rng
  ):
    families, regions = policy.probabilities(own, opp, history[0] if history else None)
    weight = np.clip(families / policy.family_prior, 0.35, 3.0) ** 0.4
    chosen = self.profiles[side].decide(
      lateral,
      point[2],
      speed,
      history,
      rng,
      rear_court=abs(point[0]) >= HALF_LENGTH * 2 / 3,
      family_weights=weight,
    )
    return families, regions, weight, chosen

  def retry_interception(self, data, side):
    if (2 * side - 1) * data.qpos[self.bq] <= 0.25 or data.qpos[self.bq + 2] < 0.80:
      return False
    self.schedules.clear()
    self.launch_cache.clear()
    return self.select_interception(data, side, earliest=0.065, retry=True)

  def select_interception(self, data, side, earliest=0.0, retry=False):
    sign = 1 - 2 * side
    self.free.qpos[:] = data.qpos[self.bq : self.bq + 7]
    self.free.qvel[:] = data.qvel[self.bv : self.bv + 6]
    pelvis = data.xpos[self.court.pelves[side], :2]
    aim = pelvis + self._pelvis_offset(side)
    choices = []
    horizon = max(1.60, (self.court.feed_time or 0.0) + 0.25)
    for step in range(round(horizon / 0.01)):
      t = step * 0.01
      p = self.free.qpos[:3].copy()
      if p[2] < 0.4:
        break
      if t >= earliest and -sign * p[0] > 0.25 and 0.65 < p[2] < 2.0:
        delta = np.abs(p[:2] - aim)
        # A new planted step takes time; a short residual is handled by the arm.
        speed = [1.20, 0.94] if self.court.fast_approach else [0.63, 0.54]
        excess = np.maximum(delta - np.asarray(speed) * max(t - 0.20, 0), 0)
        score = (
          3 * excess[0] ** 2
          + 2 * excess[1] ** 2
          + 2.4 * (p[2] - STRIKE_Z) ** 2
          + 0.05 * delta.dot(delta)
        )
        if not retry or (t < 0.34 and np.linalg.norm(excess) < 0.53):
          choices.append((score, t, p))
      mujoco.mj_step(self.shuttle, self.free, nstep=20)
    if retry and not choices:
      return False
    if choices:
      _, intercept_time, self.interception = min(choices, key=lambda v: v[0])
    else:
      intercept_time, self.interception = t, self.free.qpos[:3].copy()
    self.court.active_receiver = (
      side if self.reach is not None or self.court.fast_approach else None
    )
    self.court.arrival_time = data.time + intercept_time
    offset = self._pelvis_offset(side)
    if self.court.turn_live and not retry and hasattr(self.court.turning, "begin"):
      self.court.turning.begin(
        self.court, data, side, self.interception, intercept_time, offset
      )
    if self.court.turning is not None:
      offset = self.court.turning.intercept_offset(
        self.court, data, side, self.interception, intercept_time, offset
      )
    self.court.goals[side] = self.interception[:2] - offset
    self.court.goals[side, 0] = -sign * np.clip(
      -sign * self.court.goals[side, 0], 0.5, HALF_LENGTH - 0.2
    )
    self.court.goals[side, 1] = np.clip(
      self.court.goals[side, 1], -HALF_WIDTH + 0.12, HALF_WIDTH - 0.12
    )
    return True

  def start_turn(self, data, side, previous, rng):
    self.side = side
    self.schedules = {}
    self.launch_cache.clear()
    sign = 1 - 2 * side
    self.select_interception(data, side)
    # The off-ball defender sees the incoming shuttle and both positions.
    # A deep, stretched stroke leaves the forecourt open. Move to cover it
    # during the other swing; use no private sampled intent from the hitter.
    remote = data.xpos[self.court.pelves[1 - side], :2]
    recovery = np.array([sign * self.court.recovery_depth[1 - side], 0.0])
    step = self.court.recovery_gain[1 - side]
    if self.reach is None:
      depth = abs(self.interception[0])
      front_cover = np.clip((depth - 3.3) / 1.7, 0, 1)
      recovery[0] = sign * ((1 - front_cover) * abs(recovery[0]) + front_cover * 1.85)
      recovery[1] = front_cover * 0.45 * self.interception[1]
      step = 1.15
    self.court.goals[1 - side] = remote + np.clip(recovery - remote, -step, step)
    super().start_turn(data, side, previous, rng)
    self.court.height.fill(0.74)
    if self.intent:
      self.court.height[side] -= 0.25 * self.intent.knee_bias
    family = self.intent.family if self.intent else "clear"
    line = self.intent.direction if self.intent else "straight"
    # Nominal receiving contact depth is shorter than the following floor landing.
    depth = {
      "clear": 5.35,
      "lift": 5.10,
      "smash": 3.20,
      "drive": 4.00,
      "net": 0.85,
      "drop": 1.25,
      "block": 1.70,
    }[family]
    lane = (
      np.sign(self.interception[1])
      if abs(self.interception[1]) > 0.12
      else -sign * self.arms[side].handed
    )
    lane = 0.0 if line == "middle" else (lane if line == "straight" else -lane)
    self.tactical_destination = (
      self.receiver_zone + self._pelvis_offset(1 - side)
      if self.receiver_zone is not None
      else np.array([sign * depth, lane * (HALF_WIDTH - 0.40)])
    )
    self.tactical_destination[0] = sign * np.clip(
      sign * self.tactical_destination[0], 0.6, HALF_LENGTH - 0.30
    )
    self.tactical_destination[1] = np.clip(
      self.tactical_destination[1], -HALF_WIDTH + 0.12, HALF_WIDTH - 0.12
    )
    ready = remote + self._pelvis_offset(1 - side)
    delta = self.tactical_destination - ready
    if self.reach is not None:
      delta *= min(1.0, self.reach / max(np.linalg.norm(delta), 1e-9))
    self.destination = ready + delta
    self.target_x = float(np.clip(sign * self.destination[0], 0.6, HALF_LENGTH - 0.45))
    self.destination[0] = sign * self.target_x
    span = abs(self.destination[0] - self.interception[0])
    self.max_stroke_speed = 6.0 if abs(span - 4.10) < 0.8 else 10.5

  def intercept(self, data, side):
    free = self.free
    free.qpos[:] = data.qpos[self.bq : self.bq + 7]
    free.qvel[:] = data.qvel[self.bv : self.bv + 6]
    sign = 1 - 2 * side
    self.predicted_net_height = None
    horizon = max(2.0, (self.court.feed_time or 0.0) + 0.25)
    for ticks in range(0, round(horizon / PHYSICS_DT), 5):
      if self.predicted_net_height is None and sign * free.qpos[0] <= 0:
        self.predicted_net_height = float(free.qpos[2])
      if sign * (free.qpos[0] - self.interception[0]) <= 0 or free.qpos[2] < 0.15:
        return ticks * PHYSICS_DT, free.qpos[:3].copy(), free.qvel[:3].copy()
      mujoco.mj_step(self.shuttle, free, nstep=5)
    return horizon, free.qpos[:3].copy(), free.qvel[:3].copy()

  def outgoing(self, side, point):
    sign = 1 - 2 * side
    vector = super().outgoing(side, point)
    span = abs(self.destination[0] - point[0]) - 4.10
    vector[0] += sign * 2.65 * span
    vector[2] += 0.55 * span
    rhythm = (
      self.profiles[side].motor.get("rhythm")
      if self.profiles and self.reach is None
      else None
    )
    if abs(span) < 0.8 and not rhythm:
      return vector
    key = tuple(np.round(point / 0.04).astype(int))
    if key not in self.launch_cache:
      target = np.r_[
        self.destination, self.intent.receive_height if self.intent else STRIKE_Z
      ]
      distance = np.linalg.norm(target[:2] - point[:2])
      clearance = self.intent.crossing_height if self.intent else 1.95
      duration = np.clip(
        0.78 + 0.065 * (distance - 4.10) + 0.36 * (clearance - 1.94), 0.68, 1.27
      )
      if rhythm and self.intent:
        family = rhythm["families"][self.intent.family]
        # Human timings lack a precise travelled 3D distance. Use a partially
        # pooled tempo relative to the feasible robot flight solution.
        duration *= np.sqrt(family["seconds"] / rhythm["median_all"])
        duration = np.clip(duration, 0.62, 1.48)
      self.launch_cache[key] = launch_velocity(self.shuttle, point, target, duration)
    return self.launch_cache[key]

  def arm_preparation(self, data, side, flight, point, incoming, hint):
    self.strike_eta = flight
    return super().arm_preparation(data, side, flight, point, incoming, hint)

  def preview_drive(self, data, controls):
    mujoco.mj_copyData(self.preview, self.model, data)
    walkers = self.court.walkers
    saved = [w.snapshot() for w in walkers]
    next_cmd = self.court.next_command
    commands = self.court.commands.copy()
    for ctrl in controls:
      self.court.drive(self.preview, ctrl)
      self.preview.ctrl[:] = ctrl
      mujoco.mj_step(self.model, self.preview)
    for w, state in zip(walkers, saved, strict=True):
      w.restore(state)
    self.court.next_command = next_cmd
    self.court.commands[:] = commands

  def basis(self, data, side, point, normal, speed):
    self.contact_xyz = point.copy()
    # IK on the current torso can miss a ball while the base is braking. The
    # contact rollout still starts from the measured state. Only the arm IK
    # uses the predicted mounting frame at impact.
    root = self.model.joint(f"{SIDES[side]}/floating_base_joint").dofadr[0]
    moving = (
      np.linalg.norm(data.qvel[root : root + 2]) > 0.16
      or np.linalg.norm(data.qvel[root + 3 : root + 6]) > 0.60
    )
    if moving and (
      self.reach is not None
      or (self.court.turn_live and self.court.turning.oriented(side))
      or getattr(self.court, "predict_intercept_pose", False)
    ):
      n = max(1, round(min(self.strike_eta, 0.145) / PHYSICS_DT))
      held = np.broadcast_to(data.ctrl, (n, self.model.nu)).copy()
      self.preview_drive(data, held)
      return super().basis(self.preview, side, point, normal, speed)
    return super().basis(data, side, point, normal, speed)

  def choose(self, data, side, basis, time_to_hit, prior=None, verbose=False):
    # Build the lower-body schedule from a full-physics preview at 50 Hz.
    # Candidates and the chosen strike execute the same actuator targets until
    # the next control horizon. The live policy continues from measured state.
    nominal = super().controls(side, basis, np.zeros((1, 6)), time_to_hit)[0]
    self.preview_drive(data, nominal)
    self.schedules[(id(basis), len(nominal))] = (basis, nominal)
    # Avoid thousands of duplicate rollouts for a ball several metres beyond
    # both the measured and predicted free-base shoulder. A physical probe
    # still supplies the missed-stroke telemetry and the robot keeps moving.
    arm_origin = self.model.body(
      f"{SIDES[side]}/{self.court.hands[side]}_shoulder_pitch_link"
    ).id
    closest = min(
      np.linalg.norm(state.xpos[arm_origin] - self.contact_xyz)
      for state in (data, self.preview)
    )
    if closest > 1.55:
      params = np.zeros(6) if prior is None else prior
      losses, flights = self.predict(data, side, basis, params[None], time_to_hit)
      return params, flights[0], float(losses[0])
    return super().choose(data, side, basis, time_to_hit, prior, verbose)

  def controls(self, side, basis, params, time_to_hit):
    controls = super().controls(side, basis, params, time_to_hit)
    slot = self.schedules.get((id(basis), controls.shape[1]))
    if slot is not None:
      for w in self.court.walkers:
        controls[:, :, w.actuators] = slot[1][:, w.actuators]
    return controls

  def repair_contact(self, data, side, basis, flight, params, info, loss, prior):
    """Try fresh face normals when a struck trajectory leaves the receiver."""
    if (self.reach is None and not getattr(self.court, "duel_repair_face", False)) or (
      info[1] and np.linalg.norm(info[2:4]) < 0.28 and info[6] > 1.58
    ):
      return basis, params, info, loss
    neutral_hint = self.arms[side].hint.copy()
    _, point, incoming, normal, speed, _ = self.prepare_at_time(
      data, side, flight, neutral_hint
    )
    sign = 1 - 2 * side
    if not info[0]:
      return basis, params, info, loss
    heading_sign = sign * self.arms[side].handed
    # Compare virtual post-contact trajectories with the receiving plane in
    # the forward model and change the swing face. No real shuttle is edited.
    y_miss = info[2] * heading_sign if info[1] else 0.0
    z_miss = info[3] if info[1] else -0.5
    correction = np.array(
      [0.0, -np.clip(0.23 * y_miss, -0.4, 0.4), -np.clip(0.23 * z_miss, -0.27, 0.27)]
    )
    if not info[1] or info[6] < 1.56:
      correction[2] = max(0.17, correction[2])
    for gain in (0.75, 1.55):
      face = normal + gain * correction
      face /= np.linalg.norm(face)
      alt = self.basis(
        data,
        side,
        point,
        face,
        np.clip(speed * (1.12 if not info[1] else 0.97), 2.2, self.max_stroke_speed),
      )
      candidate, outcome, error = self.choose(data, side, alt, flight, prior=prior)
      if error < loss:
        basis, params, info, loss = alt, candidate, outcome, error
      if info[1] and np.linalg.norm(info[2:4]) < 0.24 and info[6] > 1.58:
        break
    return basis, params, info, loss

  def acceptable(self, loss, flight):
    return bool(
      flight[1]
      and np.linalg.norm(flight[2:4]) < 0.10
      and flight[6] > 1.60
      and loss < 0.045
    )


def main():
  root = WEIGHTS.parent
  parser = argparse.ArgumentParser(description=__doc__)
  default_profiles = root / "athletes_fullcourt"
  if not (default_profiles / "lee_chong_wei.json").is_file():
    default_profiles = root / "athletes_expanded"
  parser.add_argument("--profiles", type=Path, default=default_profiles)
  parser.add_argument(
    "--stroke-model", type=Path, default=root / "g1_cooperative_stroke.npz"
  )
  parser.add_argument("--seed", type=int, default=8201)
  parser.add_argument(
    "--serve",
    choices=("standard", "rear-left", "rear-right", "front-left", "front-right"),
    default="standard",
  )
  parser.add_argument("--seconds", type=float, default=20.0)
  parser.add_argument("--workers", type=int, default=12)
  parser.add_argument(
    "--reach",
    type=float,
    default=0.4,
    help="Cooperative maximum lead in metres; 0 uses unrestricted tactical targets",
  )
  parser.add_argument("--output", type=Path)
  parser.add_argument("--video", type=Path)
  parser.add_argument("--verbose", action="store_true")
  a = parser.parse_args()
  court = FullCourt(serve=a.serve)
  profiles = [
    PlayerStyle.load(a.profiles / (name + ".json"))
    for name in ("lin_dan", "lee_chong_wei")
  ]
  with MovingStrokePlanner(
    court, a.workers, StrokeModel.load(a.stroke_model), profiles, reach=a.reach or None
  ) as planner:
    result = play_match(
      court, planner, a.seed, a.seconds, record=bool(a.video), verbose=a.verbose
    )
  result["cooperative_lead_limit_m"] = a.reach or None
  result["serve_curriculum"] = a.serve
  result["gait_priors"] = court.gait_provenance
  result["recovery_depth_m"] = court.recovery_depth.tolist()
  result["body_speed_limits_mps"] = court.speed_limits.tolist()
  if a.video:
    from .recording import write_video

    frames = result.pop("frames")
    write_video(court, frames, a.video, profiles, result["strokes"])
  if a.output:
    a.output.write_text(json.dumps(result, indent=2) + "\n")
  print(
    {
      k: v
      for k, v in result.items()
      if k in ("seed", "seconds", "hits", "returns", "reason", "pelvis_path_length_m")
    },
    flush=True,
  )


if __name__ == "__main__":
  main()
