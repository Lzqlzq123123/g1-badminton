"""Singles match scoring and a racket-delivered G1 service from a stationary drop."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .cooperative import CooperativeCourt
from .curved_net import curved_model, net_top
from .scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT, SIDES
from .stroke import StrokePlanner, state_of

# Era rules requested for these historical players.
SCORING_SOURCE = "https://system.bwfbadminton.com/documents/folder_1_81/Regulations/Simplified-Rules/Simplified%20Rules%20of%20Badminton%20-%20Dec%202015.pdf"
SERVICE_SOURCE = "https://worldbadminton.com/laws/documents/bwfLaws2018.pdf"


@dataclass
class SinglesScore:
  """Player identities keep their points when the physical court ends change."""

  server: int = 0
  points: list = field(default_factory=lambda: [0, 0])
  games: list = field(default_factory=lambda: [0, 0])
  ends: list = field(default_factory=lambda: [0, 1])
  game_scores: list = field(default_factory=list)
  third_midgame_change: bool = False

  @property
  def winner(self):
    return next((i for i, n in enumerate(self.games) if n == 2), None)

  def point(self, winner):
    if winner not in (0, 1) or self.winner is not None:
      raise ValueError("Point requires a live game and a valid player")
    self.points[winner] += 1
    self.server = winner
    if self.points[winner] >= 21 and (
      self.points[winner] - self.points[1 - winner] >= 2 or self.points[winner] == 30
    ):
      self.game_scores.append(self.points.copy())
      self.games[winner] += 1
      if self.winner is None:
        self.ends.reverse()
        self.points = [0, 0]
    elif (
      len(self.game_scores) == 2
      and not self.third_midgame_change
      and self.points[winner] == 11
    ):
      self.ends.reverse()
      self.third_midgame_change = True


def service_court(xy, side, server_score, strict=False):
  """Both server and receiver occupy their own right court at an even score."""
  x, y = xy
  sign = 2 * side - 1
  depth = sign * x
  lateral = sign * y * (1 if server_score % 2 == 0 else -1)
  if strict:
    return bool(1.98 < depth < HALF_LENGTH and 0 < lateral < HALF_WIDTH)
  return bool(1.98 <= depth <= HALF_LENGTH and 0 <= lateral <= HALF_WIDTH)


def floor_winner(last_hitter, xy, crossed, service=False, server_score=0):
  receiver = 1 - last_hitter
  in_court = (
    abs(xy[0]) <= HALF_LENGTH
    and abs(xy[1]) <= HALF_WIDTH
    and (2 * receiver - 1) * xy[0] > 0
  )
  if service:
    in_court = in_court and service_court(xy, receiver, server_score)
  return last_hitter if crossed and in_court else receiver


class ServiceStroke(StrokePlanner):
  def outgoing(self, side, point):
    return self.desired_velocity

  def service_controls(self, data, side, basis, seconds, score):
    # Check a small family of physically realised arm motions from the current
    # drop. Rank legal landings by the receiver's reachable contact position.
    seed = np.array([0.007, 0.015, 0.020, 0.021, -0.146, -0.057])
    noise = np.random.default_rng(2731).normal(size=(26, 6)) * [
      0.012,
      0.014,
      0.014,
      0.060,
      0.070,
      0.11,
    ]
    params = np.vstack([np.zeros(6), seed, 0.6 * seed, 1.4 * seed, seed + noise])
    controls = self.controls(side, basis, params, seconds)
    states, sensors = self.pool.rollout(
      self.model,
      self.work,
      state_of(self.model, data),
      controls,
      initial_warmstart=data.qacc_warmstart,
    )
    face = sensors[:, :, self.contact[side]] > 0
    starts = face[:, 0].astype(int) + np.count_nonzero(
      face[:, 1:] & ~face[:, :-1], axis=1
    )
    other = (sensors[:, :, self.any_contact] > 0) & ~face
    b = states[:, -1]
    state = np.column_stack(
      [
        np.zeros(len(b)),
        b[:, 1 + self.bq : 1 + self.bq + 7],
        b[:, 1 + self.model.nq + self.bv : 1 + self.model.nq + self.bv + 6],
      ]
    )
    flight, _ = self.pool.rollout(self.shuttle, self.flight_work, state, nstep=3300)
    sign = 1 - 2 * side
    x = flight[:, :, 1] * sign
    y = flight[:, :, 2]
    z = flight[:, :, 3]
    row = np.arange(len(b))
    net = (x >= 0).argmax(axis=1)
    floor = (z <= 0.013).argmax(axis=1)
    receiver = data.xpos[self.court.pelves[1 - side], :2]
    reach = (x >= abs(receiver[0]) - 0.50).argmax(axis=1)
    legal = np.array(
      [
        service_court([flight[i, j, 1], y[i, j]], 1 - side, score)
        for i, j in enumerate(floor)
      ]
    )
    legal &= (
      (starts == 1)
      & ~other.any(axis=1)
      & (floor > net)
      & (net > 0)
      & (z[row, net] > net_top(y[row, net], curved_model(self.model)) + 0.04)
    )
    target_y = receiver[1] + sign * self.arms[1 - side].handed * 0.36
    cost = (
      (z[row, reach] - 1.27) ** 2
      + (y[row, reach] - target_y) ** 2
      + 0.02 * (z[row, net] - 1.8) ** 2
    )
    cost += np.where(reach > 0, 0.0, 6.0) + np.where(legal, 0.0, 1000.0)
    chosen = int(np.argmin(cost))
    self.service_plan = dict(
      candidates=len(params),
      selected_residual=params[chosen].tolist(),
      predicted_diagonal_landing=bool(legal[chosen]),
      predicted_floor_xy_m=flight[chosen, floor[chosen], 1:3].tolist(),
    )
    return controls[chosen]


@dataclass
class ServeDelivery:
  data: object
  server: int
  release_time: float
  event: dict
  hit: dict | None
  fault: str
  frames: list = field(default_factory=list)


def _shuttle_top(model, data):
  """Upper extent of every physical cork and visible feather capsule at impact."""
  body = model.body("shuttle/shuttlecock").id
  geoms = np.flatnonzero(model.geom_bodyid == body)
  sphere = model.geom("shuttle/cork").id
  top = data.geom_xpos[sphere, 2] + model.geom_size[sphere, 0]
  for g in geoms:
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
      top = max(
        top,
        data.geom_xpos[g, 2]
        + abs(data.geom_xmat[g, 8]) * model.geom_size[g, 1]
        + model.geom_size[g, 0],
      )
  return float(top)


def launch_racket_serve(court, server, server_score, workers=1):
  """Return live MjData after a string strike, or the native observed service fault."""
  if not hasattr(court, "walkers"):
    return _drop_and_strike(court, server, server_score, workers)
  # The stationary service uses the same standing impedance as the G1 court.
  # Switch the 15 leg/waist servos per player back to walking gains on release.
  m = court.model
  axes = np.concatenate([w.actuators for w in court.walkers])
  kp = np.tile(np.r_[np.full(12, 640.0), np.full(3, 245.0)], 2)
  kd = np.tile(np.r_[np.full(12, 24.0), np.full(3, 10.5)], 2)
  old = (
    m.actuator_gainprm[axes, 0].copy(),
    m.actuator_biasprm[axes, 1:3].copy(),
    m.actuator_ctrlrange[axes].copy(),
  )
  try:
    m.actuator_gainprm[axes, 0] = kp
    m.actuator_biasprm[axes, 1:3] = np.column_stack([-kp, -kd])
    m.actuator_ctrlrange[axes] = (
      m.jnt_range[m.actuator_trnid[axes, 0]] + m.actuator_forcerange[axes] / kp[:, None]
    )
    return _drop_and_strike(court, server, server_score, workers)
  finally:
    (
      m.actuator_gainprm[axes, 0],
      m.actuator_biasprm[axes, 1:3],
      m.actuator_ctrlrange[axes],
    ) = old


def _drop_and_strike(court, server, server_score, workers):
  if server not in (0, 1) or server_score < 0:
    raise ValueError("Invalid service side or score")
  m = court.model
  d = court.new_data()
  sign = 1 - 2 * server
  arm_side = SIDES[server]
  for side, name in enumerate(SIDES):
    root = m.joint(name + "/floating_base_joint").qposadr[0]
    d.qpos[root : root + 2] = [
      (2 * side - 1) * 2.8,
      (2 * side - 1) * (0.70 if server_score % 2 == 0 else -0.70),
    ]
  server_root = m.joint(arm_side + "/floating_base_joint").qposadr[0]
  with ServiceStroke(court, workers=workers) as p:
    arm = p.arms[server]
    # Yaw the initial stance towards the diagonal box, then solve the underhand
    # arm motion in the measured floating-base frame. The shuttle is released
    # after the pose is reached, under gravity with zero linear/angular velocity.
    reference_y = -sign * arm.handed * 1.88
    theta = np.arctan2(-2 * d.qpos[server_root + 1], sign * 4.9) - np.arctan2(
      reference_y, sign * 4.9
    )
    yaw = (0 if server == 0 else np.pi) + theta
    d.qpos[server_root + 3 : server_root + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    rotation = np.array(
      [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    p.desired_velocity = np.r_[
      rotation @ [sign * 8.6, -sign * arm.handed * 1.925], 5.65
    ]
    mujoco.mj_forward(m, d)
    mujoco.mj_step(m, d, nstep=500)
    origin = d.xpos[court.pelves[server], :2].copy()
    strike_time = 0.115
    impact = np.r_[origin + rotation @ [sign * 0.47, -sign * arm.handed * 0.36], 0.96]
    prep = p.arm_preparation(
      d, server, strike_time, impact, np.array([0.0, 0.0, -1.10]), None
    )
    d.ctrl[:] = prep[-1]
    mujoco.mj_step(m, d, nstep=700)
    feet = np.array(
      [
        [m.body(f"{side}/{leg}_ankle_roll_link").id for leg in ("left", "right")]
        for side in SIDES
      ]
    )
    feet_start = d.xpos[feet, :2].copy()
    feet_legal = all(
      service_court(xy, side, server_score, strict=True)
      for side in range(2)
      for xy in feet_start[side]
    )
    release = np.r_[impact[:2], impact[2] + 0.5 * 9.81 * strike_time**2]
    d.qpos[p.bq : p.bq + 7] = [*release, 1, 0, 0, 0]
    d.qvel[p.bv : p.bv + 6] = 0
    mujoco.mj_forward(m, d)
    release_time = float(d.time)
    event = dict(
      type="native_racket_service",
      server=arm_side,
      receiver=SIDES[1 - server],
      server_score=int(server_score),
      service_court="right" if server_score % 2 == 0 else "left",
      release_position=release.tolist(),
      release_velocity=[0.0, 0.0, 0.0],
      feet_inside_diagonal_boxes=feet_legal,
    )
    _, pt, _, normal, speed, _ = p.prepare_at_time(d, server, strike_time, arm.hint)
    basis = p.basis(d, server, pt, normal, speed)
    trajectory = p.service_controls(d, server, basis, strike_time, server_score)
    event["physical_candidate_search"] = p.service_plan
    sensors = [m.sensor(s + "_contact").adr[0] for s in (*SIDES, "any", "floor", "net")]
    hit = None
    frames = [(d.qpos.copy(), 0, 0)]
    floor_geom = m.geom("floor").id
    feet_supported = True
    max_drift = 0.0
    for tick in range(round(0.65 / PHYSICS_DT)):
      d.ctrl[:] = trajectory[tick] if tick < len(trajectory) else court.ready
      before = d.qvel[p.bv : p.bv + 3].copy()
      mujoco.mj_step(m, d)
      if hit is None:
        pairs = d.contact.geom
        floor_others = np.r_[
          pairs[pairs[:, 0] == floor_geom, 1], pairs[pairs[:, 1] == floor_geom, 0]
        ]
        feet_supported &= np.isin(feet, m.geom_bodyid[floor_others]).all()
        max_drift = max(
          max_drift, float(np.linalg.norm(d.xpos[feet, :2] - feet_start, axis=-1).max())
        )
      near, far, any_touch, floor, net = d.sensordata[sensors] > 0
      face = (near, far)[server]
      if tick % 40 == 39:
        frames.append((d.qpos.copy(), int(hit is not None or face), 0))
      if face and hit is None:
        pos = d.qpos[p.bq : p.bq + 3].copy()
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, arm.site, velocity, 0)
        hit = dict(
          kind="service",
          time=round(d.time - release_time, 5),
          side=arm_side,
          position=pos.tolist(),
          flight_apex_height_m=float(pos[2]),
          racket_speed=float(np.linalg.norm(velocity[3:])),
          elbow_angle_rad=float(d.qpos[arm.q[3]]),
          all_feet_supported_to_contact=bool(feet_supported),
          incoming_velocity=before.tolist(),
          first_contact_velocity=d.qvel[p.bv : p.bv + 3].tolist(),
          whole_shuttle_top_m=_shuttle_top(m, d),
          max_ankle_displacement_m=max_drift,
        )
      if hit is not None and not face:
        hit["outgoing_velocity"] = before.tolist()
        fault = (
          "server_foot_position"
          if not (feet_legal and feet_supported)
          else "service_too_high"
          if hit["whole_shuttle_top_m"] >= 1.15
          else "service_not_upward"
          if before[2] <= 0
          else ""
        )
        return ServeDelivery(d, server, release_time, event, hit, fault, frames)
      if (any_touch and not face) or floor or net:
        return ServeDelivery(
          d, server, release_time, event, hit, "service_missed_or_body_contact"
        )
    return ServeDelivery(d, server, release_time, event, hit, "no_racket_contact")


def floor_contact_xyz(model, data):
  floor, cork = model.geom("floor").id, model.geom("shuttle/cork").id
  geoms = data.contact.geom
  contacts = ((geoms[:, 0] == floor) & (geoms[:, 1] == cork)) | (
    (geoms[:, 0] == cork) & (geoms[:, 1] == floor)
  )
  return (
    data.contact.pos[np.flatnonzero(contacts)[0]].tolist() if contacts.any() else None
  )


def unattended_service_point(court, server, server_score):
  """Let a delivered serve land to independently check the physical service box."""
  delivery = launch_racket_serve(court, server, server_score)
  d, m = delivery.data, court.model
  q = m.joint("shuttle/root").qposadr[0]
  event = dict(**delivery.event, hit=delivery.hit)
  if delivery.fault:
    return dict(**event, winner=1 - server, reason=delivery.fault)
  floor = m.sensor("floor_contact").adr[0]
  net = m.sensor("net_contact").adr[0]
  before = d.qpos[q : q + 3].copy()
  crossed = False
  net_touch = False
  for _ in range(round(2.5 / PHYSICS_DT)):
    d.ctrl[:] = court.ready
    mujoco.mj_step(m, d)
    pos = d.qpos[q : q + 3].copy()
    net_touch |= bool(d.sensordata[net])
    if pos[0] * before[0] <= 0 and pos[0] != before[0]:
      cross = before + (-before[0] / (pos[0] - before[0])) * (pos - before)
      event["crossing_xyz"] = cross.tolist()
      crossed = cross[2] >= net_top(cross[1], curved_model(m)) + (
        0.013 if curved_model(m) else 0
      )
    if d.sensordata[floor]:
      contact = floor_contact_xyz(m, d)
      if contact is None:
        raise RuntimeError("Native floor sensor has no cork contact position")
      winner = floor_winner(server, contact[:2], crossed, True, server_score)
      return dict(
        **event,
        winner=winner,
        reason="unreturned_serve" if winner == server else "service_fault",
        first_floor_xyz=contact,
        net_touch=net_touch,
      )
    before = pos
  raise RuntimeError("No observed service terminal event")


def score_physical_point(result):
  """Return winning court end, or None if the simulation stopped before a decision."""
  server = SIDES.index(result["initial_serve"]["server"])
  reason = result["reason"]
  if reason in (
    "service_too_high",
    "server_foot_position",
    "service_not_upward",
    "service_missed_or_body_contact",
    "no_racket_contact",
  ):
    return 1 - server
  if not result["strokes"]:
    return None
  service_hit = result["strokes"][0]
  if (
    service_hit.get("all_feet_supported_to_contact") is False
    or result["initial_serve"].get("feet_inside_diagonal_boxes") is False
    or service_hit.get("whole_shuttle_top_m", 0.0) >= 1.15
  ):
    return 1 - server
  last = result["strokes"][-1]
  hitter = SIDES.index(last["side"])
  if reason == "floor":
    crossed = (
      bool(result["crossings"]) and result["crossings"][-1]["time"] >= last["time"]
    )
    return floor_winner(
      hitter,
      (result.get("terminal_floor_contact_xyz") or result["terminal_shuttle_position"])[
        :2
      ],
      crossed,
      service=len(result["strokes"]) == 1,
      server_score=result["initial_serve"]["server_score"],
    )
  if reason == "illegal_contact_or_crossing":
    for geom in result["terminal_contact_geoms"]:
      for i, side in enumerate(SIDES):
        if geom.startswith(side + "/"):
          return 1 - i
    return 1 - hitter
  return None


def summarize_singles(points):
  summary = dict(
    scored_points=0,
    racket_serves=0,
    legal_serves=0,
    service_faults=0,
    undetermined_serves=0,
    actual_receiver_contacts=0,
    receiver_returns_over_net=0,
    post_service_net_crossings=0,
  )
  for point in points:
    server = SIDES.index(point["initial_serve"]["server"])
    hits = point["strokes"]
    crossing = point["crossings"]
    winner = score_physical_point(point)
    saw_contact = bool(hits)
    valid_contact = (
      saw_contact
      and hits[0]["all_feet_supported_to_contact"]
      and hits[0]["whole_shuttle_top_m"] < 1.15
      and point["initial_serve"]["feet_inside_diagonal_boxes"]
      and hits[0].get("outgoing_velocity", [0, 0, 0])[2] > 0
    )
    received = len(hits) > 1 and hits[1]["side"] == SIDES[1 - server]
    if not valid_contact or point["reason"].startswith(
      ("service_", "server_", "no_racket")
    ):
      legal = False
    elif received:
      legal = True
    elif point["reason"] == "floor":
      legal = winner == server
    elif point["reason"] == "illegal_contact_or_crossing":
      legal = winner == server and bool(crossing)
    else:
      legal = None
    returned = received and any(e["time"] >= hits[1]["time"] for e in crossing)
    later = sum(e["time"] >= hits[1]["time"] for e in crossing) if received else 0
    summary["scored_points"] += int(winner is not None)
    summary["racket_serves"] += int(saw_contact)
    summary["legal_serves"] += int(legal is True)
    summary["service_faults"] += int(legal is False)
    summary["undetermined_serves"] += int(legal is None)
    summary["actual_receiver_contacts"] += int(received)
    summary["receiver_returns_over_net"] += int(returned)
    summary["post_service_net_crossings"] += later
  return summary


def play_singles_game(
  profiles_path,
  stroke_model_path,
  points=0,
  workers=6,
  seconds=35,
  initial_server=0,
  reach=None,
  seed=4100,
  jump="policy",
  video=None,
):
  """Continue until two games are won, a point budget is reached, or a trial is undecided."""
  from supermimic.scripts.train_mobile_badminton import (
    JumpMobilePlanner,
    MobilePlanner,
    MobilePrior,
  )

  from .athletes import PlayerStyle
  from .fullcourt import FullCourt, MobileMatch
  from .fullcourt_jump import JumpFullCourt, JumpMobileMatch
  from .match import play_match

  class ScoredPoint(JumpMobileMatch if jump == "policy" else MobileMatch):
    def motion_report(self):
      info = super().motion_report()
      info["terminal_shuttle_position"] = self.data.qpos[self.bq : self.bq + 3].tolist()
      if self.reason == "floor":
        info["terminal_floor_contact_xyz"] = floor_contact_xyz(self.model, self.data)
      return info

  styles = [
    PlayerStyle.load(Path(profiles_path) / (name + ".json"))
    for name in ("lin_dan", "lee_chong_wei")
  ]
  model = MobilePrior.load(stroke_model_path)
  controller = JumpMobilePlanner if jump == "policy" else MobilePlanner
  score = SinglesScore(server=initial_server)
  log = []
  courts = {}
  with ExitStack() as resources:
    while score.winner is None and (not points or len(log) < points):
      ends = tuple(score.ends)
      if ends not in courts:
        hands = tuple(("left", "right")[ends.index(i)] for i in range(2))
        if jump == "policy":
          courts[ends] = JumpFullCourt(hands=hands, jump_mode=jump)
          resources.callback(courts[ends].close)
        else:
          courts[ends] = FullCourt(hands=hands)
      court = courts[ends]
      if jump == "policy":
        court.release()
        court.attempts.clear()
      court.match_class = ScoredPoint
      server = score.ends[score.server]
      own_score = score.points[score.server]

      def physical_start(court=court, server=server, own_score=own_score):
        delivery = launch_racket_serve(court, server, own_score, workers=workers)
        for walker in court.walkers:
          walker.reset()
        court.goals = delivery.data.xpos[court.pelves, :2].copy()
        court.commands.fill(0)
        court.next_command = 0
        court.arrival_time = np.inf
        court.active_receiver = None
        court.height.fill(0.74)
        return delivery

      court.racket_serve_start = physical_start
      ordered = [styles[ends.index(i)] for i in range(2)]
      record = bool(video and not log)
      with controller(court, workers, model, ordered, reach=reach) as planner:
        result = play_match(court, planner, seed + len(log), seconds, record=record)
      if record:
        from .recording import write_video

        write_video(court, result.pop("frames"), video, ordered, result["strokes"])
      if "jump_attempts" in result:
        result["jump_attempts"] = list(result["jump_attempts"])
      winning_end = score_physical_point(result)
      result.update(
        score_before=score.points.copy(),
        ends_by_athlete=score.ends.copy(),
        serving_player=styles[score.server].name,
      )
      if winning_end is None:
        result["point_winner"] = None
        log.append(result)
        break
      winner = score.ends.index(winning_end)
      score.point(winner)
      result.update(
        point_winner=styles[winner].name,
        completed_games=list(score.game_scores),
        score_after=score.points.copy(),
      )
      log.append(result)
      print(
        f"Point {len(log)}: {styles[winner].name}, {result['hits']} contacts, {result['reason']}",
        flush=True,
      )
  return dict(
    scoring_source=SCORING_SOURCE,
    summary=summarize_singles(log),
    jump_mode=jump,
    stroke_model=str(stroke_model_path),
    cooperative_lead_limit_m=reach,
    first_point_video=str(video) if video else None,
    service_source=SERVICE_SOURCE,
    points=log,
    games=score.games,
    game_scores=score.game_scores,
    current_score=score.points,
    match_winner=styles[score.winner].name if score.winner is not None else None,
    stop="match_finished"
    if score.winner is not None
    else "undecided_point"
    if log[-1]["point_winner"] is None
    else "point_limit",
  )


def main():
  from .footwork import WEIGHTS

  root = WEIGHTS.parent
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--service-check",
    action="store_true",
    help="Validate four unreturned physical services in both diagonal boxes.",
  )
  parser.add_argument(
    "--points",
    type=int,
    default=0,
    help="Maximum points. Zero plays until either athlete wins two games.",
  )
  parser.add_argument("--seconds", type=float, default=35)
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument("--jump", choices=["policy", "off"], default="policy")
  parser.add_argument(
    "--video", type=Path, help="Render the first played point from shuttle release."
  )
  parser.add_argument("--server", type=int, choices=[0, 1], default=0)
  parser.add_argument("--seed", type=int, default=4100)
  parser.add_argument(
    "--reach",
    type=float,
    default=0,
    help="Optional cooperative lead cap in metres; zero uses unrestricted tactical targets.",
  )
  parser.add_argument("--profiles", type=Path, default=root / "athletes_fullcourt")
  parser.add_argument(
    "--stroke-model", type=Path, default=root / "g1_moving_aligned.npz"
  )
  parser.add_argument("--output", type=Path, required=True)
  a = parser.parse_args()
  if a.points < 0 or a.seconds <= 0 or a.workers < 1:
    parser.error("Expected nonnegative points and positive seconds/workers")
  if a.service_check:
    court = CooperativeCourt(("left", "right"))
    result = [unattended_service_point(court, s, p) for s in (0, 1) for p in (0, 1)]
  else:
    result = play_singles_game(
      a.profiles,
      a.stroke_model,
      a.points,
      a.workers,
      a.seconds,
      a.server,
      a.reach or None,
      seed=a.seed,
      jump=a.jump,
      video=a.video,
    )
  a.output.parent.mkdir(parents=True, exist_ok=True)
  a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
