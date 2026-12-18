"""Measure free landing with an empty copy of the actual court and play broader shots."""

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
from .continuation_match import ContinuationPlanner
from .curved_net import add_panels, curved_model, select_net
from .footwork import WEIGHTS
from .fullcourt_jump import JumpFullCourt, JumpMobileMatch
from .intent_rl import IntentPolicy
from .match import play_match
from .power_match import MobileLearnedSmash
from .rally_value import RallyValue
from .recording import write_video
from .scene import HALF_LENGTH, HALF_WIDTH, SIDES, _court, shuttle_spec
from .smash_rl import StrikeActor
from .stroke import ARM


class UninterceptedFlight:
  """The same shuttle, floor and net, no robot. All six velocity coordinates are copied."""

  def __init__(self, source):
    spec = mujoco.MjSpec()
    spec.attach(shuttle_spec(), prefix="shuttle/", frame=spec.worldbody.add_frame())
    _court(spec)
    if curved_model(source):
      add_panels(spec)
    self.model = spec.compile()
    self.model.opt = source.opt
    self.data = mujoco.MjData(self.model)
    self.floor = self.model.geom("floor").id
    self.cork = self.model.geom("shuttle/cork").id
    self.net_sensor = self.model.sensor("net_contact").adr[0]

  def trace(self, qpos, qvel):
    m, d = self.model, self.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    mujoco.mj_forward(m, d)
    net_contact = False
    apex = float(d.qpos[2])
    for _ in range(round(5.0 / m.opt.timestep)):
      mujoco.mj_step(m, d)
      apex = max(apex, d.qpos[2])
      net_contact |= bool(d.sensordata[self.net_sensor] > 0)
      for c in d.contact:
        if self.cork not in (c.geom1, c.geom2):
          continue
        other = c.geom2 if c.geom1 == self.cork else c.geom1
        if other == self.floor:
          return dict(
            first_floor_xyz=c.pos.tolist(),
            cork_center_xyz=d.qpos[:3].tolist(),
            flight_s=d.time,
            net_contact=net_contact,
            apex_m=apex,
          )
    raise RuntimeError("Shuttle failed to contact the floor in five seconds")


class PlacementCourt(JumpFullCourt):
  def leg_gain(self, data, side):
    if self.leg_phase == "all":
      return 1.0
    gain = self.stride_opportunity if self.leg_phase == "reactive" else 1.0
    if self.leg_phase == "travel":
      dx, dy = self.goals[side] - data.xpos[self.pelves[side], :2]
      gap = min(1.0, max(0.0, ((dx * dx + dy * dy) ** 0.5 - 0.25) / 0.45))
      gain = gap * gap * (3.0 - 2.0 * gap)
    if self.active_receiver == side:
      # Reserve the last part of the approach for braking and racket alignment.
      t = min(1.0, max(0.0, (self.arrival_time - data.time - 0.20) / 0.30))
      gain *= t * t * (3.0 - 2.0 * t)
    return gain


class MeasuredMatch(JumpMobileMatch):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.empty_court = UninterceptedFlight(self.model)
    self.pending = None

  def step(self, ctrl):
    n = len(self.strokes)
    super().step(ctrl)
    d, m = self.data, self.model
    if len(self.strokes) != n:
      h = self.strokes[-1]
      i = SIDES.index(h["side"])
      arm = self.court.planner.arms[i]
      spatial = np.empty(6)
      mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, arm.site, spatial, 0)
      h["contact_kinematics"] = dict(
        hand=self.court.hands[i],
        joint_names=list(ARM),
        arm_joint_angles_rad=d.qpos[arm.q].tolist(),
        arm_joint_speeds_radps=d.qvel[arm.v].tolist(),
        string_normal_world=d.site_xmat[arm.site].reshape(3, 3)[:, 2].tolist(),
        racket_angular_world_radps=spatial[:3].tolist(),
        racket_head_linear_world_mps=spatial[3:].tolist(),
      )
      h["floor_target_xy"] = getattr(self.court.planner, "floor_goal", None)
      h["floor_objective_weight"] = getattr(self.court.planner, "floor_weight", 0.0)
      self.pending = h
    if self.pending is not None and not self.last_contact:
      h = self.pending
      q = d.qpos[self.bq : self.bq + 7].copy()
      v = d.qvel[self.bv : self.bv + 6].copy()
      outcome = self.empty_court.trace(q, v)
      sign = 1 if h["side"] == "near" else -1
      x, y, _ = outcome["first_floor_xyz"]
      outcome["opposing_singles_court"] = bool(
        0 < sign * x <= HALF_LENGTH and abs(y) <= HALF_WIDTH
      )
      outcome["release_time_s"] = float(d.time - self.start)
      outcome["release_position_quat_wxyz"] = q.tolist()
      outcome["release_freejoint_velocity"] = v.tolist()
      h["unintercepted"] = outcome
      print("LANDING", n, h["side"], round(x, 3), round(y, 3), flush=True)
      self.pending = None


class PlacementPlanner(ContinuationPlanner):
  wider = False
  adaptive = False
  inverse_floor = False
  verified = False
  anticipatory_cover = False

  def start_turn(self, data, side, previous, rng):
    super().start_turn(data, side, previous, rng)
    if self.court.leg_phase == "reactive":
      # Commit to a larger ground step only if this incoming shuttle gives
      # enough time for weight transfer and braking. Both players see its flight.
      lead = self.court.arrival_time - data.time
      room = min(1.0, max(0.0, (lead - 0.65) / 0.32))
      self.court.stride_opportunity = room * room * (3.0 - 2.0 * room)
      self.continuations[-1]["stride_opportunity"] = self.court.stride_opportunity
    self.floor_goal = None
    self.floor_weight = 0.0
    if self.anticipatory_cover:
      # The recovering hitter sees where the real shuttle is heading and the
      # receiver's current position. No access to the opponent's private choice.
      other = 1 - side
      sign = 1 - 2 * side
      projected = self.interception
      receiver = data.xpos[self.court.pelves[side], :2]
      short = np.clip((3.4 - abs(projected[0])) / 2.3, 0.0, 1.0)
      depth = self.court.recovery_depth[other] + 0.48 - 0.90 * short
      lane = np.clip(0.38 * projected[1] + 0.17 * receiver[1], -1.25, 1.25)
      self.court.goals[other] = [sign * depth, lane]
      self.continuations[-1]["observed_cover_goal_xy"] = self.court.goals[
        other
      ].tolist()
    if not self.wider:
      return
    sign = 1 - 2 * side
    family = self.intent.family
    depths = {
      "net": 1.20,
      "drop": 1.70,
      "block": 2.30,
      "smash": 3.80,
      "drive": 4.50,
      "lift": 5.65,
      "clear": 6.05,
    }
    selected_y = self.tactical_destination[1]
    if self.intent.direction == "middle":
      lane = 0.0
    else:
      lane = np.sign(self.observation["selected_line_contact_target_y_m"])
      if lane == 0:
        lane = np.sign(selected_y)
    target = np.array(
      [
        sign * depths[family],
        lane * (1.82 if family in ("net", "drop", "block") else 2.08),
      ]
    )
    if self.verified and self.intent.direction == "straight":
      # Straight retains the current lateral lane even close to the middle.
      target[1] = np.clip(self.interception[1], -2.15, 2.15)
    self.floor_goal = target.tolist()
    if self.verified:
      return
    drive = family in ("smash", "drive")
    if self.adaptive and drive:
      # Flat shots give the receiver little time for a lateral step. Keep the
      # original contact window on these families; extend slower shots below.
      return
    self.floor_weight = 0.13 if self.adaptive else 0.27
    # A receiver usually intercepts before the floor, especially on a flatter drive.
    receive = target.copy()
    receive[0] = sign * max(
      0.80, depths[family] - (1.25 if family in ("lift", "clear", "drive") else 0.55)
    )
    receive[1] *= 0.82
    blend = 0.18 if self.adaptive else 0.35
    self.destination = (1 - blend) * self.destination + blend * receive
    self.target_x = abs(self.destination[0])
    self.max_stroke_speed = 9.0
    self.continuations[-1].update(
      floor_target_xy=self.floor_goal, physical_request=self.destination.tolist()
    )

  def trajectory_residual(self, info):
    if self.inverse_floor and self.floor_weight:
      # First two residuals retain the tactical interception plane. The
      # four-coordinate proposal jointly repairs that plane and the landing.
      return np.concatenate((info[..., 2:4], 0.55 * info[..., 17:19]), axis=-1)
    return super().trajectory_residual(info)

  def predict(self, data, side, basis, params, time_to_hit):
    loss, info = super().predict(data, side, basis, params, time_to_hit)
    if not self.floor_weight:
      return loss, info
    p = self.pool.path
    hit = p[:, :, 2] <= 0.013
    idx = np.where(hit.any(axis=1), hit.argmax(axis=1), p.shape[1] - 1)
    row = np.arange(len(p))
    first = p[row, idx]
    prev = p[row, np.maximum(idx - 1, 0)]
    a = np.clip((prev[:, 2] - 0.013) / np.maximum(prev[:, 2] - first[:, 2], 1e-8), 0, 1)
    floor = prev[:, :2] + a[:, None] * (first[:, :2] - prev[:, :2])
    unresolved = ~hit.any(axis=1)
    # Last 20ms velocity gives a short continuation only during candidate ranking.
    # The measured post-release outcome always uses the full native flight above.
    if unresolved.any():
      v = (first[unresolved] - prev[unresolved]) / 0.02
      dt = (
        v[:, 2]
        + np.sqrt(v[:, 2] ** 2 + 19.62 * np.maximum(first[unresolved, 2] - 0.013, 0))
      ) / 9.81
      floor[unresolved] = (
        first[unresolved, :2] + v[:, :2] * np.clip(dt, 0, 0.6)[:, None]
      )
    wide = np.maximum(abs(floor[:, 1]) - HALF_WIDTH + 0.06, 0)
    long = np.maximum(abs(floor[:, 0]) - HALF_LENGTH + 0.1, 0)
    distance = (floor - self.floor_goal) / [1.55, 1.20]
    placement_loss = self.floor_weight * np.sum(distance**2, axis=1) + 1.4 * (
      wide**2 + long**2
    )
    if self.adaptive:
      placement_loss += 2.0 * np.maximum(info[:, 8] - 0.75, 0.0)
    if self.inverse_floor or self.verified:
      info = np.column_stack((info, distance))
    return np.where(info[:, 9] > 0, loss + placement_loss, loss), info

  def repair_contact(self, data, side, basis, flight, params, info, loss, prior):
    result = super().repair_contact(
      data, side, basis, flight, params, info, loss, prior
    )
    if not self.verified or not result[2][9]:
      return result
    basis, params, old_info, old_loss = result
    self.floor_weight = 0.17
    offsets = self.placement_rng.normal(size=(64, 6)) * [
      0.013,
      0.013,
      0.018,
      0.05,
      0.065,
      0.06,
    ]
    samples = np.clip(
      params + np.vstack((np.zeros(6), offsets, -offsets)),
      -np.array([0.22, 0.18, 0.20, 0.73, 0.78, 0.89]),
      np.array([0.22, 0.18, 0.20, 0.73, 0.78, 0.89]),
    )
    losses, shots = self.predict(data, side, basis, samples, flight)
    self.floor_weight = 0.0
    error = np.linalg.norm(shots[:, 17:19] * [1.55, 1.20], axis=1)
    eligible = (
      (shots[:, 9] > 0)
      & (shots[:, 8] <= max(0.15, old_info[8] + 0.08))
      & (error < error[0] - 0.30)
    )
    record = self.continuations[-1]
    record["verified_placement"] = dict(
      baseline_floor_error_m=float(error[0]),
      eligible=int(eligible.sum()),
      tested=0,
      accepted=False,
    )
    for candidate in np.flatnonzero(eligible)[np.argsort(error[eligible])[:4]]:
      record["verified_placement"]["tested"] += 1
      _, returned = self.placement_verifier.test(
        self, data, side, basis, samples[candidate], flight, shots[candidate]
      )
      if returned:
        record["verified_placement"].update(
          accepted=True, floor_error_m=float(error[candidate])
        )
        return basis, samples[candidate], shots[candidate], float(losses[candidate])
    return basis, params, old_info, old_loss


def run(args):
  root = WEIGHTS.parent
  names = ("lin_dan", "lee_chong_wei")
  paths = [root / "athletes_intent_expanded" / (n + ".pt") for n in names]
  profiles = [root / "athletes_fullcourt" / (n + ".json") for n in names]
  ground = root / "g1_moving_aligned.npz"
  critic = root / "power_rally_offline/critic.npz"
  strike = root / "power_rl/smash.pt"
  actor = StrikeActor().eval()
  actor.load_state_dict(torch.load(strike, weights_only=True)["actor"])
  styles = [PlayerStyle.load(p) for p in profiles]
  court = PlacementCourt(
    jump_mode="policy",
    serve=args.feed,
    fast_approach=not args.reach,
    jump_factory=partial(
      MobileLearnedSmash, actor=actor, workers=args.workers, proposals=12
    ),
  )
  court.match_class = MeasuredMatch
  court.start_at_base = args.start_at_base
  court.feed_time = args.feed_time
  court.stride_opportunity = 0.0
  court.leg_phase = args.leg_phase
  court.protect_support = args.protect_support
  leg_policy = None
  if args.record_legs:
    from .leg_measurement import LegMeasuredMatch

    class LegMatch(LegMeasuredMatch, MeasuredMatch):
      pass

    court.match_class = LegMatch
    court.leg_trace_path = args.out / f"{args.seed}.legs.npz"
  cls = PlacementPlanner
  if args.expressive_swing:
    from .expressive_swing import ExpressiveSwing

    class ExpressivePlacement(ExpressiveSwing, PlacementPlanner):
      pass

    cls = ExpressivePlacement
  if args.wrist_policy:
    from .wrist_rally import LearnedWrist

    class Controlled(LearnedWrist, cls):
      pass

    cls = Controlled
  args.out.mkdir(parents=True, exist_ok=True)
  try:
    with cls(
      court,
      args.workers,
      MobilePrior.load(ground),
      styles,
      [IntentPolicy.load(p) for p in paths],
      args.reach or None,
      critic=RallyValue.load(critic),
    ) as planner:
      if args.leg_strength:
        from .leg_control import install_leg_control

        leg_policy = install_leg_control(
          court, strength=args.leg_strength, weights=args.leg_weights
        )
      if args.wrist_policy:
        from .wrist_placement import WristPolicy

        planner.wrist_policy = WristPolicy(args.wrist_policy)
        planner.wrist_reference = args.wrist_reference
        if args.wrist_actor:
          from .wrist_bandit import WristBandit

          planner.wrist_actor = WristBandit(args.wrist_actor)
      planner.wider = args.mode in ("wider", "adaptive", "inverse", "verified")
      planner.inverse_floor = args.mode == "inverse"
      planner.verified = args.mode == "verified"
      if planner.verified:
        from .return_lookahead import ReturnLookahead

        planner.placement_rng = np.random.default_rng(318774)
        planner.placement_verifier = ReturnLookahead(court)
      planner.adaptive = args.mode in ("adaptive", "inverse")
      planner.anticipatory_cover = args.movement == "cover"
      if args.expressive_swing:
        planner.swing_scale = args.expressive_swing
        if args.swing_guard is not None:
          planner.swing_guard = args.swing_guard
        if args.swing_prior:
          planner.set_swing_prior(args.swing_prior)
        planner.swing_metered = args.swing_metered
      if args.confirm_return:
        from .return_lookahead import ReturnLookahead

        planner.lookahead = ReturnLookahead(court)
      try:
        result = play_match(court, planner, args.seed, args.seconds, record=True)
      finally:
        if planner.lookahead is not None:
          planner.lookahead.close()
        if planner.verified:
          planner.placement_verifier.close()
      result.update(
        net_profile="bwf" if curved_model(court.model) else "flat",
        continuations=planner.continuations,
        mode=args.mode,
        feed=args.feed,
        feed_time=args.feed_time,
        start_at_base=args.start_at_base,
        leg_strength=args.leg_strength,
        leg_phase=args.leg_phase,
        protect_support=args.protect_support,
        leg_policy=leg_policy,
        leg_weights=str(args.leg_weights) if args.leg_weights else None,
        leg_weights_sha256=hashlib.sha256(args.leg_weights.read_bytes()).hexdigest()
        if args.leg_weights
        else None,
        swing_scale=args.expressive_swing,
        reach_m=args.reach or None,
        swing_guard=getattr(planner, "swing_guard", None),
        swing_metered=args.swing_metered,
        swing_prior=str(args.swing_prior) if args.swing_prior else None,
        swing_prior_sha256=getattr(planner, "swing_prior_sha256", None),
        movement=args.movement,
        confirm_return=args.confirm_return,
        wrist_policy=str(args.wrist_policy) if args.wrist_policy else None,
        wrist_reference=args.wrist_reference if args.wrist_policy else None,
        wrist_actor=str(args.wrist_actor) if args.wrist_actor else None,
        wrist_actor_sha256=hashlib.sha256(args.wrist_actor.read_bytes()).hexdigest()
        if args.wrist_actor
        else None,
        wrist_policy_sha256=(
          hashlib.sha256(args.wrist_policy.read_bytes()).hexdigest()
          if args.wrist_policy
          else None
        ),
        weights_sha256={
          str(p): hashlib.sha256(p.read_bytes()).hexdigest()
          for p in [*profiles, *paths, strike, ground, critic]
        },
      )
    frames = result.pop("frames")
    path = args.out / f"{args.seed}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_video(court, frames, path.with_suffix(".mp4"), styles, result["strokes"])
    print("RESULT", result["seconds"], result["hits"], result["returns"], flush=True)
  finally:
    court.close()


def main(argv=None):
  p = argparse.ArgumentParser()
  p.add_argument(
    "--net-profile",
    choices=["flat", "bwf"],
    help="Override SUPERMIMIC_BADMINTON_NET for this match",
  )
  p.add_argument(
    "--confirm-return",
    action="store_true",
    help="Simulate the mobile opponent trying each finalist before selection",
  )
  p.add_argument("--movement", choices=["original", "cover"], default="original")
  p.add_argument(
    "--mode",
    choices=["reference", "wider", "adaptive", "inverse", "verified"],
    required=True,
  )
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--seed", type=int, required=True)
  p.add_argument("--seconds", type=float, default=9.0)
  p.add_argument(
    "--leg-strength",
    type=float,
    default=0.0,
    help="Scale of the feedback-based lower-body controller",
  )
  p.add_argument(
    "--leg-phase",
    choices=["all", "timed", "travel", "reactive"],
    default="timed",
    help="Use all movement, time the stride, scale it to remaining travel, or commit based on observed shuttle flight time",
  )
  p.add_argument(
    "--leg-weights", type=Path, help="Learned lower-body controller parameters"
  )
  p.add_argument(
    "--record-legs",
    action="store_true",
    help="Measure foot contacts and lower-body motion in the physical rally",
  )
  p.add_argument(
    "--feed",
    choices=["standard", "front-left", "front-right", "rear-left", "rear-right"],
    default="standard",
  )
  p.add_argument(
    "--start-at-base",
    action="store_true",
    help="Start a corner-feed test from the same central stance for every corner",
  )
  p.add_argument(
    "--reach",
    type=float,
    default=0.0,
    help="Cooperative target radius in metres, 0 for unrestricted",
  )
  p.add_argument(
    "--feed-time",
    type=float,
    help="Nominal seconds from release to corner target during the opening feed",
  )
  p.add_argument(
    "--protect-support",
    action="store_true",
    help="Apply the extra joint excursions mainly to the swing foot",
  )
  p.add_argument("--workers", type=int, default=1)
  p.add_argument(
    "--wrist-policy", type=Path, help="Load a shot-conditioned three-wrist motor policy"
  )
  p.add_argument(
    "--wrist-actor", type=Path, help="Add a learned wrist bandit to the wrist policy"
  )
  p.add_argument(
    "--wrist-reference",
    choices=["planned", "plane"],
    default="planned",
    help="Incoming observation for wrist inference: adjusted strike time or nominal interception plane",
  )
  p.add_argument("--swing-guard", type=float)
  p.add_argument("--swing-prior", type=Path)
  p.add_argument("--swing-metered", action="store_true")
  p.add_argument("--expressive-swing", type=float, default=0.0)
  args = p.parse_args(argv)
  if not 0 <= args.leg_strength <= 1:
    p.error("--leg-strength must be between 0 and 1")
  if args.protect_support and not args.leg_strength:
    p.error("--protect-support needs a nonzero --leg-strength")
  if args.leg_weights and not args.leg_strength:
    p.error("--leg-weights needs a nonzero --leg-strength")
  if args.feed_time is not None and (
    args.feed == "standard" or not 0.5 <= args.feed_time <= 3.0
  ):
    p.error("--feed-time needs a corner feed and a duration from 0.5 to 3.0 seconds")
  if args.start_at_base and args.feed == "standard":
    p.error("--start-at-base is only used for a corner feed")
  if args.reach < 0:
    p.error("--reach must be non-negative")
  if args.wrist_actor and not args.wrist_policy:
    p.error("--wrist-actor requires --wrist-policy")
  torch.set_num_threads(1)
  with select_net(args.net_profile):
    run(args)


if __name__ == "__main__":
  main()
