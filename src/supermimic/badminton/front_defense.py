"""One conditioned frontcourt jumping smash followed by an observed live block attempt."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from .attack_search import FrontStrike
from .cooperative import CooperativeCourt
from .footwork import WEIGHTS
from .jump import JumpPrimitive
from .match import Match, strike_features
from .recording import write_video
from .scene import HALF_WIDTH, PHYSICS_DT, SIDES
from .smash_rl import StrikeActor, attack_position, feed
from .stroke import StrokePlanner
from .stroke_model import StrokeModel

CONTROL = dict(
  opening="Experiment-designated high feed and jump smash; right-handed FrontStrike actor plus learned handedness bias.",
  ground="Shared g1_cooperative_stroke.npz radial-basis inverse model, online shuttle free-flight forecast, inverse kinematics and native contact candidate search for all ground shots.",
  athlete_intent_network_used=False,
  role_assignment="Near left hand labelled Lin Dan; far right hand labelled Lee Chong Wei. Names and handedness identify roles in this conditioned mechanics trial.",
)


class FrontCourt(CooperativeCourt):
  video_title = {
    "zh": "专项指定高球跳杀 · 共享地面接球控制",
    "en": "Assigned jump smash / shared ground return controller",
  }
  video_opening = {
    "zh": "开局喂高球 · 本实验未调用选手意图网络",
    "en": "High feed / athlete intent networks disabled",
  }

  def racket_serve_start(self):
    # Match accepts a pre-initialized native state through this hook. There is
    # no recorded opening stroke. Feed() initializes the only live shuttle.
    d = feed(
      self.attack, self.seed, self.shift, offset=getattr(self, "feed_offset", (0, 0, 0))
    )
    event = dict(
      type="conditioned_high_feed",
      position=d.qpos[self.attack.bq : self.attack.bq + 3].tolist(),
      velocity=d.qvel[self.attack.bv : self.attack.bv + 3].tolist(),
      start_pelvis_xyz=d.xpos[self.pelves].tolist(),
    )
    return SimpleNamespace(
      data=d,
      server=1 - self.attack.side,
      hit=None,
      event=event,
      fault="",
      frames=[],
      release_time=d.time,
    )


class LiveMatch(Match):
  def __init__(self, court, seed, seconds):
    super().__init__(court, seed, seconds, True)
    self.attack = court.attack
    self.commands, self.attack_plan = self.attack.plan(
      self.data, getattr(court, "attack_rng", None)
    )
    self.attack_act = np.array(
      [
        i
        for i in range(self.model.nu)
        if self.model.actuator(i).name.startswith(SIDES[self.attack.side] + "/")
      ]
    )
    defender = 1 - self.attack.side
    self.foot = JumpPrimitive(court, defender)
    self.initial_sole_contact = self.foot.feet_on_floor(self.data).tolist()
    self.initial_defender_height = float(self.data.xpos[court.pelves[defender], 2])
    self.defender_site = self.model.site(SIDES[defender] + "/sweet_spot").id
    self.attack_impact = None
    self.airborne_since = None
    self.takeoff_pelvis = None
    self.attack_release = None
    self.earliest_landing = None
    self.first_stable_landing = None
    self.last_support_duration = 0.0
    self.release = False
    self.release_pose = None
    self.plan_records = []
    self.closest = np.inf
    self.last_face = False
    self.ground_balance = getattr(court, "ground_balance", False)
    self.stance_correction = np.zeros(self.model.nu)

  def step(self, ctrl):
    jump = self.attack.jump
    ix = self.steps
    target = ctrl.copy()
    if ix < len(self.commands):
      # The attacker finishes its own trained jump while the other independently
      # controls all its own joints. After it recovers it can play the next stroke.
      target[self.attack_act] = self.commands[ix, self.attack_act]
    elif ix * PHYSICS_DT < jump.duration:
      target[jump.legs] = jump.apply(self.data, self.court.ready, ix * PHYSICS_DT)[
        jump.legs
      ]
    if self.ground_balance:
      if ix % 20 == 0:
        self.stance_correction = self.court.balance(self.data, active=True)
      support = self.stance_correction.copy()
      if self.earliest_landing is None:
        support[self.attack_act] = 0
      target += support
    before_hits = len(self.strokes)
    last_p = self.prev.copy()
    super().step(target)
    d = self.data
    if self.attack_impact is None:
      feet = jump.feet_on_floor(d)
      if feet.any():
        self.airborne_since = None
      elif self.airborne_since is None:
        self.airborne_since = round(d.time - self.start, 4)
        self.takeoff_pelvis = d.xpos[jump.pelvis].tolist()
    if before_hits == 0 and len(self.strokes) == 1:
      self.attack_impact = dict(
        time_s=self.strokes[0]["time"],
        feet=feet.tolist(),
        sole_clearance_m=jump.sole_clearance(d).tolist(),
        takeoff_s=self.airborne_since,
        takeoff_pelvis_xyz_m=self.takeoff_pelvis
        if self.airborne_since is not None
        else None,
        impact_pelvis_xyz_m=d.xpos[jump.pelvis].tolist(),
      )
      self.strokes[0].update(
        player=("lin_dan", "lee_chong_wei")[self.attack.side],
        controller=type(self.attack).__name__,
      )
    face = bool(d.sensordata[self.attack.touch] > 0)
    if self.last_face and not face and self.attack_release is None:
      self.attack_release = d.qvel[self.bv : self.bv + 3].copy()
      self.release = True
      self.release_pose = d.qpos[self.bq : self.bq + 3].tolist()
    if self.attack_release is not None and self.first_stable_landing is None:
      feet = jump.feet_on_floor(d)
      if feet.any() and self.earliest_landing is None:
        self.earliest_landing = round(d.time - self.start, 4)
      if feet.all() and d.xmat[jump.pelvis, 8] > 0.96:
        self.last_support_duration += PHYSICS_DT
      else:
        self.last_support_duration = 0.0
      if self.last_support_duration >= 0.10:
        self.first_stable_landing = round(d.time - self.start, 4)
    self.last_face = face
    if len(self.strokes) == 1 and self.release:
      dist = np.linalg.norm(
        d.qpos[self.bq : self.bq + 3] - d.site_xpos[self.defender_site]
      )
      self.closest = min(self.closest, dist)
    if len(self.crossings) and "cork_bottom_clearance_m" not in self.crossings[-1]:
      xyz = d.qpos[self.bq : self.bq + 3].copy()
      if last_p[0] * xyz[0] <= 0 and abs(xyz[0] - last_p[0]) > 1e-12:
        point = last_p + (xyz - last_p) * (-last_p[0] / (xyz[0] - last_p[0]))
        self.crossings[-1].update(
          cross_xyz=point.tolist(),
          cork_bottom_clearance_m=self.crossings[-1]["cork_clearance_m"],
          within_singles_width=bool(abs(point[1]) <= HALF_WIDTH),
        )


class GroundDefense(StrokePlanner):
  def intercept(self, data, side):
    self.positions = data.xpos[self.court.pelves, :2].copy()
    self.free.qpos[:] = data.qpos[self.bq : self.bq + 7]
    self.free.qvel[:] = data.qvel[self.bv : self.bv + 6]
    sign = 1 - 2 * side
    plane = self.positions[side, 0] + sign * 0.40
    steps = 0
    while steps < 4000:
      if (self.free.qpos[0] - plane) * sign <= 0 or self.free.qpos[2] < 0.30:
        break
      mujoco.mj_step(self.shuttle, self.free, nstep=4)
      steps += 4
    return steps * PHYSICS_DT, self.free.qpos[:3].copy(), self.free.qvel[:3].copy()

  def receiver_y(self, side):
    return self.positions[1 - side, 1] + 0.34

  def target_distance(self, side):
    return abs(self.positions[1 - side, 0] - (1 - 2 * side) * 0.40)

  def return_ball(self, env, side):
    before = len(env.strokes)
    flight, p, v, normal, speed, prep = self.prepare(env.data, side)
    env.prepare(prep, max(0, round((flight - self.strike_horizon) / PHYSICS_DT)))
    if env.reason or len(env.strokes) != before:
      return
    flight, p, v, normal, speed, _ = self.prepare(env.data, side, self.arms[side].hint)
    flight = min(flight, self.strike_horizon + 0.01)
    basis = self.basis(env.data, side, p, normal, speed)
    prior = self.stroke_model.predict(strike_features(self, env.data, side, p, v))
    params, info, loss = self.choose(env.data, side, basis, flight, prior=prior)
    env.plan_records.append(
      dict(
        side=SIDES[side],
        prediction_time_s=round(env.data.time - env.start, 4),
        eta_s=flight,
        intercept_xyz=p.tolist(),
        observed_incoming_mps=v.tolist(),
        predicted_face=bool(info[0]),
        predicted_net_height_m=float(info[6]),
        loss=loss,
      )
    )
    env.run(self.controls(side, basis, params[None], flight)[0])
    if len(env.strokes) > before:
      env.strokes[-1].update(
        player=("lin_dan", "lee_chong_wei")[side], controller="observed_ground_return"
      )
    if len(env.strokes) == before and not env.reason:
      env.prepare(self.court.ready, round(1.75 / PHYSICS_DT))


def run(folder, stance, workers, seconds):
  actor = StrikeActor().eval()
  saved = torch.load(folder / "smash.pt", map_location="cpu", weights_only=True)
  actor.load_state_dict(saved["actor"])
  court = FrontCourt(hands=("left", "right"))
  court.shift = attack_position(court, saved["net_distance"])
  q = court.model.joint("near/floating_base_joint").qposadr[0]
  court.model.key_qpos[0, q : q + 2] = stance
  court.seed = 78856
  bias = np.load(folder / "robust_actions.npy")
  # Construct both jump controllers exactly as the original held-out evaluation.
  warm = FrontStrike(court, 0, actor, bias, workers)
  attack = court.attack = FrontStrike(court, 1, actor, bias, workers)
  try:
    with GroundDefense(
      court, workers, StrokeModel.load(WEIGHTS.parent / "g1_cooperative_stroke.npz")
    ) as ground:
      env = LiveMatch(court, court.seed, seconds)
      while not env.reason and not env.release:
        env.step(court.ready)
      observed = 0
      while not env.reason:
        if len(env.strokes) == observed:
          env.prepare(court.ready, 100)
          continue
        observed = len(env.strokes)
        ground.return_ball(env, int(env.judge.receiver.item()))
      result = dict(
        seed=court.seed,
        defender_start_xy_m=stance,
        opening=env.serve_state,
        opening_attack_controller=env.attack_plan,
        defender_both_feet_supported_at_open=all(env.initial_sole_contact),
        defender_start_pelvis_height_m=env.initial_defender_height,
        attack_contact=env.attack_impact,
        attack_release_mps=env.attack_release.tolist() if env.release else None,
        attack_first_foot_landing_s=env.earliest_landing,
        attack_stable_two_foot_landing_s=env.first_stable_landing,
        physical_contacts=len(env.strokes),
        registered_returns=len(env.crossings),
        crossings=env.crossings,
        strokes=env.strokes,
        plans=env.plan_records,
        terminal=env.reason,
        terminal_geom=env.terminal_geoms,
        closest_defender_racket_m=env.closest if np.isfinite(env.closest) else None,
        live_seconds=round(env.data.time - env.start, 4),
        minimum_robot_pelvis_height_m=env.minimum_height,
      )
      speed = float(np.linalg.norm(env.attack_release)) if env.release else 0.0
      result["attack_release_speed_mps"] = speed
      result["strict_airborne_power_crossing"] = bool(
        env.attack_impact
        and not any(env.attack_impact["feet"])
        and min(env.attack_impact["sole_clearance_m"]) > 0.01
        and speed >= 15
        and env.attack_release[2] <= -1.5
        and env.crossings
        and env.crossings[0].get("cork_bottom_clearance_m", 0) > 0
        and env.crossings[0].get("within_singles_width")
      )
      result["legal_defensive_contact"] = (
        len(env.strokes) > 1 and env.strokes[1]["side"] == "near"
      )
      result["strict_defensive_net_return"] = bool(
        result["legal_defensive_contact"]
        and len(env.crossings) > 1
        and env.crossings[1].get("cork_bottom_clearance_m", -1) > 0
        and env.crossings[1].get("within_singles_width")
      )
      caption(result["strokes"])
      return court, result, env.frames
  finally:
    warm.close()
    attack.close()


def caption(strokes):
  for index, stroke in enumerate(strokes, 1):
    who = "李宗伟" if stroke["side"] == "far" else "林丹"
    role = "Lee" if stroke["side"] == "far" else "Lin"
    mode = (
      ("跃起杀球", "jump smash")
      if index == 1
      else (
        ("接杀回球", "smash defense") if index == 2 else ("地面回球", "ground return")
      )
    )
    stroke["video_caption"] = {
      "zh": f"第 {index} 拍 · {who}角色 · {mode[0]}",
      "en": f"Stroke {index} · {role} role · {mode[1]}",
    }


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument("--seconds", type=float, default=5)
  ap.add_argument("--model", type=Path, default=WEIGHTS.parent / "power_frontcourt")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(1)
  stances = [[-1.70, 0.52], [-2.0, 0.62], [-1.45, 0.46]]
  report = dict(
    protocol="One conditioned high feed in the original right-sided frontcourt seed 78856. Defender stance set on the starting keyframe before 0.5 s of physical settling. Both free bases and the shuttle integrate in one uninterrupted native MjData. Ground planner begins on real racket release.",
    control_attribution=CONTROL,
    stance_selection="Small purposive frontcourt defense sweep informed by the previously measured flight of this seed. Results are conditional on the opening.",
    checkpoint={
      str(f): hashlib.sha256(f.read_bytes()).hexdigest()
      for f in (
        args.model / "smash.pt",
        args.model / "robust_actions.npy",
        WEIGHTS.parent / "g1_cooperative_stroke.npz",
      )
    },
    trials=[],
  )
  best = (-1, -1, -1)
  for xy in stances:
    court, r, frames = run(args.model, xy, args.workers, args.seconds)
    report["trials"].append(r)
    rank = (
      int(r["strict_airborne_power_crossing"] and r["strict_defensive_net_return"]),
      int(r["strict_airborne_power_crossing"] and r["legal_defensive_contact"]),
      r["registered_returns"],
    )
    if rank > best and rank[1]:
      write_video(
        court,
        frames,
        args.out / "best_continuous.mp4",
        profiles=True,
        strokes=r["strokes"],
      )
      best = rank
      report["video_stance"] = xy
    (args.out / "summary.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
      xy,
      rank,
      r["attack_release_speed_mps"],
      r["physical_contacts"],
      r["live_seconds"],
      flush=True,
    )


if __name__ == "__main__":
  main()
