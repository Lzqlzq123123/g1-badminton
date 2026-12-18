"""Play one shuttle with online athlete policies and a prescribed or policy-selected opener."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

from .athletes import (
  CONTACTS,
  DIRECTIONS,
  FAMILIES,
  SHOT_TARGETS,
  PlayerStyle,
  classify_contact,
)
from .attack_search import FrontStrike
from .footwork import WEIGHTS
from .front_defense import FrontCourt, GroundDefense, LiveMatch
from .intent_rl import IntentPolicy
from .match import Match
from .recording import write_video
from .scene import HALF_WIDTH, NET_HEIGHT, PHYSICS_DT
from .smash_rl import StrikeActor, attack_position
from .stroke_model import StrokeModel

PLAYERS = ("lin_dan", "lee_chong_wei")
FAMILY_ZH = ("挑球", "下压", "网前", "挡球", "高远", "吊球", "平抽")
LINE_ZH = ("直线", "中路", "斜线")


def cork_cleared_net(crossing):
  return bool(
    crossing.get("cork_bottom_clearance_m", -1) > 0
    and crossing.get("within_singles_width")
  )


class RoleDefense(GroundDefense):
  def __init__(self, court, workers, ground, heads, styles, seed):
    super().__init__(court, workers, ground)
    self.heads = heads
    self.styles = styles
    self.role_rng = np.random.default_rng(seed)
    self.decisions = []
    self.lateral_delta = 0.0
    self.depth_delta = 0.0

  def receiver_y(self, side):
    return super().receiver_y(side) + self.lateral_delta

  def target_distance(self, side):
    return super().target_distance(side) + self.depth_delta

  def observed_family(self, env, side, velocity):
    previous = env.strokes[-1]
    source = previous.get("outgoing_velocity") or previous["first_contact_velocity"]
    vx, vy, vz = source
    if vz <= -0.6 and np.linalg.norm(source) >= 12:
      return "smash", "measured_downward_release"
    if len(env.crossings) >= len(env.strokes):
      z = env.crossings[len(env.strokes) - 1]["height"]
    else:
      self.free.qpos[:] = env.data.qpos[self.bq : self.bq + 7]
      self.free.qvel[:] = env.data.qvel[self.bv : self.bv + 6]
      x = float(self.free.qpos[0])
      z = float(self.free.qpos[2])
      for _ in range(180):
        if (1 - 2 * side) * self.free.qpos[0] <= 0 or self.free.qpos[2] < 0.25:
          break
        mujoco.mj_step(self.shuttle, self.free, nstep=10)
        if self.free.qpos[0] * x <= 0:
          z = float(self.free.qpos[2])
          break
    loss = ((SHOT_TARGETS[:, 0] - z) / 0.15) ** 2 + (
      (SHOT_TARGETS[:, 1] - abs(velocity[0])) / 0.45
    ) ** 2
    return FAMILIES[int(np.argmin(loss))], "estimated_from_observed_flight"

  def choose_live(self, data, side, dt, p, v, previous, source, elapsed):
    self.positions = data.xpos[self.court.pelves, :2].copy()
    facing = 1 - 2 * side
    own, opp = self.positions[[side, 1 - side]]
    own_xy = [-facing * own[1], abs(own[0])]
    opp_xy = [facing * opp[1], abs(opp[0])]
    contact = CONTACTS[
      classify_contact(facing * self.arms[side].handed * (p[1] - own[1]), p[2])
    ]
    head = self.heads[side]
    prob, regions = head.probabilities(own_xy, opp_xy, previous, contact)
    family = int(self.role_rng.choice(7, p=prob))
    lines = head.direction_probabilities(contact, FAMILIES[family])
    direction = int(self.role_rng.choice(3, p=lines))
    zone = regions[family].reshape(-1)
    lane, depth = divmod(int(self.role_rng.choice(9, p=zone)), 3)
    right, away = head.receiver_xy_m(lane, depth)
    # The short rally is a double-support drill. Retain a local reach envelope
    # while the network determines the line and placement inside that envelope.
    centre = super().receiver_y(side)
    line_y = (p[1], 0.0, -p[1])[direction]
    self.lateral_delta = float(
      np.clip(0.15 * (line_y - centre) + 0.035 * (facing * right - centre), -0.13, 0.13)
    )
    self.depth_delta = float(np.clip(0.070 * (away - abs(opp[0])), -0.14, 0.14))
    self.intent = self.styles[side].realize(family, direction, p[2], abs(v[0]))
    goal = [
      facing * self.target_distance(side),
      self.receiver_y(side),
      self.intent.receive_height,
    ]
    record = dict(
      player=PLAYERS[side],
      decision_time_s=float(elapsed),
      own_right_depth_m=list(own_xy),
      opponent_right_depth_m=list(opp_xy),
      contact_class=contact,
      observed_previous_family=previous,
      previous_family_source=source,
      predicted_intercept_xyz=p.tolist(),
      predicted_incoming_mps=v.tolist(),
      eta_s=float(dt),
      family_probs=prob.tolist(),
      line_given_family=lines.tolist(),
      zone_given_family=zone.tolist(),
      family=FAMILIES[family],
      direction=DIRECTIONS[direction],
      zone_lane_depth=[lane, depth],
      raw_receiver_foot_target_world_xy_m=[facing * away, facing * right],
      receiver_contact_target_xyz_m=goal,
      goal_offset_m=[self.depth_delta, self.lateral_delta],
      net_height_target_m=self.intent.crossing_height,
      receiver_speed_target_mps=self.intent.receive_speed,
      backswing_s=self.intent.backswing,
      desired_outgoing_velocity_mps=self.outgoing(side, p).tolist(),
    )
    self.decisions.append(record)
    return record

  def opening_choice(self, delivery):
    data = delivery.data
    self.free.qpos[:] = data.qpos[self.bq : self.bq + 7]
    self.free.qvel[:] = data.qvel[self.bv : self.bv + 6]
    horizon = self.court.attack.horizon
    # Evaluate the moving cork at overhead contact height. This forecast
    # uses only the current shuttle state and cannot modify the court state.
    mujoco.mj_forward(self.shuttle, self.free)
    mujoco.mj_step(self.shuttle, self.free, nstep=round(horizon / PHYSICS_DT))
    record = self.choose_live(
      data,
      1,
      horizon,
      self.free.qpos[:3].copy(),
      self.free.qvel[:3].copy(),
      None,
      "initial_high_feed_without_previous_racket_contact",
      0.0,
    )
    record.update(
      ball_at_decision_xyz=data.qpos[self.bq : self.bq + 3].tolist(),
      ball_at_decision_velocity_mps=data.qvel[self.bv : self.bv + 3].tolist(),
      prior_racket_contacts=0,
      role_family_input_fields=[
        "own_position",
        "opponent_position",
        "previous_family",
        "contact_class",
      ],
      selected_controller="FrontStrike"
      if record["family"] == "smash"
      else "GroundDefense",
      placement_conditioned=(record["family"] != "smash"),
    )
    return record

  def return_ball(self, env, side, record=None):
    before = len(env.strokes)
    if record is None:
      dt, p, v = self.intercept(env.data, side)
      previous, source = self.observed_family(env, side, v)
      record = self.choose_live(
        env.data, side, dt, p, v, previous, source, env.data.time - env.start
      )
    family = FAMILIES.index(record["family"])
    direction = DIRECTIONS.index(record["direction"])
    super().return_ball(env, side)
    record["contact_executed"] = len(env.strokes) > before
    if record["contact_executed"]:
      stroke = env.strokes[-1]
      stroke.update(
        player=PLAYERS[side],
        controller="expanded_role_network_plus_physics_planner",
        intent={"family": FAMILIES[family], "direction": DIRECTIONS[direction]},
        decision_number=len(self.decisions),
        video_caption={
          "zh": f"第 {len(env.strokes)} 拍 · {('林丹', '李宗伟')[side]}策略 · {FAMILY_ZH[family]} / {LINE_ZH[direction]}",
          "en": f"Stroke {len(env.strokes)} · {('Lin', 'Lee')[side]} policy · {FAMILIES[family]} / {DIRECTIONS[direction]}",
        },
      )
      record["actual_contact_xyz_m"] = stroke["position"]


class SingleFeedCourt(FrontCourt):
  """Both the decision and the match use the exact same settled live MjData."""

  def racket_serve_start(self):
    if not hasattr(self, "delivery"):
      self.delivery = super().racket_serve_start()
    return self.delivery


class GroundOpeningMatch(Match):
  def __init__(self, court, seed, seconds):
    super().__init__(court, seed, seconds, True)
    self.plan_records = []

  def step(self, ctrl):
    old = len(self.crossings)
    previous = self.prev.copy()
    super().step(ctrl)
    if len(self.crossings) > old:
      current = self.data.qpos[self.bq : self.bq + 3]
      delta = current[0] - previous[0]
      point = previous + (current - previous) * (-previous[0] / delta)
      self.crossings[-1].update(
        cross_xyz=point.tolist(),
        cork_bottom_clearance_m=float(
          point[2] - NET_HEIGHT - self.model.geom("shuttle/cork").size[0]
        ),
        within_singles_width=bool(abs(point[1]) <= HALF_WIDTH),
      )


def run(
  model,
  heads,
  styles,
  stance,
  feed_seed,
  role_seed,
  workers,
  seconds,
  opening_mode="prescribed",
  preview=False,
):
  actor = StrikeActor().eval()
  saved = torch.load(model / "smash.pt", map_location="cpu", weights_only=True)
  actor.load_state_dict(saved["actor"])
  court = SingleFeedCourt(hands=("left", "right"))
  court.video_title = {
    "zh": "首拍专项跳杀 · 后续双方选手网络在线选招",
    "en": "Prescribed opening smash / online role policies on returns",
  }
  court.video_opening = {
    "zh": "高球喂入 · 李宗伟侧准备专项跳杀",
    "en": "High feed · designated Lee-side jump smash",
  }
  court.shift = attack_position(court, saved["net_distance"])
  root = court.model.joint("near/floating_base_joint").qposadr[0]
  court.model.key_qpos[0, root : root + 2] = stance
  court.seed = feed_seed
  bias = np.load(model / "robust_actions.npy")
  warm = FrontStrike(court, 0, actor, bias, workers)
  attack = court.attack = FrontStrike(court, 1, actor, bias, workers)
  try:
    with RoleDefense(
      court,
      workers,
      StrokeModel.load(WEIGHTS.parent / "g1_cooperative_stroke.npz"),
      heads,
      styles,
      role_seed,
    ) as pl:
      natural = opening_mode == "policy"
      opening = pl.opening_choice(court.racket_serve_start()) if natural else None
      if preview:
        return opening
      use_jump = not natural or opening["family"] == "smash"
      if natural:
        court.video_title = {
          "zh": "高球开局 · 两位选手网络自主选招",
          "en": "High feed / both roles choose their own strokes",
        }
        selected = FAMILIES.index(opening["family"])
        court.video_opening = {
          "zh": f"李宗伟网络选中{FAMILY_ZH[selected]} · "
          + ("启动跳杀" if use_jump else "地面回球"),
          "en": f"Lee policy chose {opening['family']} / "
          + ("jump" if use_jump else "ground"),
        }
      if use_jump:
        env = LiveMatch(court, feed_seed, seconds)
        while not env.reason and not env.release:
          env.step(court.ready)
        if natural:
          opening["contact_executed"] = bool(env.strokes)
          if env.strokes:
            opening["actual_contact_xyz_m"] = env.strokes[0]["position"]
      else:
        env = GroundOpeningMatch(court, feed_seed, seconds)
        pl.return_ball(env, 1, opening)
      observed = 0
      while not env.reason:
        if len(env.strokes) == observed:
          env.prepare(court.ready, 100)
          continue
        observed = len(env.strokes)
        pl.return_ball(env, int(env.judge.receiver.item()))
      if env.strokes and natural and use_jump:
        env.strokes[0].update(
          player=PLAYERS[1],
          controller="lee_policy_selected_FrontStrike",
          intent={"family": "smash", "direction": opening["direction"]},
          decision_number=1,
          video_caption={
            "zh": "第 1 拍 · 李宗伟网络自主选杀 · 双足跳起",
            "en": "Stroke 1 · Lee policy selects jump smash",
          },
        )
      if env.strokes and not natural:
        env.strokes[0]["controller"] = "designated_frontcourt_smash"
        env.strokes[0]["video_caption"] = {
          "zh": "第 1 拍 · 专项指定 · 李宗伟侧跳杀",
          "en": "Stroke 1 · prescribed opening · Lee side jump smash",
        }
      impact = (env.attack_impact or {}) if use_jump else {}
      v = env.attack_release if use_jump else None

      def legal_net(i):
        return len(env.crossings) > i and cork_cleared_net(env.crossings[i])

      strict = bool(
        impact
        and not any(impact["feet"])
        and min(impact["sole_clearance_m"]) > 0.01
        and v is not None
        and np.linalg.norm(v) >= 15
        and v[2] <= -1.5
        and legal_net(0)
      )
      result = dict(
        feed_seed=feed_seed,
        role_seed=role_seed,
        stance_xy=stance,
        initial_state=env.serve_state,
        physical_contacts=len(env.strokes),
        registered_returns=len(env.crossings),
        strict_net_returns=sum(map(cork_cleared_net, env.crossings)),
        live_seconds=round(env.data.time - env.start, 4),
        terminal=env.reason,
        terminal_geom=env.terminal_geoms,
        strict_opening_smash=strict,
        strict_defense_net_return=bool(
          len(env.strokes) > 1 and env.strokes[1]["side"] == "near" and legal_net(1)
        ),
        continuation_after_defense=bool(
          len(env.strokes) > 2 and env.strokes[2]["side"] == "far" and legal_net(2)
        ),
        attack_contact=impact,
        attack_release_mps=v.tolist() if v is not None else None,
        attack_stable_two_foot_landing_s=env.first_stable_landing if use_jump else None,
        opening_decision=opening,
        opening_mode=opening_mode,
        role_decisions=pl.decisions,
        plans=env.plan_records,
        strokes=env.strokes,
        crossings=env.crossings,
      )
      return court, result, env.frames
  finally:
    warm.close()
    attack.close()


def summarize(trials):
  return dict(
    trials=len(trials),
    feed_seeds=sorted({r["feed_seed"] for r in trials}),
    first_real_contacts=sum(bool(r["strokes"]) for r in trials),
    first_real_net_returns=sum(
      bool(r["crossings"] and cork_cleared_net(r["crossings"][0])) for r in trials
    ),
    hits_sum=sum(r["physical_contacts"] for r in trials),
    registered_net_returns_sum=sum(r["registered_returns"] for r in trials),
    legal_net_returns_sum=sum(
      sum(map(cork_cleared_net, r["crossings"])) for r in trials
    ),
    max_single_rally_returns=max(r["registered_returns"] for r in trials),
    max_single_rally_strict_returns=max(
      sum(map(cork_cleared_net, r["crossings"])) for r in trials
    ),
    terminal_counts=dict(Counter(r["terminal"] for r in trials)),
    strict_opening_smashes=sum(r["strict_opening_smash"] for r in trials),
    strict_opening_followed_by_defense=sum(
      r["strict_opening_smash"] and r["strict_defense_net_return"] for r in trials
    ),
    strict_opening_defense_and_followup=sum(
      r["strict_opening_smash"]
      and r["strict_defense_net_return"]
      and r["continuation_after_defense"]
      for r in trials
    ),
    reached_time_limit=sum(r["terminal"] == "time_limit" for r in trials),
    executed_role_strokes={
      name: sum(
        d["player"] == name and d["contact_executed"]
        for r in trials
        for d in r["role_decisions"]
      )
      for name in PLAYERS
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument(
    "--opening", choices=("prescribed", "policy"), default="prescribed"
  )
  parser.add_argument("--seconds", type=float, default=5)
  parser.add_argument(
    "--cases",
    nargs="+",
    default=None,
  )
  parser.add_argument("--model", type=Path, default=WEIGHTS.parent / "power_frontcourt")
  parser.add_argument(
    "--profiles", type=Path, default=WEIGHTS.parent / "athletes_intent_expanded"
  )
  args = parser.parse_args()
  custom_cases = args.cases is not None
  if not custom_cases:
    args.cases = (
      [f"78856/{s}" for s in range(79301, 79309)]
      if args.opening == "policy"
      else ["78856/79231", "78856/79232", "78856/79233", "78857/79234"]
    )
  args.out.mkdir(exist_ok=True, parents=True)
  torch.set_num_threads(1)
  head_paths = [args.profiles / (p + ".pt") for p in PLAYERS]
  heads = [IntentPolicy.load(p) for p in head_paths]
  style_paths = [WEIGHTS.parent / "athletes_fullcourt" / (p + ".json") for p in PLAYERS]
  styles = [PlayerStyle.load(p) for p in style_paths]
  report = dict(
    protocol="First shot is explicitly prescribed to FrontStrike as a jumping smash. Both subsequent roles decide on each released live shuttle, including failed attempts. No natural opening-smash frequency is estimated.",
    cases=args.cases,
    receiver_placement_envelope_m={"depth": 0.14, "lateral": 0.13},
    physical_dt=PHYSICS_DT,
    role_checkpoint_sha256={
      str(p): hashlib.sha256(p.read_bytes()).hexdigest()
      for p in head_paths
      + style_paths
      + [
        args.model / "smash.pt",
        args.model / "robust_actions.npy",
        WEIGHTS.parent / "g1_cooperative_stroke.npz",
      ]
    },
    trials=[],
  )
  order = list(args.cases)
  if args.opening == "policy":
    report["protocol"] = (
      "Fixed frontcourt high feed; each independently seeded Lee policy samples all seven families on observed live state before any racket touch. Only smash enables FrontStrike. Others execute the sampled ground return. No observed predecessor is supplied on the initial feed; opening line and zone only affect the ground branch."
    )
    choices = {}

    def preview(cases):
      for case in cases:
        fs, rs = map(int, case.split("/"))
        choices[case] = run(
          args.model,
          heads,
          styles,
          [-1.70, 0.52],
          fs,
          rs,
          1,
          args.seconds,
          "policy",
          True,
        )

    preview(order)
    if (
      not custom_cases and len({v["family"] == "smash" for v in choices.values()}) == 1
    ):
      extra = [f"78856/{n}" for n in range(79309, 79317)]
      order.extend(extra)
      preview(extra)
    report["cases"] = list(order)
    report["opening_choices_before_execution"] = choices
    report["conditional_family_counts"] = {
      f: sum(v["family"] == f for v in choices.values()) for f in FAMILIES
    }
    (args.out / "opening_choices.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    # Execute the first of each branch first, then every remaining predeclared seed.
    priority = []
    for yes in (True, False):
      priority.extend(
        [k for k in order if (choices[k]["family"] == "smash") == yes][:1]
      )
    order = priority + [k for k in order if k not in priority]
    print(
      "predeclared choices", [(k, v["family"]) for k, v in choices.items()], flush=True
    )
  best = None
  for case in order:
    feed_id, role_id = map(int, case.split("/"))
    court, r, frames = run(
      args.model,
      heads,
      styles,
      [-1.70, 0.52],
      feed_id,
      role_id,
      args.workers,
      args.seconds,
      args.opening,
    )
    if args.opening == "policy":
      initial = report["opening_choices_before_execution"][case]
      if any(
        r["opening_decision"][k] != initial[k]
        for k in (
          "family",
          "direction",
          "zone_lane_depth",
          "ball_at_decision_xyz",
          "ball_at_decision_velocity_mps",
        )
      ):
        raise RuntimeError(
          "Live pre-touch decision differed from the preregistered identical feed."
        )
    report["trials"].append(r)
    report["summary"] = summarize(report["trials"])
    rank = (
      int(
        r["strict_opening_smash"]
        and r["strict_defense_net_return"]
        and r["continuation_after_defense"]
      ),
      int(r["strict_opening_smash"] and r["strict_defense_net_return"]),
      r["registered_returns"],
      r["physical_contacts"],
    )
    if best is None or rank > best:
      write_video(
        court,
        frames,
        args.out / "role_continuous.mp4",
        profiles=True,
        strokes=r["strokes"],
      )
      best = rank
      report["video_case"] = case
    (args.out / "summary.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(case, rank, r["live_seconds"], r["terminal"], flush=True)


if __name__ == "__main__":
  main()
