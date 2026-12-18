"""Play a designated jumping opener and its live return with either athlete on attack."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from supermimic.scripts.render_power_smash import render_smash

from .athletes import PlayerStyle
from .attack_search import FrontStrike
from .curved_net import select_net
from .deep_smash import BalancedRearJump, DeepSmash
from .fast_smash import FastSmash
from .footwork import WEIGHTS
from .front_defense import FrontCourt, LiveMatch
from .high_jump import HighJump
from .intent_rl import IntentPolicy
from .role_front_defense import PLAYERS, RoleDefense
from .scene import SIDES
from .smash_rl import StrikeActor, attack_position
from .stroke_model import StrokeModel


def play(args):
  model_dir = WEIGHTS.parent / "power_frontcourt"
  ckpt = torch.load(model_dir / "smash.pt", weights_only=True, map_location="cpu")
  actor = StrikeActor().eval()
  actor.load_state_dict(ckpt["actor"])
  bias = np.load(model_dir / "robust_actions.npy")
  side = SIDES.index(args.side)
  court = FrontCourt(hands=("left", "right"))
  distance = (
    args.attack_depth if args.attack_depth is not None else ckpt["net_distance"]
  )
  court.shift = attack_position(court, distance)
  court.feed_offset = np.asarray(args.feed_offset)
  defender = court.model.joint(SIDES[1 - side] + "/floating_base_joint").qposadr[0]
  court.model.key_qpos[0, defender : defender + 2] = [
    (1 - 2 * side) * args.defense_depth,
    args.defense_y,
  ]
  court.seed = args.seed
  court.ground_balance = args.ground_balance
  court.attack_rng = np.random.default_rng(108 + args.seed)
  if args.controller != "previous":
    prior = np.load(args.prior)[side] if args.prior else None
    controller = DeepSmash if args.controller == "rear" else FastSmash
    if args.whole_body:
      from .body_smash import BodySmash

      controller = BodySmash
    attack = controller(
      court,
      side,
      actor,
      bias,
      args.workers,
      rounds=args.rounds,
      samples=args.samples,
      prior=prior,
      checkpoint=args.checkpoint,
      leg_checkpoint=args.leg_checkpoint,
    )
    if args.controller == "rear":
      attack.refine = args.refine_face
  else:
    attack = FrontStrike(court, side, actor, bias, args.workers)
  if args.jump_legs:
    if args.brace:
      params = json.loads(args.jump_legs.read_text())["parameters"]
      attack.jump = BalancedRearJump(court, side, params, args.brace)
    else:
      attack.jump = HighJump.load(court, side, args.jump_legs)
  if args.horizon is not None:
    attack.horizon = args.horizon
  court.attack = attack
  heads = [
    IntentPolicy.load(WEIGHTS.parent / "athletes_intent_expanded" / (p + ".pt"))
    for p in PLAYERS
  ]
  styles = [
    PlayerStyle.load(WEIGHTS.parent / "athletes_fullcourt" / (p + ".json"))
    for p in PLAYERS
  ]
  inverse = StrokeModel.load(WEIGHTS.parent / "g1_cooperative_stroke.npz")
  try:
    with RoleDefense(
      court, args.workers, inverse, heads, styles, args.role_seed
    ) as defender_policy:
      env = LiveMatch(court, args.seed, args.seconds)
      while not env.reason and not env.release:
        env.step(court.ready)
      observed = 0
      while not env.reason:
        if len(env.strokes) > observed:
          observed = len(env.strokes)
          defender_policy.return_ball(env, int(env.judge.receiver.item()))
        else:
          env.prepare(court.ready, 100)
      velocity = env.attack_release
      hit = env.attack_impact
      net = env.crossings[0] if env.crossings else None
      landing = env.earliest_landing
      takeoff = hit.get("takeoff_s") if hit else None
      result = dict(
        input={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        opening="One conditioned high feed and a prescribed jumping attack. Subsequent strokes use both athlete intent policies online.",
        initial=env.serve_state,
        attack_plan=env.attack_plan,
        attack_contact=hit,
        release_mps=velocity.tolist() if velocity is not None else None,
        release_speed_mps=float(np.linalg.norm(velocity))
        if velocity is not None
        else None,
        downward_angle_deg=float(
          np.rad2deg(np.arctan2(-velocity[2], np.linalg.norm(velocity[:2])))
        )
        if velocity is not None
        else None,
        landing_s=landing,
        supported_and_upright_s=env.first_stable_landing,
        airborne_s=round(landing - takeoff, 4)
        if landing is not None and takeoff is not None
        else None,
        terminal=env.reason,
        terminal_geoms=env.terminal_geoms,
        live_seconds=round(env.data.time - env.start, 4),
        strokes=env.strokes,
        crossings=env.crossings,
        decisions=defender_policy.decisions,
      )
      args.out.parent.mkdir(parents=True, exist_ok=True)
      args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
      )
      if args.video:
        if hit is None or velocity is None or any(hit["feet"]):
          raise ValueError("Episode did not produce an airborne racket release")
        args.video.parent.mkdir(parents=True, exist_ok=True)
        render_smash(
          court.model,
          env.frames,
          args.video,
          side,
          distance,
          velocity,
          hit["sole_clearance_m"],
          net["cork_clearance_m"] if net else None,
          contacts=env.strokes,
        )
      print(
        args.side,
        args.seed,
        result["release_speed_mps"],
        result["downward_angle_deg"],
        len(env.strokes),
        len(env.crossings),
        result["live_seconds"],
        env.reason,
        flush=True,
      )
  finally:
    attack.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--side", choices=SIDES, default="near")
  parser.add_argument(
    "--controller", choices=("previous", "fast", "rear"), default="fast"
  )
  parser.add_argument("--net", choices=("bwf", "flat"), default="bwf")
  parser.add_argument("--seed", type=int, default=78856)
  parser.add_argument("--role-seed", type=int, default=79231)
  parser.add_argument(
    "--ground-balance",
    action="store_true",
    help="Ankle stabilization after landing and during the opponent's return",
  )
  parser.add_argument("--defense-depth", type=float, default=1.70)
  parser.add_argument("--defense-y", type=float, default=0.52)
  parser.add_argument(
    "--attack-depth", type=float, help="Attacker's settled start depth in metres"
  )
  parser.add_argument(
    "--horizon", type=float, help="Time to the predicted attacking contact"
  )
  parser.add_argument(
    "--feed-offset",
    nargs=3,
    type=float,
    default=[0.0, 0.0, 0.0],
    metavar=("X", "Y", "Z"),
  )
  parser.add_argument("--rounds", type=int, default=6)
  parser.add_argument("--samples", type=int, default=28)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--seconds", type=float, default=8.0)
  parser.add_argument("--prior", type=Path)
  parser.add_argument("--checkpoint", type=Path, help="Frozen swing residual policy")
  parser.add_argument(
    "--refine-face",
    action="store_true",
    help="Refine racket angle and timing on rear-court releases",
  )
  parser.add_argument("--leg-checkpoint", type=Path, help="Fitted six-motor leg policy")
  parser.add_argument(
    "--jump-legs", type=Path, help="Use a fitted high-jump leg option"
  )
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--video", type=Path)
  parser.add_argument("--brace", nargs=3, type=float, metavar=("HIP", "ANKLE", "STEP"))
  parser.add_argument(
    "--whole-body",
    action="store_true",
    help="Search rear-court counter-arm and waist motion",
  )
  args = parser.parse_args()
  if args.brace and not args.jump_legs:
    parser.error("--brace requires a high-jump leg checkpoint")
  if args.whole_body and args.controller != "rear":
    parser.error("--whole-body requires the rear-court controller")
  torch.set_num_threads(1)
  with select_net(args.net):
    play(args)


if __name__ == "__main__":
  main()
