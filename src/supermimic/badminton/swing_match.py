"""Measure paired native rallies with and without phase-dependent racket-arm motion."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from supermimic.scripts.train_mobile_badminton import MobilePrior

from .athletes import PlayerStyle
from .continuation_match import ContinuationPlanner
from .expressive_swing import MOTION, ExpressiveSwing
from .footwork import WEIGHTS
from .fullcourt_jump import JumpFullCourt
from .intent_rl import IntentPolicy
from .match import play_match
from .power_match import MobileLearnedSmash
from .rally_value import RallyValue
from .recording import write_video
from .smash_rl import StrikeActor


class SwingPlanner(ExpressiveSwing, ContinuationPlanner):
  pass


def play(
  seed, scale, reach, seconds, workers, out, guard=0.09, shape=None, metered=False
):
  root = WEIGHTS.parent
  names = ("lin_dan", "lee_chong_wei")
  heads = [
    IntentPolicy.load(root / "athletes_intent_expanded" / (n + ".pt")) for n in names
  ]
  profiles = [
    PlayerStyle.load(root / "athletes_fullcourt" / (n + ".json")) for n in names
  ]
  attack = StrikeActor().eval()
  attack.load_state_dict(
    torch.load(root / "power_rl/smash.pt", weights_only=True)["actor"]
  )
  court = JumpFullCourt(
    jump_mode="policy",
    serve="standard",
    fast_approach=not reach,
    jump_factory=partial(
      MobileLearnedSmash, actor=attack, workers=workers, proposals=12
    ),
  )
  try:
    with SwingPlanner(
      court,
      workers,
      MobilePrior.load(root / "g1_moving_aligned.npz"),
      profiles,
      heads,
      reach or None,
      critic=RallyValue.load(root / "power_rally_offline/critic.npz"),
    ) as planner:
      planner.swing_scale = scale
      planner.swing_guard = guard
      planner.swing_metered = metered
      if shape is not None:
        planner.set_swing_prior(shape)
      result = play_match(court, planner, seed, seconds, record=True)
      frames = result.pop("frames")
      trace = np.asarray(result.pop("swing_trace"))
      name = f"{seed}_scale{scale:g}" + (f"_guard{guard:g}" if guard != 0.09 else "")
      if shape is not None:
        name += "_shape"
      if metered:
        name += "_metered"
      result["swing_turn_sources"] = planner.swing_sources
      np.savez_compressed(
        out / (name + ".npz"),
        sample=trace,
        channels=result["swing_channels"],
        qpos_50hz=np.asarray([f[0] for f in frames]),
      )
      result["settings"] = dict(
        swing_shape_prior_sha256=planner.swing_prior_sha256,
        time_and_reach_adaptive=metered,
        swing_scale=scale,
        guard_s=guard,
        reach_m=reach or None,
        limit_s=seconds,
        contact_control_hz=2000,
        planning="physical continuation",
        motion_checkpoint_sha256=hashlib.sha256(MOTION.read_bytes()).hexdigest(),
        trace_path=name + ".npz",
        pose_source="Role, selected family, pooled monocular pose prototypes at four swing phases. The forearm, hand and trunk rotation mapping is an engineered G1 motor realization.",
      )
      (out / (name + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
      )
      write_video(court, frames, out / (name + ".mp4"), profiles, result["strokes"])
      print(
        name,
        result["seconds"],
        result["hits"],
        result["returns"],
        result["reason"],
        flush=True,
      )
  finally:
    court.close()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--seed", type=int, default=98432)
  p.add_argument("--metered", action="store_true")
  p.add_argument("--shape", type=Path)
  p.add_argument("--guard", type=float, default=0.09)
  p.add_argument("--scale", type=float, required=True)
  p.add_argument("--seconds", type=float, default=8)
  p.add_argument("--reach", type=float, default=0.0)
  p.add_argument("--workers", type=int, default=4)
  p.add_argument("--out", type=Path, required=True)
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(1)
  play(
    a.seed, a.scale, a.reach, a.seconds, a.workers, a.out, a.guard, a.shape, a.metered
  )


if __name__ == "__main__":
  main()
