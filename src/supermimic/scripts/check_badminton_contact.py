"""Matched-input counterfactual for the active players' first physical contact."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from supermimic.badminton.match import Match, play_match
from supermimic.badminton.stroke import StrokePlanner
from supermimic.badminton.stroke_model import StrokeModel
from supermimic.scripts.cooperative_badminton import (
  DEFAULT_MODEL,
  model_fingerprints,
  players,
)


def compare(profile_dir, model_path, seed, exchange):
  court, profiles = players(profile_dir, exchange)
  controls = []
  with StrokePlanner(court, 4, StrokeModel.load(model_path), profiles) as planner:
    reference = play_match(court, planner, seed, seconds=1.22, control_log=controls)
  if not reference["returns"]:
    raise ValueError("The reference rally needs a first return")
  receiving = reference["initial_serve"]["receiver"]
  face = court.model.geom(receiving + "/strings")
  normal, mask = int(face.contype[0]), int(face.conaffinity[0])
  contact_time = reference["strokes"][0]["time"]

  def run(enabled):
    face.contype[0], face.conaffinity[0] = (normal, mask) if enabled else (0, 0)
    env = Match(court, seed, 1.22, False)
    check = None
    for ctrl in controls:
      if env.reason:
        # The rally judge has stopped counting. Continue the paired physical
        # measurement through the same instant on both traces.
        env.data.ctrl[:] = ctrl
        mujoco.mj_step(court.model, env.data)
      else:
        env.step(ctrl)
      if check is None and env.data.time - env.start >= contact_time + 0.012:
        check = env.data.qvel[env.bv : env.bv + 3].tolist()
      if env.reason and check is not None:
        break
    return dict(
      initial_serve=env.serve_state,
      hits=len(env.strokes),
      returns=len(env.crossings),
      reason=env.reason or "end_of_motor_input",
      velocity_12ms_after_reference_hit=check,
    )

  try:
    ordinary, disabled = run(True), run(False)
  finally:
    face.contype[0], face.conaffinity[0] = normal, mask
  if ordinary["initial_serve"] != disabled["initial_serve"]:
    raise RuntimeError("Mismatched initial conditions")
  if (
    ordinary["returns"] != reference["returns"] or ordinary["hits"] != reference["hits"]
  ):
    raise RuntimeError("Motor sequence did not reproduce the reference contact")
  if disabled["returns"] or disabled["hits"]:
    raise RuntimeError("A return was counted through the disabled face")
  return dict(
    seed=seed,
    exchange=exchange,
    models_sha256=model_fingerprints(model_path, profile_dir),
    same_motor_steps=len(controls),
    dt=court.model.opt.timestep,
    receiving_face=receiving + "/strings",
    reference_hit_s=contact_time,
    face_enabled=ordinary,
    face_disabled=disabled,
    motors_sha256=hashlib.sha256(np.asarray(controls).tobytes()).hexdigest(),
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--profiles", type=Path, default=Path("../checkpoints/athletes"))
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
  parser.add_argument(
    "--exchange", choices=("sustained", "placement"), default="sustained"
  )
  parser.add_argument("--seed", type=int, default=301)
  parser.add_argument("--report", type=Path, required=True)
  args = parser.parse_args()
  result = compare(args.profiles, args.model, args.seed, args.exchange)
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
