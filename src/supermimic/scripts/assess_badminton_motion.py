"""Compare measured simulated joint motion with temporally held-out video poses."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.stats import wasserstein_distance

from supermimic.badminton.match import play_match
from supermimic.badminton.scene import SIDES
from supermimic.badminton.stroke import StrokePlanner
from supermimic.badminton.stroke_model import StrokeModel
from supermimic.scripts.cooperative_badminton import (
  DEFAULT_MODEL,
  model_fingerprints,
  players,
  seeds_from_text,
)
from supermimic.scripts.train_badminton_styles import (
  MOTOR_FEATURES,
  PLAYERS,
  motion_windows,
)


def projected_joints(court, frames):
  # Orthographic end-court projection. Compare motions only in this plane,
  # using the same 17-keypoint layout and torso scale as the real broadcast.
  elevation = np.deg2rad(18)
  joint_names = (
    "shoulder_pitch",
    "elbow",
    "wrist_roll",
    "hip_pitch",
    "knee",
    "ankle_pitch",
  )
  joints = np.array(
    [
      [
        court.model.joint(f"{side}/{hand}_{name}_joint").id
        for name in joint_names
        for hand in ("left", "right")
      ]
      for side in SIDES
    ]
  )
  data = mujoco.MjData(court.model)
  poses = []
  for q, _, _ in frames[::4]:
    data.qpos[:] = q
    mujoco.mj_kinematics(court.model, data)
    world = data.xanchor[joints]
    xy = np.zeros((2, 17, 3))
    xy[:, 5:, 0] = 180 * world[:, :, 1]
    xy[:, 5:, 1] = -180 * (
      world[:, :, 2] * np.cos(elevation) + world[:, :, 0] * np.sin(elevation)
    )
    xy[:, 5:, 2] = 1
    poses.append(xy)
  return np.array(poses)


def human_test(folder, player, hand, whole_matches=False):
  samples = []
  for path in sorted(folder.glob("*_coco17.npz")):
    with np.load(path, allow_pickle=False) as a:
      if player not in a:
        continue
      windows = motion_windows(a[player], a["times"], hand)
      if not len(windows):
        continue
      if whole_matches:
        samples.extend(windows[:, :-1])
        continue
      cutoff = np.quantile(windows[:, -1], 0.8) + 0.21
      samples.extend(windows[windows[:, -1] >= cutoff, :-1])
  return np.asarray(samples)


def distributions(sim, human):
  result = {}
  for j, key in enumerate(MOTOR_FEATURES):
    a, b = sim[:, j], human[:, j]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
      result[key] = None
      continue
    result[key] = dict(
      sim_median=float(np.median(a)),
      human_median=float(np.median(b)),
      wasserstein=float(wasserstein_distance(a, b)),
    )
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--profiles", type=Path, required=True)
  parser.add_argument(
    "--exchange", choices=("sustained", "placement", "fullcourt"), default="placement"
  )
  parser.add_argument("--lead", type=float, default=0.40)
  parser.add_argument(
    "--whole-unseen", type=Path, help="Directory of entirely held-out match clips"
  )
  parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
  parser.add_argument("--data", type=Path, default=Path("../athlete_data"))
  parser.add_argument("--seeds", type=seeds_from_text, default=[9751, 9752])
  parser.add_argument("--seconds", type=float, default=12)
  parser.add_argument("--report", type=Path, required=True)
  args = parser.parse_args()
  if args.exchange == "fullcourt":
    from supermimic.badminton.athletes import PlayerStyle
    from supermimic.badminton.fullcourt import FullCourt
    from supermimic.scripts.train_mobile_badminton import MobilePlanner, MobilePrior

    profiles = [PlayerStyle.load(args.profiles / (p + ".json")) for p in PLAYERS]
    court = FullCourt()
    controller = MobilePlanner(
      court, 4, MobilePrior.load(args.model), profiles, reach=args.lead or None
    )
  else:
    court, profiles = players(args.profiles, args.exchange)
    controller = StrokePlanner(court, 4, StrokeModel.load(args.model), profiles)
  simulated = {p: [] for p in PLAYERS}
  episodes = []
  with controller as planner:
    for seed in args.seeds:
      r = play_match(court, planner, seed, args.seconds, record=True)
      poses = projected_joints(court, r.pop("frames"))
      for i, who in enumerate(PLAYERS):
        poses_for_side = poses[:, i]
        windows = motion_windows(
          poses_for_side, np.arange(len(poses)) * 0.08, court.hands[i]
        )
        simulated[who].extend(windows[:, :-1])
      episodes.append(
        {k: r[k] for k in ("seed", "seconds", "hits", "returns", "reason")}
      )
  actual = {
    p: human_test(args.whole_unseen or args.data, p, h, bool(args.whole_unseen))
    for p, h in zip(PLAYERS, court.hands, strict=True)
  }
  comparisons = {}
  for who, other in zip(PLAYERS, reversed(PLAYERS), strict=True):
    sim = np.asarray(simulated[who]).reshape(-1, len(MOTOR_FEATURES))
    comparisons[who] = dict(
      sim_windows=len(sim),
      own_heldout_video_windows=len(actual[who]),
      own_video=distributions(sim, actual[who]),
      other_player_video=distributions(sim, actual[other]),
    )
  result = dict(
    exchange=args.exchange,
    human_test_source=str(args.whole_unseen or args.data),
    whole_match_holdout=bool(args.whole_unseen),
    virtual_camera_elevation_deg=18,
    sampling_hz=12.5,
    units="body lengths, body lengths/second, radians",
    models_sha256=model_fingerprints(args.model, args.profiles),
    episodes=episodes,
    comparison=comparisons,
  )
  args.report.parent.mkdir(exist_ok=True, parents=True)
  args.report.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
