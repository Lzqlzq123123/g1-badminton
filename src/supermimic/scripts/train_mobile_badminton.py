"""Distil complete moving-player contact rollouts and evaluate on fresh serves."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from supermimic.badminton.athletes import PlayerStyle
from supermimic.badminton.footwork import WEIGHTS
from supermimic.badminton.fullcourt import FullCourt, MovingStrokePlanner
from supermimic.badminton.fullcourt_jump import JumpFullCourt, JumpMovingPlanner
from supermimic.badminton.match import play_match
from supermimic.badminton.stroke_model import StrokeModel
from supermimic.scripts.cooperative_badminton import (
  model_fingerprints,
  seeds_from_text,
  summarize,
)


class MobilePrior:
  """Local correction to the pretrained inverse model in moving contact states."""

  def __init__(self, base, residual=None):
    self.base, self.residual = base, residual

  def predict(self, features):
    base = self.base.predict(features[: self.base.mean.size])
    if self.residual is None:
      return base
    local = self.residual
    score = local.kernel(
      ((features - local.mean) / local.scale)[None], local.centers
    ).max()
    return base + score * local.predict(features)

  @classmethod
  def load(cls, path):
    with np.load(path, allow_pickle=False) as saved:
      if "base_mean" not in saved:
        return cls(StrokeModel.load(path))

      def unpack(prefix):
        return StrokeModel(
          **{k: saved[prefix + k] for k in StrokeModel.__dataclass_fields__}
        )

      return cls(unpack("base_"), unpack("residual_"))

  def fit(self, features, actions):
    base = np.array([self.base.predict(x[: self.base.mean.size]) for x in features])
    return MobilePrior(self.base, StrokeModel.fit(features, actions - base))

  def save(self, path):
    np.savez_compressed(
      path,
      **{
        prefix + name: value
        for prefix, model in (("base_", self.base), ("residual_", self.residual))
        for name, value in vars(model).items()
      },
    )


class MobilePlanner(MovingStrokePlanner):
  def stroke_features(self, data, side, point, common):
    sign = 1 - 2 * side
    pelvis = self.court.pelves[side]
    heading = data.xmat[pelvis].reshape(3, 3)
    local_contact = heading.T @ (point - data.xpos[pelvis])
    joint = self.model.joint(("near", "far")[side] + "/floating_base_joint")
    root_vel = heading.T @ data.qvel[joint.dofadr[0] : joint.dofadr[0] + 3]
    distance = self.destination - point[:2]
    hand = self.arms[side].handed
    return np.r_[
      common,
      local_contact * [1, hand, 1],
      root_vel * [1, hand, 1],
      sign * distance * [1, hand],
      data.xpos[pelvis, 2],
    ]


class JumpMobilePlanner(MobilePlanner, JumpMovingPlanner):
  """Use the mobile inverse model for ground strokes and live-ball aerial control."""


def trial(settings):
  seed, args = settings
  profiles = [
    PlayerStyle.load(args.profiles / (p + ".json"))
    for p in ("lin_dan", "lee_chong_wei")
  ]
  samples = []
  record = args.video is not None and seed == args.seeds[0]
  with ExitStack() as resources:
    if args.jump == "off":
      court = FullCourt(serve=args.serve, fast_approach=args.fast_approach)
      controller = MobilePlanner
    else:
      court = JumpFullCourt(
        serve=args.serve, jump_mode=args.jump, fast_approach=args.fast_approach
      )
      resources.callback(court.close)
      controller = JumpMobilePlanner
    planner = resources.enter_context(
      controller(
        court,
        args.workers,
        MobilePrior.load(args.model),
        profiles,
        reach=args.reach or None,
      )
    )
    result = play_match(
      court,
      planner,
      seed,
      args.seconds,
      training_samples=samples,
      record=record,
    )
  if record:
    from supermimic.badminton.recording import write_video

    write_video(court, result.pop("frames"), args.video, profiles, result["strokes"])
  widths = np.array(result["pelvis_max_xy"]) - np.array(result["pelvis_min_xy"])
  result["pelvis_depth_span_m"], result["pelvis_lateral_span_m"] = widths.T.tolist()
  return result, samples


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("mode", choices=("train", "evaluate"))
  p.add_argument("--model", type=Path)
  p.add_argument(
    "--profiles", type=Path, default=Path("../checkpoints/athletes_fullcourt")
  )
  p.add_argument("--output", type=Path)
  p.add_argument("--report", type=Path, required=True)
  p.add_argument(
    "--fast-approach",
    action=argparse.BooleanOptionalAction,
    default=None,
    help="Accelerate for long intercepts with a braking reserve",
  )
  p.add_argument("--video", type=Path, help="Record the first requested seed")
  p.add_argument(
    "--serve",
    choices=("standard", "rear-left", "rear-right", "front-left", "front-right"),
    default="standard",
  )
  p.add_argument(
    "--jump",
    choices=("policy", "off", "opportunity"),
    help="Control for descending, reachable high balls",
  )
  p.add_argument("--seconds", type=float, default=15)
  p.add_argument("--reach", type=float, help="0 allows the full tactical destination")
  p.add_argument("--workers", type=int, default=5)
  p.add_argument("--jobs", type=int, default=2)
  p.add_argument("--seeds", type=seeds_from_text, required=True)
  args = p.parse_args(argv)
  if args.model is None:
    weights = Path("../checkpoints")
    aligned = weights / "g1_moving_aligned.npz"
    args.model = (
      aligned
      if args.mode == "evaluate" and aligned.is_file()
      else weights / "g1_cooperative_stroke.npz"
    )
  if args.jump is None:
    args.jump = "off" if args.mode == "train" else "policy"
  if args.reach is None:
    args.reach = 0.28 if args.mode == "train" else 0.0
  if args.fast_approach is None:
    args.fast_approach = args.mode == "evaluate" and args.reach == 0
  if args.mode == "train" and args.output is None:
    p.error("Training requires --output")
  if min(args.workers, args.jobs, args.seconds) <= 0 or args.reach < 0:
    p.error("Invalid duration, CPU count or lead distance")
  fingerprints = model_fingerprints(args.model, args.profiles)
  for name in ("stand.onnx", "walk.onnx"):
    fingerprints[name] = hashlib.sha256((WEIGHTS / name).read_bytes()).hexdigest()
  code = Path(__file__).resolve().parents[1]
  files = [
    *sorted((code / "badminton").glob("*.py")),
    code / "badminton/shuttle.xml",
    Path(__file__),
  ]
  sources = {
    str(f.relative_to(code)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files
  }
  examples, episodes, sample_ids = [], [], []
  fit_counts = {}
  with ProcessPoolExecutor(
    args.jobs, mp_context=multiprocessing.get_context("spawn")
  ) as pool:
    for result, rows in pool.map(trial, ((s, args) for s in args.seeds)):
      episodes.append(result)
      examples.extend(rows)
      fit_counts[result["seed"]] = len(rows)
      sample_ids.extend([result["seed"]] * len(rows))
      print(
        result["seed"], result["hits"], result["returns"], result["reason"], flush=True
      )
  report = dict(
    summary=summarize(episodes, args.seconds),
    episodes=episodes,
    profiles=str(args.profiles),
    models_sha256=fingerprints,
    source_sha256=sources,
    lead_limit_m=args.reach or None,
    serve_curriculum=args.serve,
    fast_approach=args.fast_approach,
    jump_selection=args.jump,
    successful_contact_examples=len(examples),
  )
  if args.mode == "train":
    if len(examples) < 2:
      raise RuntimeError("Insufficient physical returns")
    features, actions = map(np.asarray, zip(*examples, strict=True))
    model = MobilePrior.load(args.model).fit(features, actions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    report["fit_feature_count"] = features.shape[1]
    example_file = args.report.with_name(args.report.stem + "_samples.npz")
    example_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
      example_file, observed_features=features, expert_actions=actions, seeds=sample_ids
    )
    report["fit_examples_by_seed"] = fit_counts
    report["samples"] = str(example_file)
  args.report.parent.mkdir(parents=True, exist_ok=True)
  args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
  main()
