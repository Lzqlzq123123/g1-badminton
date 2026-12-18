"""Train the inverse stroke model and measure continuous physical G1 rallies."""

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from supermimic.badminton.athletes import PlayerStyle
from supermimic.badminton.cooperative import CooperativeCourt
from supermimic.badminton.match import play_match
from supermimic.badminton.stroke import StrokePlanner
from supermimic.badminton.stroke_model import StrokeModel

DEFAULT_MODEL = Path("../checkpoints/g1_cooperative_stroke.npz")
TRAIN_SEEDS = [*range(20, 28), *range(42, 50)]
TEST_SEEDS = list(range(9101, 9113))


def seeds_from_text(value):
  seeds = []
  for part in value.split(","):
    ends = part.split("..")
    if len(ends) == 2:
      first, last = map(int, ends)
      seeds.extend(range(first, last + 1))
    else:
      seeds.append(int(part))
  if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
    raise argparse.ArgumentTypeError("Use unique nonnegative seeds, e.g. 19,30..35")
  return seeds


def players(profile_dir, exchange="sustained"):
  if not profile_dir:
    return CooperativeCourt(exchange=exchange), None
  profiles = [
    PlayerStyle.load(Path(profile_dir) / (slug + ".json"))
    for slug in ("lin_dan", "lee_chong_wei")
  ]
  return CooperativeCourt(hands=("left", "right"), exchange=exchange), profiles


def model_fingerprints(model_path, profile_dir):
  files = [Path(model_path)]
  if profile_dir:
    for name in ("lin_dan", "lee_chong_wei"):
      config = Path(profile_dir) / (name + ".json")
      files.append(config)
      student = json.loads(config.read_text()).get("student")
      if student:
        files.append(config.parent / student)
  return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def simulate_one(config):
  seed, seconds, workers, model_path, collect, profile_dir, exchange = config
  court, profiles = players(profile_dir, exchange)
  prior = StrokeModel.load(model_path) if model_path else None
  samples = []
  with StrokePlanner(court, workers, prior, profiles) as planner:
    result = play_match(
      court, planner, seed, seconds, training_samples=samples if collect else None
    )
  return result, samples


def shot_execution(results):
  by_family, by_line = {}, {}
  for r in results:
    for i, hit in enumerate(r["strokes"]):
      intent = hit.get("intent")
      if not intent:
        continue
      family = by_family.setdefault(
        intent["family"], dict(hits=0, net_heights=[], racket_speeds=[])
      )
      line = by_line.setdefault(intent["direction"], [])
      family["hits"] += 1
      family["racket_speeds"].append(hit["racket_speed"])
      # Each legal hit has at most one following legal crossing, and no later
      # hit can precede that crossing.
      if i < len(r["crossings"]):
        family["net_heights"].append(r["crossings"][i]["height"])
      if i + 1 < len(r["strokes"]):
        line.append(abs(r["strokes"][i + 1]["position"][1] - hit["position"][1]))
  return dict(
    by_intended_family={
      k: dict(
        hits=v["hits"],
        over_net=len(v["net_heights"]),
        mean_actual_net_height_m=float(np.mean(v["net_heights"]))
        if v["net_heights"]
        else None,
        mean_actual_racket_speed_mps=float(np.mean(v["racket_speeds"])),
      )
      for k, v in by_family.items()
    },
    by_intended_direction={
      k: dict(
        received=len(v), mean_absolute_lateral_travel_m=float(np.mean(v)) if v else None
      )
      for k, v in by_line.items()
    },
  )


def summarize(results, seconds):
  returns = np.array([r["returns"] for r in results])
  durations = np.array([r["seconds"] for r in results])
  return dict(
    episodes=len(results),
    seconds_per_trial=seconds,
    completed_horizon=sum(r["reason"] == "time_limit" for r in results),
    reached_30_seconds=int((durations >= 30 - 1e-6).sum()),
    median_seconds=float(np.median(durations)),
    mean_returns=float(returns.mean()),
    median_returns=float(np.median(returns)),
    min_returns=int(returns.min()),
    max_returns=int(returns.max()),
    falls=sum(r["reason"] == "fall" for r in results),
  )


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest="mode", required=True)
  for name in ("train", "evaluate", "play"):
    p = sub.add_parser(name)
    p.add_argument(
      "--exchange",
      choices=("sustained", "placement"),
      default="sustained",
      help="Cooperative returns to the racket-side area, or a wider placement drill",
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--seconds", type=float, default=11 if name == "train" else 30)
    p.add_argument(
      "--workers", type=int, default=6, help="Native physics threads per court"
    )
    if name != "train":
      p.add_argument(
        "--profiles",
        type=Path,
        help="Directory containing the Lin Dan and Lee Chong Wei style models",
      )
    if name == "play":
      p.add_argument("--seed", type=int, default=9101)
      p.add_argument("--report", type=Path)
      p.add_argument("--video", type=Path, help="Write a normal-speed MP4")
      p.add_argument(
        "--viewer", action="store_true", help="Open the native interactive viewer"
      )
    else:
      p.add_argument(
        "--seeds",
        type=seeds_from_text,
        default=TRAIN_SEEDS if name == "train" else TEST_SEEDS,
      )
      p.add_argument("--jobs", type=int, default=1)
      p.add_argument("--report", type=Path)
  args = parser.parse_args(argv)
  if args.seconds <= 0 or args.workers < 1 or getattr(args, "jobs", 1) < 1:
    parser.error("seconds, workers and jobs must be positive")
  if args.mode == "play":
    court, profiles = players(args.profiles, args.exchange)
    viewer = None

    def observe(data):
      nonlocal viewer
      if viewer is None:
        import mujoco.viewer

        from supermimic.badminton.recording import set_camera

        viewer = mujoco.viewer.launch_passive(court.model, data)
        set_camera(viewer.cam)
      viewer.sync()
      return viewer.is_running()

    try:
      with StrokePlanner(
        court, args.workers, StrokeModel.load(args.model), profiles
      ) as planner:
        result = play_match(
          court,
          planner,
          args.seed,
          args.seconds,
          record=bool(args.video),
          observer=observe if args.viewer else None,
        )
      result["models_sha256"] = model_fingerprints(args.model, args.profiles)
      if profiles:
        result["shot_execution"] = shot_execution([result])
      if args.video:
        from supermimic.badminton.recording import write_video

        args.video.parent.mkdir(parents=True, exist_ok=True)
        write_video(
          court, result.pop("frames"), args.video, profiles, result["strokes"]
        )
      if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
      print(json.dumps(result))
    finally:
      if viewer:
        viewer.close()
    return
  train = args.mode == "train"
  configs = [
    (
      seed,
      args.seconds,
      args.workers,
      None if train else args.model,
      train,
      getattr(args, "profiles", None),
      args.exchange,
    )
    for seed in args.seeds
  ]
  pool = (
    ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn"))
    if args.jobs > 1
    else None
  )
  results, samples = [], []
  start = time.monotonic()
  try:
    runs = pool.map(simulate_one, configs) if pool else map(simulate_one, configs)
    for result, examples in runs:
      results.append(result)
      samples.extend(examples)
      print(
        f"seed {result['seed']}  {result['seconds']:.3f} s  {result['returns']} returns  {result['reason']}",
        flush=True,
      )
  finally:
    if pool:
      pool.shutdown()
  report = dict(
    summary=summarize(results, args.seconds),
    wall_seconds=round(time.monotonic() - start, 2),
    episodes=results,
  )
  if train:
    if len(samples) < 2:
      raise RuntimeError("Fewer than two successful strokes in the training trials")
    features, actions = zip(*samples, strict=True)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    StrokeModel.fit(features, actions).save(args.model)
    report["training_strokes"] = len(samples)
  if not train:
    if args.profiles:
      report["shot_execution"] = shot_execution(results)
    report["models_sha256"] = model_fingerprints(args.model, args.profiles)
  if args.report:
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
  main()
