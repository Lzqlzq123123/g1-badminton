"""Compare two frozen style checkpoints on the original human observations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from supermimic.badminton.athletes import PlayerStyle
from supermimic.scripts.train_badminton_styles import (
  MOTOR_FEATURES,
  PLAYERS,
  heldout_scores,
  match_counts,
  match_payload,
  motion_windows,
)

# Times are on the original full broadcast clocks, in seconds. These are the
# exact peaks evaluated in athletes_aligned before additional videos were added.
POSE_FILES = {
  "england2018_12m_16m_coco17.npz": (
    "e8d0a1e49dcad3fc00c20fcbea084c40616f5d644287f7f1dbdf331c20f06269",
    720,
    {
      "lin_dan": [
        905.36,
        906.08,
        906.64,
        907.92,
        908.24,
        909.92,
        910.4,
        911.12,
        932.4,
        932.72,
        935.76,
        937.6,
        940.88,
      ],
      "lee_chong_wei": [
        905.52,
        906.56,
        907.2,
        907.76,
        908.48,
        910.8,
        935.44,
        936.24,
        936.88,
        939.44,
        940.32,
        940.88,
      ],
    },
  ),
  "london2012_09m_15m_coco17.npz": (
    "f964c94dd44a5c432325cfdb57c30c027b7b9f50f77ff98ac7a06711df0aaa6f",
    540,
    {
      "lin_dan": [878.64, 883.76],
      "lee_chong_wei": [871.28, 878.24, 878.56, 883.68],
    },
  ),
}
TACTICAL_FILES = {
  "lin_dan": (
    "taufik-hidayat-vs-lin-dan-2012-03-09.html",
    "d4b036ee574d05af6ff4bf06aa70b0112f21b25d2611018957fff88073984669",
  ),
  "lee_chong_wei": (
    "lee-chong-wei-vs-tommy-sugiarto-2018-06-30.html",
    "3881206272df3ff8e7b42e9a731b81eb32e9768a9cde26575c873ff4690aea23",
  ),
}


def digest(path):
  with path.open("rb") as fp:
    return hashlib.file_digest(fp, "sha256").hexdigest()


def require_digest(path, expected):
  if digest(path) != expected:
    raise ValueError(f"Frozen evaluation input has changed: {path}")


def old_motion_panels(data, who):
  full, distant = [], []
  for name, (expected, offset, stamps) in POSE_FILES.items():
    path = data / name
    require_digest(path, expected)
    with np.load(path, allow_pickle=False) as poses:
      windows = motion_windows(
        poses[who], poses["times"], "left" if who == "lin_dan" else "right"
      )
    for t in stamps[who]:
      indices = np.flatnonzero(abs((windows[:, -1] + offset) - t) < 1.0e-5)
      if len(indices) != 1:
        raise ValueError(f"Expected one original peak at {name} {t} for {who}")
      row = windows[indices[0], :-1]
      full.append(row)
      # The annotated 907.484 s England stroke used a clip from approximately
      # 906.9 to 907.9 s. Exclude the surrounding cluster for both players.
      if not (name.startswith("england") and 900 <= t <= 916):
        distant.append(row)
  return {"original": np.stack(full), "excluding_england_900_916s": np.stack(distant)}


def descriptor_mae(profile, windows):
  predictions = np.asarray(
    [
      [profile.motor["high" if w[0] > -0.12 else "low"][key] for key in MOTOR_FEATURES]
      for w in windows
    ]
  )
  mae = np.nanmean(np.abs(predictions - windows), axis=0)
  return dict(zip(MOTOR_FEATURES, mae.tolist(), strict=True))


def compare_metrics(before, after):
  return {
    "baseline": before,
    "candidate": after,
    "candidate_minus_baseline": {k: after[k] - old for k, old in before.items()},
  }


def compare(baseline, candidate, data, unseen=None):
  result = {
    "motion_definition": "Absolute descriptor error conditional on the human wrist-height class; "
    "compares the two motion-phase templates, not executed robot trajectories. Units: "
    "torso lengths, torso lengths per second and radians.",
    "tactical_definition": "Natural-log loss on unchanged per-match published annotations. Lower is better. "
    "Contextual pairs are a selected motif subset. The two matches are from different opponents.",
    "motion_sources": {
      k: {"sha256": v[0], "source_times_s": v[2]} for k, v in POSE_FILES.items()
    },
    "models": {},
    "players": {},
  }
  models = []
  for label, folder in (("baseline", baseline), ("candidate", candidate)):
    fingerprints = {}
    profiles = {}
    for who in PLAYERS:
      config = folder / f"{who}.json"
      profiles[who] = PlayerStyle.load(config)
      # Training scores normalise floating-point empirical height priors in place.
      profiles[who].heights = np.asarray(profiles[who].heights, dtype=float)
      weights = folder / json.loads(config.read_text())["student"]
      for path in (config, weights):
        fingerprints[path.name] = digest(path)
    result["models"][label] = {"directory": str(folder), "sha256": fingerprints}
    models.append(profiles)
  for who, other in zip(PLAYERS, reversed(PLAYERS), strict=True):
    name, expected = TACTICAL_FILES[who]
    path = data / "source" / name
    require_digest(path, expected)
    observations = match_counts(match_payload(path.read_text()), who)
    motion = {}
    for panel, windows in old_motion_panels(data, who).items():
      scores = [descriptor_mae(weights[who], windows) for weights in models]
      motion[panel] = {
        "windows": len(windows),
        "valid_by_feature": dict(
          zip(MOTOR_FEATURES, np.isfinite(windows).sum(axis=0).tolist(), strict=True)
        ),
        "mae": compare_metrics(*scores),
      }
    if unseen is not None:
      # These clips are held out by entire match. Check against both frozen
      # training inventories before measuring their complete motion windows.
      novel = {}
      trained_hashes = {
        v.get("pose_sha256")
        for folder in (baseline, candidate)
        for v in json.loads((folder / f"{who}.json").read_text())[
          "video_windows"
        ].values()
      }
      for path in sorted(unseen.glob("*_coco17.npz")):
        checksum = digest(path)
        if checksum in trained_hashes or path.name in POSE_FILES:
          raise ValueError(f"Training file present in unseen match panel: {path}")
        with np.load(path, allow_pickle=False) as clip:
          if who not in clip:
            continue
          windows = motion_windows(
            clip[who], clip["times"], "left" if who == "lin_dan" else "right"
          )
          if not len(windows):
            raise ValueError(f"No motion observations in {path} for {who}")
          features = windows[:, :-1]
        scores = [descriptor_mae(weights[who], features) for weights in models]
        novel[path.stem] = {
          "windows": len(features),
          "sha256": checksum,
          "mae": compare_metrics(*scores),
        }
      if not novel:
        raise ValueError(f"No match-disjoint pose observations for {who}")
      motion["unseen_matches"] = novel
    tactics = {}
    for label, player in (("own", who), ("swapped", other)):
      scores = [heldout_scores(weights[player], observations) for weights in models]
      tactics[label] = compare_metrics(
        *[{k: v for k, v in s.items() if k.endswith("_nll")} for s in scores]
      )
    counts, pairs, heights = observations
    result["players"][who] = {
      "motion": motion,
      "tactics": tactics,
      "heldout_match": name,
      "match_sha256": expected,
      "tagged_strokes": int(counts.sum()),
      "contextual_pairs": int(pairs.sum()),
      "height_observations": int(heights.sum()),
    }
  return result


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--baseline", type=Path, default=Path("../checkpoints/athletes_aligned")
  )
  p.add_argument("--candidate", type=Path, required=True)
  p.add_argument("--data", type=Path, default=Path("../athlete_data"))
  p.add_argument(
    "--unseen-poses", type=Path, help="Folder of broadcast clips held out by match"
  )
  p.add_argument("--report", type=Path, required=True)
  args = p.parse_args()
  result = compare(args.baseline, args.candidate, args.data, args.unseen_poses)
  args.report.parent.mkdir(exist_ok=True, parents=True)
  args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
