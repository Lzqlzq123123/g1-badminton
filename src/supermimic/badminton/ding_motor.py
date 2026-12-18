"""Static 2-D hitter pose at author-annotated contact frames in Ding et al."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from supermimic.badminton.additional_tactics import (
  ARCHIVE,
  ATHLETES,
  MATCHES,
  PAPER,
  REPOSITORY,
  SHOT_TYPES,
)

ARCHIVE_SHA256 = "35e76017fdc55362664e985c0e94019c78022347194d93a3506fab4d03c090d3"
# Actual one-hot columns in the published CSV, including push.
ENCODED_SHOTS = (
  "Serve",
  "Drop",
  "Smash",
  "Clear",
  "Lift",
  "Drive",
  "Block",
  "Push",
  "Net Kill",
  "Net Shot",
)
FEATURES = ("wrist_height", "offhand_height", "knee_flexion", "elbow_peak")


def snapshot(xy, is_left):
  """Use the same image-plane sign, torso scale and radians as motion_windows."""
  torso = np.linalg.norm(xy[[5, 6]].mean(axis=0) - xy[[11, 12]].mean(axis=0))
  if not np.isfinite(xy).all() or torso <= 9:
    return None
  sh, el, wr, off_sh, off_wr = (5, 7, 9, 6, 10) if is_left else (6, 8, 10, 5, 9)
  triples = np.array([[sh, el, wr], [11, 13, 15], [12, 14, 16]])
  upper = xy[triples[:, 0]] - xy[triples[:, 1]]
  lower = xy[triples[:, 2]] - xy[triples[:, 1]]
  length_a, length_b = np.linalg.norm(upper, axis=1), np.linalg.norm(lower, axis=1)
  # These CSVs have no confidence column. An angle of a collapsed limb is undefined.
  if np.minimum(length_a, length_b).min() <= max(1.0, 0.06 * torso):
    return None
  cos = (upper * lower).sum(axis=1) / (length_a * length_b)
  flex = np.pi - np.arccos(np.clip(cos, -1, 1))
  return [
    float((xy[sh, 1] - xy[wr, 1]) / torso),
    float((xy[off_sh, 1] - xy[off_wr, 1]) / torso),
    float(flex[1:].mean()),
    float(flex[0]),
  ]


def _read_archive(data_dir, player):
  named_player = ATHLETES[player]
  filename = Path(data_dir) / "source" / ARCHIVE
  if hashlib.sha256(filename.read_bytes()).hexdigest() != ARCHIVE_SHA256:
    raise ValueError(f"Unexpected author-archive digest for {filename}")
  records, rallies = [], {}
  with ZipFile(filename) as source:
    names = set(source.namelist())
    for match, opponents in MATCHES.items():
      if named_player not in opponents:
        continue
      matched = 0
      labels = sorted(
        s for s in names if s.startswith(f"stroke{match}/") and s.endswith(".csv")
      )
      for path in labels:
        rally = Path(path).stem
        features = f"S{match}/{rally}.csv"
        if features not in names:
          continue
        matched += 1
        with source.open(path) as raw:
          events = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))
        with source.open(features) as raw:
          rows = np.loadtxt(raw, delimiter=",", ndmin=2)
        if rows.shape != (len(events), 88) or not len(events):
          raise ValueError(f"Pose and annotation differ in {features}")
        frames = rows[:, 0]
        times = np.array([float(e["Start time"]) for e in events])
        if np.any(np.diff(frames) <= 0) or np.any(np.diff(times) <= 0):
          raise ValueError(f"Out-of-order stroke times in {features}")
        # Encoded frames and annotated times have different per-rally origins.
        # The release runs at 25 Hz. Cross-check intervals without altering pose.
        offsets = frames / 25.0 - times
        residuals = np.abs(offsets - np.median(offsets))
        for i, (e, row) in enumerate(zip(events, rows, strict=True)):
          name, side, shot = e["Player name"], e["Player"], e["Stroke Type"]
          action = row[75:85]
          side_bits = row[85:87].tolist()
          if (
            e["Row"] != "Hit"
            or int(e["Instance number"]) != i + 1
            or name not in opponents
            or side not in {"F", "B"}
            or side_bits != ([1, 0] if side == "B" else [0, 1])
            or not np.array_equal(action, np.eye(10)[ENCODED_SHOTS.index(shot)])
            or (i and events[i - 1]["Player name"] == name)
          ):
            raise ValueError(
              f"Pose-to-hitter alignment failed in {features}, row {i + 1}"
            )
          if name != named_player or shot not in SHOT_TYPES:
            continue
          # Reject >2-frame disagreement, visually implausible court ordering,
          # and undefined joint angles. Never differentiate consecutive hits.
          if residuals[i] > 2.0 / 25.0 + 1e-6 or not 0 <= row[4] < row[40] <= 1:
            continue
          xy = (row[41:75] if side == "F" else row[5:39]).reshape(17, 2)
          pose = snapshot(xy, player == "lin_dan")
          if pose is None:
            continue
          records.append(
            dict(
              match=f"S{match}",
              rally=rally,
              instance=i + 1,
              player=player,
              side="near" if side == "F" else "far",
              # Global normalized image position of the ankle midpoint.
              image_ankle_xy=(row[39:41] if side == "F" else row[3:5]).tolist(),
              frame=int(frames[i]),
              source_time_s=float(times[i]),
              alignment_residual_s=float(residuals[i]),
              family=SHOT_TYPES[shot],
              features=dict(zip(FEATURES, pose, strict=True)),
            )
          )
      rallies[f"S{match}"] = dict(
        opponents=opponents, label_files=len(labels), paired_files=matched
      )
  return records, rallies


def _summarize(records):
  result = {}
  for family in sorted({rec["family"] for rec in records}):
    selected = [rec for rec in records if rec["family"] == family]
    cells = defaultdict(list)
    for rec in selected:
      cells[rec["match"], rec["side"]].append([rec["features"][k] for k in FEATURES])
    by_match = defaultdict(list)
    for (match, _), values in cells.items():
      by_match[match].append(np.median(values, axis=0))
    vals = np.mean([np.mean(m, axis=0) for m in by_match.values()], axis=0)
    result[family] = dict(
      samples=len(selected),
      feature_samples=dict.fromkeys(FEATURES, len(selected)),
      features=dict(zip(FEATURES, vals.tolist(), strict=True)),
      matches=dict(Counter(rec["match"] for rec in selected)),
      court_ends=dict(Counter(rec["side"] for rec in selected)),
      rallies=len({(rec["match"], rec["rally"]) for rec in selected}),
    )
  return result


def load_static_motor(data_dir, player):
  """Return per-family static contact estimates and counts from author poses."""
  return _summarize(_read_archive(data_dir, player)[0])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("data_dir", type=Path)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  players = {}
  for player in ATHLETES:
    rows, audit = _read_archive(args.data_dir, player)
    players[player] = dict(
      by_family=_summarize(rows), source_rallies=audit, events=rows
    )
  report = dict(
    source=REPOSITORY,
    paper=PAPER,
    archive=ARCHIVE,
    archive_sha256=ARCHIVE_SHA256,
    notes="COCO image-plane joint angles and torso-normalized wrist heights at source hit frames. "
    "Near/far is camera end. Coordinates are image normalized. No continuous motion in this release.",
    players=players,
  )
  args.output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
