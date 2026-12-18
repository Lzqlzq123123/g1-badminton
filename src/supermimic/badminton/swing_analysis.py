"""Compare actual native wrist/elbow movement with named video action envelopes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from .cooperative import CooperativeCourt
from .scene import SIDES
from .swing_shape import AMPLITUDES, SwingShapePrior, measure


def projected_tracks(model, qpos, player_end=False):
  hand_cols = []
  for side in SIDES:
    hand_cols.append(
      [
        model.body(f"{side}/{lr}_{joint}_link").id
        for joint in ("shoulder_pitch", "elbow", "wrist_roll", "hip_pitch")
        for lr in ("left", "right")
      ]
    )
  ids = np.asarray(hand_cols)
  data = mujoco.MjData(model)
  kp = np.ones((len(qpos), 2, 17, 3))
  # Camera behind near baseline. Use the independently calibrated broadcast
  # elevation used for the existing projected pose reward. Orthographic scale
  # only converts to pixels; all reported wrist ranges are torso-normalized.
  theta = np.deg2rad(12.313637168671175)
  for i, q in enumerate(qpos):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    xyz = data.xpos[ids]
    kp[i, :, 5:13, 0] = -320 * xyz[:, :, 1]
    kp[i, :, 5:13, 1] = -320 * (
      np.sin(theta) * xyz[:, :, 0] + np.cos(theta) * xyz[:, :, 2]
    )
    if player_end:
      # A second fixed baseline camera sees the right-handed robot from behind
      # too. Never select camera direction by the observed error or stroke.
      kp[i, 1, 5:13, 0] = 320 * xyz[1, :, 1]
      kp[i, 1, 5:13, 1] = -320 * (
        -np.sin(theta) * xyz[1, :, 0] + np.cos(theta) * xyz[1, :, 2]
      )
  return kp


def analyze(model, path, prior, player_end=False):
  result = json.loads(path.read_text())
  with np.load(path.with_suffix(".npz")) as f:
    tracks = projected_tracks(model, f["qpos_50hz"][::2], player_end)
  rows = []
  for n, stroke in enumerate(result["strokes"]):
    family = stroke.get("intent", {}).get("family")
    side = stroke["side"]
    player = stroke.get("player")
    t = stroke["time"]
    row = dict(stroke=n + 1, side=side, family=family, time_s=t)
    rows.append(row)
    if not family or not player:
      row["skipped"] = "missing_role_or_family"
      continue
    expected = prior.amplitude(player, family)
    if expected is None:
      row["skipped"] = "missing_named_human_family"
      continue
    start = int(np.ceil((t - 0.38) * 25))
    end = int(np.floor((t + 0.26) * 25))
    if start < 0 or end >= len(tracks):
      row["skipped"] = "incomplete_sim_window"
      continue
    ix = np.arange(start, end + 1)
    sample = measure(
      ix,
      tracks[ix, SIDES.index(side)],
      dict(start=start, end=end, view="near" if player_end else side, player=player),
      25,
    )
    if isinstance(sample, str):
      row["skipped"] = sample
      continue
    human = expected["median"]
    axes = (
      "wrist_path_torsos",
      "wrist_span_torsos",
      "elbow_range_deg",
      "torso_tilt_range_deg",
    )
    actual = dict(zip(AMPLITUDES, sample["amplitude"], strict=True))
    row.update(
      windows=expected["windows"],
      fixture_support=expected["fixtures"],
      robot={k: float(actual[k]) for k in axes},
      human={k: float(human[k]) for k in axes},
      dist={k: float(abs(actual[k] - human[k])) for k in axes},
    )
  return rows


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--player-end", action="store_true")
  p.add_argument("--prior", type=Path, required=True)
  p.add_argument("--runs", type=Path, nargs="+", required=True)
  p.add_argument("--out", type=Path, required=True)
  a = p.parse_args()
  c = CooperativeCourt(hands=("left", "right"))
  prior = SwingShapePrior.load(a.prior)
  reports = {p.stem: analyze(c.model, p, prior, a.player_end) for p in a.runs}
  baseline = next(iter(reports))
  comparisons = {}
  for name, rows in reports.items():
    if name == baseline:
      continue
    pairs = [
      (x, y)
      for x, y in zip(reports[baseline], rows, strict=False)
      if x["family"] == y["family"]
      and x["side"] == y["side"]
      and "dist" in x
      and "dist" in y
    ]
    axes = () if not pairs else pairs[0][0]["dist"].keys()
    by_role = {}
    for side in SIDES:
      group = [(x, y) for x, y in pairs if x["side"] == side]
      if group:
        by_role[side] = dict(
          n=len(group),
          baseline={k: float(np.mean([x["dist"][k] for x, y in group])) for k in axes},
          variant={k: float(np.mean([y["dist"][k] for x, y in group])) for k in axes},
        )
    comparisons[name] = dict(
      equally_numbered_strokes_by_role=by_role,
      comparable_strokes=[x["stroke"] for x, y in pairs],
      baseline_mean_absolute_difference={
        k: np.mean([x["dist"][k] for x, y in pairs]) for k in axes
      },
      variant_mean_absolute_difference={
        k: np.mean([y["dist"][k] for x, y in pairs]) for k in axes
      },
    )
  out = dict(
    window="Real simulator contact -0.38s to +0.26s; 25 Hz projected upper body, detector wrist-speed peak, measured anatomical wrist rather than racket endpoint; human publisher activity bounds differ. These are small-sample feasibility comparisons with the training distributions, not athlete identification or held-out video accuracy.",
    projection="each player from its own rear baseline camera"
    if a.player_end
    else "shared fixed near baseline camera",
    human_reference_sha256=hashlib.sha256(a.prior.read_bytes()).hexdigest(),
    acceptance_counts={
      n: dict(Counter(r.get("skipped", "accepted") for r in rows))
      for n, rows in reports.items()
    },
    baseline=baseline,
    runs=reports,
    comparisons=comparisons,
  )
  a.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
