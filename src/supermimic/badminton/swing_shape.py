"""Image-plane stroke amplitude and follow-through from named, action-aligned videos."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .athletes import FAMILIES

PHASES = np.linspace(0, 1, 5)
FIELDS = ("wrist_out_torsos", "wrist_up_torsos", "elbow_flex_deg", "torso_out_tilt_deg")
AMPLITUDES = (
  "wrist_path_torsos",
  "wrist_span_torsos",
  "pre_peak_path_torsos",
  "post_peak_path_torsos",
  "elbow_range_deg",
  "torso_tilt_range_deg",
  "interval_duration_s",
  "peak_fraction",
  "peak_wrist_speed_torsos_s",
)
PLA = ("lin_dan", "lee_chong_wei")
MIN_WINDOWS = 4


def measure(frame, kp, event, fps):
  hand = 0 if event["player"] == PLA[0] else 1
  shoulder, elbow, wrist = 5 + hand, 7 + hand, 9 + hand
  ids = [5, 6, 11, 12, elbow, wrist]
  good = np.min(kp[:, ids, 2], axis=1) >= 0.50
  xy = kp[good, :, :2].astype(float)
  quality = kp[good][:, ids, 2].min(1)
  frame = frame[good]
  if len(frame) < 6:
    return "fewer_than_six_confident_frames"
  if (
    frame[0] - event["start"] > 1
    or event["end"] - frame[-1] > 1
    or np.diff(frame).max() > 2
  ):
    return "incomplete_interval_or_track_gap"
  torso = xy[:, [5, 6]].mean(1) - xy[:, [11, 12]].mean(1)
  lens = np.linalg.norm(torso, axis=1)
  scale = np.median(lens)
  if scale < 10 or lens.max() / max(lens.min(), 1) > 2.3:
    return "foreshortened_or_unstable_torso"
  upper = xy[:, shoulder] - xy[:, elbow]
  lower = xy[:, wrist] - xy[:, elbow]
  lu = np.linalg.norm(upper, axis=1)
  ll = np.linalg.norm(lower, axis=1)
  if np.min(np.minimum(lu, ll)) < 0.075 * scale:
    return "foreshortened_arm"
  # Near player faces away from the end-line camera. Image right is anatomical
  # right at the near end and left at the far end. Flip again for a left hand.
  sign = (1 if event["view"] == "near" else -1) * (1 if hand == 1 else -1)
  uv = (xy[:, wrist] - xy[:, shoulder]) * np.array([sign, -1]) / scale
  flex = 180 - np.degrees(np.arccos(np.clip((upper * lower).sum(1) / (lu * ll), -1, 1)))
  tilt = np.degrees(np.arctan2(sign * torso[:, 0], -torso[:, 1]))
  body = np.column_stack([uv, flex, tilt])
  f = np.arange(frame[0], frame[-1] + 1)
  body = np.column_stack([np.interp(f, frame, col) for col in body.T])
  # Symmetric three-frame smoothing (25 fps) attenuates keypoint jitter.
  smooth = body.copy()
  smooth[1:-1] = 0.25 * (body[:-2] + 2 * body[1:-1] + body[2:])
  velocity = np.linalg.norm(np.gradient(smooth[:, :2], 1 / fps, axis=0), axis=1)
  # The label spans a complete action but does not mark impact. This point
  # aligns visible motion only; court contact time is measured independently.
  guard = max(2, int(round(0.12 * (len(f) - 1))))
  if 2 * guard >= len(f) - 1:
    return "insufficient_pre_post_samples"
  peak = guard + np.argmax(velocity[guard:-guard])
  speed = float(velocity[peak])
  if speed < 1.0 or speed > 18.0 or np.linalg.norm(smooth[:, :2], axis=1).max() > 2.6:
    return "weak_or_implausible_wrist_motion"
  relative = np.interp(np.arange(len(f)), [0, peak, len(f) - 1], [0, 0.5, 1])
  curve = np.stack([np.interp(PHASES, relative, col) for col in smooth.T], axis=1)
  wrist_xy = smooth[:, :2]
  lengths = np.linalg.norm(np.diff(wrist_xy, axis=0), axis=1)
  distances = np.linalg.norm(wrist_xy[:, None] - wrist_xy[None, :], axis=2)
  amplitudes = [
    lengths.sum(),
    distances.max(),
    lengths[:peak].sum(),
    lengths[peak:].sum(),
    np.ptp(smooth[:, 2]),
    np.ptp(smooth[:, 3]),
    (f[-1] - f[0]) / fps,
    peak / (len(f) - 1),
    speed,
  ]
  return dict(
    curve=curve,
    amplitude=np.array(amplitudes),
    quality=float(np.median(quality)),
    valid_frames=len(frame),
    peak_frame=int(f[peak]),
  )


def collect(folder):
  rows = []
  rejected = {}
  sources = {}
  for path in sorted(folder.glob("match*_tracks.npz")):
    with np.load(path, allow_pickle=False) as data:
      info = json.loads(path.with_suffix(".json").read_text())
      sources[path.name] = {
        k: info[k]
        for k in (
          "fixture",
          "source_sha256",
          "annotation_sha256",
          "candidate_events",
          "paired_pose_frames",
          "source_frames",
        )
      }
      sources[path.name]["track_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
      failures = Counter()
      event_ids, frames, poses, fps = (
        data["event"],
        data["frame"],
        data["kp"],
        float(data["fps"]),
      )
      stroke = (
        data["stroke_mask"] if "stroke_mask" in data else np.ones(len(frames), bool)
      )
      for i, e in enumerate(info["events"]):
        keep = (event_ids == i) & stroke
        if not keep.any():
          failures["missing_pair"] = failures.get("missing_pair", 0) + 1
          continue
        measured = measure(frames[keep], poses[keep], e, fps)
        if isinstance(measured, str):
          failures[measured] += 1
          continue
        rows.append(dict(**e, **measured, fixture=info["fixture"]))
      rejected[str(info["fixture"])] = dict(failures)
  return rows, rejected, sources


def quantiles(values, weights):
  shape = values.shape[1:]
  flat = values.reshape(len(weights), -1)
  result = []
  for x in flat.T:
    order = np.argsort(x)
    w = weights[order]
    centres = (np.cumsum(w) - w * 0.5) / w.sum()
    result.append(np.interp([0.25, 0.5, 0.75], centres, x[order]))
  return np.asarray(result).T.reshape((3, *shape)).round(5)


def table(rows):
  fixtures = Counter(r["match"] for r in rows)
  weights = np.array([1 / fixtures[r["match"]] for r in rows])
  return dict(
    windows=len(rows),
    fixtures=dict(fixtures),
    view_counts=dict(Counter(r["view"] for r in rows)),
    support="multi_fixture"
    if sum(n >= 3 for n in fixtures.values()) > 1 and len(rows) >= 8
    else "limited",
    minimum_joint_confidence_median=round(
      float(np.median([r["quality"] for r in rows])), 4
    ),
    curve=quantiles(np.stack([r["curve"] for r in rows]), weights).tolist(),
    amplitude=quantiles(np.stack([r["amplitude"] for r in rows]), weights).tolist(),
  )


class SwingShapePrior:
  """Small per-athlete, per-family distribution. The phase argument ranges 0..1."""

  def __init__(self, payload):
    if payload["version"] != 1 or tuple(payload["curve_fields"]) != FIELDS:
      raise ValueError("Incompatible swing-shape prior")
    self.payload = payload

  @classmethod
  def load(cls, path):
    return cls(json.loads(Path(path).read_text()))

  def distribution(self, player, family, view=None):
    groups = self.payload["players"][player]
    if view not in ("near", "far", None):
      raise ValueError("view must be near, far or None")
    if family not in groups:
      return None
    pair = groups[family]
    if view is not None and view in pair and pair[view]["windows"] >= MIN_WINDOWS:
      return pair[view], view
    if "all" in pair and pair["all"]["windows"] >= MIN_WINDOWS:
      return pair["all"], "all"
    return None

  def target(self, player, family, phase, view=None):
    chosen = self.distribution(player, family, view)
    if chosen is None:
      return None
    stat, used = chosen
    curve = np.array(stat["curve"])
    phases = np.asarray(phase, dtype=float)
    if not np.isfinite(phases).all() or np.any((phases < 0) | (phases > 1)):
      raise ValueError("phase outside 0..1")
    data = {}
    for q, tag in zip(curve, ("p25", "median", "p75"), strict=True):
      data[tag] = {
        k: np.interp(phases, PHASES, col) for k, col in zip(FIELDS, q.T, strict=True)
      }
    return dict(
      **data,
      view=used,
      windows=stat["windows"],
      support=stat["support"],
      fixtures=stat["fixtures"],
    )

  def amplitude(self, player, family, view=None):
    chosen = self.distribution(player, family, view)
    if chosen is None:
      return None
    stat, used = chosen
    return dict(
      view=used,
      windows=stat["windows"],
      support=stat["support"],
      fixtures=stat["fixtures"],
      **{
        t: dict(zip(AMPLITUDES, q, strict=True))
        for t, q in zip(("p25", "median", "p75"), stat["amplitude"], strict=True)
      },
    )


def fit(folder, out, extra_folders=()):
  rows, rejected, sources = collect(folder)
  for extra in extra_folders:
    extra_rows, extra_rejected, extra_sources = collect(extra)
    if sources.keys() & extra_sources.keys():
      raise ValueError(f"A fixture would be counted more than once in {extra}")
    rows.extend(extra_rows)
    rejected.update(extra_rejected)
    sources.update(extra_sources)
  train = [r for r in rows if r["split"] in ("train", "train_motion_only")]
  hold = [r for r in rows if r["split"] == "holdout"]
  assert (
    train and hold and not ({r["match"] for r in train} & {r["match"] for r in hold})
  )
  model = dict(
    version=1,
    source="https://doi.org/10.5281/zenodo.20292976",
    curve_fields=list(FIELDS),
    amplitude_fields=list(AMPLITUDES),
    phase=PHASES.tolist(),
    quantiles=[0.25, 0.5, 0.75],
    minimum_windows_for_runtime=MIN_WINDOWS,
    players={},
  )
  for p in PLA:
    groups = model["players"][p] = {}
    for f in (*FAMILIES, "untyped"):
      selected = [
        r for r in train if r["player"] == p and (f == "untyped" or r["family"] == f)
      ]
      if not selected:
        continue
      groups[f] = {"all": table(selected)}
      for v in ("near", "far"):
        side = [r for r in selected if r["view"] == v]
        if side:
          groups[f][v] = table(side)
  prior = SwingShapePrior(model)

  def error(sample, group, field):
    return np.abs(sample[field] - np.asarray(group[field])[1])

  evals = []
  for r in hold:
    got = prior.distribution(r["player"], r["family"], r["view"])
    baseline = prior.distribution(r["player"], "untyped", r["view"])
    if got is None or baseline is None:
      continue
    stat, view = got
    neutral = baseline[0]
    evals.append(
      dict(
        player=r["player"],
        family=r["family"],
        view_used=view,
        curve_mae=error(r, stat, "curve").mean(0),
        neutral_curve_mae=error(r, neutral, "curve").mean(0),
        amp_mae=error(r, stat, "amplitude"),
        neutral_amp_mae=error(r, neutral, "amplitude"),
        amp_quartile_coverage=(r["amplitude"] >= np.asarray(stat["amplitude"])[0])
        & (r["amplitude"] <= np.asarray(stat["amplitude"])[2]),
      )
    )

  def summary(group):
    return (
      {
        "n": len(group),
        **{
          k: np.mean([r[k] for r in group], axis=0).round(4).tolist()
          for k in (
            "curve_mae",
            "neutral_curve_mae",
            "amp_mae",
            "neutral_amp_mae",
            "amp_quartile_coverage",
          )
        },
      }
      if group
      else {"n": 0}
    )

  report = dict(
    source=model["source"],
    curve_fields=FIELDS,
    amplitude_fields=AMPLITUDES,
    train_matches=sorted({r["match"] for r in train}),
    holdout_matches=sorted({r["match"] for r in hold}),
    sources=sources,
    rejected_intervals=rejected,
    notes="Only broadcast image-plane measurements are observed. Outward is toward the racket side when facing the net; units of horizontal/vertical wrist position use the median shoulder-to-hip length of its own window. Elbow flexion is projected (0 = extended). Torso tilt is lateral in the image, not axial rotation. Start/end are publisher-labeled action bounds. Phase 0.5 aligns an interior observed wrist-speed peak, not necessarily racket contact. No racket face/forearm pronation/supination angles or wrist joint rotation observed. Quartiles describe sampled action variation; confidence column comes from pose detection. Each training fixture contributes equal weight inside each group. One entire fixture held out; frame confidence and group counts are not population confidence intervals.",
    counts={},
    heldout={},
  )
  for p in PLA:
    report["counts"][p] = {
      s: dict(Counter(r["family"] for r in a if r["player"] == p))
      for s, a in (("train", train), ("holdout", hold))
    }
    report["heldout"][p] = {
      f: summary(
        [r for r in evals if r["player"] == p and (f == "all" or r["family"] == f)]
      )
      for f in (*FAMILIES, "all")
    }
  report["heldout_all"] = summary(evals)
  out.mkdir(parents=True, exist_ok=True)
  (out / "prior.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
  (out / "evaluation.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  audit = [
    {k: v for k, v in r.items() if k not in ("curve", "amplitude")} for r in rows
  ]
  (out / "accepted.json").write_text(
    json.dumps(audit, indent=2, ensure_ascii=False) + "\n"
  )
  return report


if __name__ == "__main__":
  args = argparse.ArgumentParser(description=__doc__)
  args.add_argument("--tracks", type=Path, default=Path("../athlete_data/swing_tracks"))
  args.add_argument("--extra-tracks", type=Path, action="append", default=[])
  args.add_argument(
    "--out", type=Path, default=Path("../checkpoints/athletes_swing_shape")
  )
  a = args.parse_args()
  print(fit(a.tracks, a.out, a.extra_tracks)["counts"])
