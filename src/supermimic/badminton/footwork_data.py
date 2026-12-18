"""Estimate player-specific ground-plane movement from six fixed broadcast views."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

# Manually identified outer doubles-court corners in each manifest reference frame,
# in a 640 x 360 image, ordered far left, far right, near right, near left.
CORNERS = {
  "glasgow2017_final": [[204, 199], [434, 199], [500, 337], [139, 337]],
  "china2015_sf": [[204, 149], [435, 149], [485, 342], [148, 341]],
  "rio2016_sf": [[208, 166], [429, 166], [514, 339], [125, 339]],
  "rio2016_final": [[208, 166], [429, 166], [515, 340], [124, 340]],
  "england2017_final": [[205, 207], [431, 207], [489, 344], [145, 344]],
  "malaysia2019_final": [[188, 154], [452, 154], [533, 333], [105, 333]],
}
WORLD = np.float32([[-3.05, 6.7], [3.05, 6.7], [3.05, -6.7], [-3.05, -6.7]])
INNER = np.float32(
  [
    [[-2.59, 6.7], [-2.59, -6.7]],
    [[2.59, 6.7], [2.59, -6.7]],
    [[-3.05, 1.98], [3.05, 1.98]],
    [[-3.05, -1.98], [3.05, -1.98]],
    [[-3.05, 5.94], [3.05, 5.94]],
    [[-3.05, -5.94], [3.05, -5.94]],
  ]
)
PLAYERS = ("lin_dan", "lee_chong_wei")
DIRECTIONS = ("still", "right", "back", "left", "forward")


def line_probes(endpoints, offsets):
  # Sample across each painted line, leaving its corner intersections out.
  a, b = endpoints[:, 0], endpoints[:, 1]
  delta = b - a
  normal = np.stack([-delta[:, 1], delta[:, 0]], axis=-1)
  normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
  centres = a[:, None] + np.linspace(0.09, 0.91, 31)[None, :, None] * delta[:, None]
  return centres[:, :, None] + normal[:, None, None] * offsets[None, None, :, None]


def line_evidence(gray, probes):
  x, y = np.rint(probes).astype(int).transpose(3, 0, 1, 2)
  values = gray[y, x].astype(float)
  # Local paint-to-floor contrast suppresses bright logos or jerseys over all taps.
  return values[..., 3:-3] - (values[..., :-6] + values[..., 6:]) / 2


def calibrate(gray, match, initial=None):
  corners = np.float32(CORNERS[match] if initial is None else initial)
  outer = np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)
  probes = line_probes(outer, np.arange(-7, 8))
  evidence = line_evidence(gray, probes)
  best = evidence.argmax(axis=-1)
  points = probes[np.arange(4)[:, None], np.arange(31), best + 3]
  lines = []
  for pts, scores in zip(points, evidence, strict=True):
    marked = pts[scores.max(axis=-1) > 9]
    if len(marked) < 15:
      raise ValueError(f"Too few paint pixels in reference for {match}")
    vx, vy, x, y = cv2.fitLine(
      marked.astype(np.float32), cv2.DIST_L1, 0, 0.01, 0.01
    ).ravel()
    lines.append([vy, -vx, vx * y - vy * x])
  intersection = np.cross(np.roll(lines, 1, axis=0), lines)
  tuned = (intersection[:, :2] / intersection[:, 2:3]).astype(np.float32)
  projection = cv2.getPerspectiveTransform(WORLD, tuned)
  predicted = cv2.perspectiveTransform(INNER.reshape(-1, 1, 2), projection).reshape(
    -1, 2, 2
  )
  return tuned, np.linalg.inv(projection), line_probes(predicted, np.arange(-6, 7))


def check_lines(gray, probes):
  e = line_evidence(gray, probes)
  best = np.abs(e.argmax(axis=-1) - 3)
  supported = e.max(axis=-1) > 8
  # Require both sideline families and most independent service lines to agree.
  per_line = np.mean(supported & (best <= 2), axis=-1)
  good = (
    np.count_nonzero(per_line[:2] > 0.48) == 2
    and np.count_nonzero(per_line[2:] > 0.48) >= 3
  )
  return good, float(np.median(best[supported])) if supported.any() else None


def quantiles(x):
  return (
    {
      k: float(v)
      for k, v in zip(
        ("p25", "p50", "p75"), np.quantile(x, [0.25, 0.5, 0.75]), strict=True
      )
    }
    if len(x)
    else {}
  )


def direction(displacements, dt):
  angle = np.arctan2(displacements[:, 1], displacements[:, 0])
  return np.where(
    np.linalg.norm(displacements, axis=1) / dt < 0.5,
    0,
    np.floor((angle + np.pi / 4) / (np.pi / 2)).astype(int) % 4 + 1,
  )


def leg_features(pose):
  # Image-space angles stay separate from court-plane quantities.
  hips, knees, ankles = pose[:, 11:13, :2], pose[:, 13:15, :2], pose[:, 15:17, :2]
  upper, lower = hips - knees, ankles - knees
  cos = (upper * lower).sum(axis=-1) / np.maximum(
    1e-6, np.linalg.norm(upper, axis=-1) * np.linalg.norm(lower, axis=-1)
  )
  hip_line = hips[:, 1] - hips[:, 0]
  return np.degrees(np.arccos(np.clip(cos, -1, 1))), np.degrees(
    np.arctan2(abs(hip_line[:, 1]), abs(hip_line[:, 0]))
  )


def analyse_player(times, pose, scale, matrix, valid_court, near):
  ankle = pose[:, 15:17, :2] * scale
  feet = cv2.perspectiveTransform(
    ankle.reshape(-1, 1, 2).astype(np.float32), matrix
  ).reshape(-1, 2, 2)
  # Near player faces away from camera. Far player faces camera; mirror its x.
  feet *= [1, -1] if near else [-1, 1]
  xy = feet.mean(axis=1)
  stance = np.linalg.norm(feet[:, 0] - feet[:, 1], axis=1)
  confident = pose[:, 11:17, 2].min(axis=1) >= 0.55
  valid = (
    valid_court
    & confident
    & (np.abs(xy[:, 0]) < 3.35)
    & (xy[:, 1] > 0.1)
    & (xy[:, 1] < 7.15)
    & (stance < 2.0)
  )
  knees, hip = leg_features(pose)
  leg_xy = pose[:, 11:17, :2] * ([1, 1] if near else [-1, 1])
  thigh = np.linalg.norm(leg_xy[:, :2] - leg_xy[:, 2:4], axis=-1).mean(axis=1)
  step = np.median(np.diff(times))
  valid_adjacency = (np.diff(times) < 1.35 * step) & (
    np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(times) < 7.5
  )
  starts = np.flatnonzero(valid & np.r_[True, ~(valid[:-1] & valid_adjacency)])
  ends = np.flatnonzero(valid & np.r_[~(valid[1:] & valid_adjacency), True])
  bouts = []
  for s, t in zip(starts, ends, strict=True):
    # Uninterrupted long windows avoid connecting detached detections or camera cuts.
    n = max(1, round(0.4 / step))
    if t - s < 2 * n:
      continue
    idx = np.arange(s, t + 1, n)
    smooth = np.stack(
      [np.median(xy[max(s, j - 1) : min(t, j + 1) + 1], axis=0) for j in idx]
    )
    delta = np.diff(smooth, axis=0)
    dt = np.diff(times[idx])
    speed = np.linalg.norm(delta, axis=1) / dt
    if np.max(speed) < 0.8:
      continue
    image_steps = (
      np.diff(leg_xy[idx], axis=0)
      / np.maximum(1, (thigh[idx][:-1] + thigh[idx][1:]) / 2)[:, None, None]
    )
    peaks = (
      find_peaks(
        stance[s : t + 1], distance=max(1, round(0.24 / step)), prominence=0.10
      )[0]
      + s
    )
    periods = np.diff(times[peaks])
    periods = periods[(periods >= 0.24) & (periods <= 1.2)]
    bouts.append(
      dict(
        start=times[s],
        end=times[t],
        xy=smooth,
        dt=dt,
        delta=delta,
        speed=speed,
        dirs=direction(delta, dt),
        stance=stance[s : t + 1],
        periods=periods,
        knees=knees[s : t + 1],
        joint_image_steps=image_steps,
        hip=hip[s : t + 1],
        pose_frames=t - s + 1,
      )
    )
  return bouts


def summarise(bouts, base=None):
  if not bouts:
    return {"movement_windows": 0}

  def cat(key):
    return np.concatenate([b[key] for b in bouts])

  points = cat("xy")
  base = np.median(points, axis=0) if base is None else np.asarray(base)
  speeds, dirs, delta = cat("speed"), cat("dirs"), cat("delta")
  inward = []
  away = []
  trans = np.zeros((5, 5), int)
  for b in bouts:
    d = np.linalg.norm(b["xy"] - base, axis=1)
    radial = -np.diff(d) / b["dt"]
    offcentre = d[:-1] >= 1
    inward.extend(radial[offcentre & (radial > 0.20)])
    away.extend(radial[offcentre])
    np.add.at(trans, (b["dirs"][:-1], b["dirs"][1:]), 1)
  joint_steps = cat("joint_image_steps")
  joint_summary = {}
  for i, joint in enumerate(
    ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
  ):
    displacement = joint_steps[:, i]
    # Camera depth and vertical body movement both affect the image y axis.
    joint_summary[joint] = dict(
      displacement_thigh_lengths=quantiles(np.linalg.norm(displacement, axis=1)),
      lateral_right_fraction=float(np.mean(displacement[:, 0] > 0.1)),
      lateral_left_fraction=float(np.mean(displacement[:, 0] < -0.1)),
      image_down_fraction=float(np.mean(displacement[:, 1] > 0.1)),
      image_up_fraction=float(np.mean(displacement[:, 1] < -0.1)),
    )
  return dict(
    movement_windows=len(speeds),
    continuous_bouts=len(bouts),
    tracked_frames=int(sum(b["pose_frames"] for b in bouts)),
    base_xy_m=base.tolist(),
    observed_median_xy_m=np.median(points, axis=0).tolist(),
    position_quantile_levels=[
      0.05,
      0.15,
      0.25,
      0.35,
      0.45,
      0.55,
      0.65,
      0.75,
      0.85,
      0.95,
    ],
    position_quantiles_xy_m=np.quantile(
      points, [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95], axis=0
    ).tolist(),
    movement_speed_mps=quantiles(speeds[dirs != 0]),
    direction_order=list(DIRECTIONS),
    direction_counts=np.bincount(dirs, minlength=5).tolist(),
    direction_transition_counts=trans.tolist(),
    direction_displacement_m={
      v: quantiles(np.linalg.norm(delta[dirs == i], axis=1))
      for i, v in enumerate(DIRECTIONS)
    },
    offcentre_windows=len(away),
    inward_windows=len(inward),
    inward_fraction=len(inward) / len(away) if away else None,
    recovery_inward_speed_mps=quantiles(inward),
    stance_width_m=quantiles(cat("stance")),
    stride_period_s=quantiles(cat("periods")),
    observed_stance_cycles=len(cat("periods")),
    left_knee_angle_2d_deg=quantiles(cat("knees")[:, 0]),
    right_knee_angle_2d_deg=quantiles(cat("knees")[:, 1]),
    hip_line_absolute_tilt_2d_deg=quantiles(cat("hip")),
    joint_image_motion=joint_summary,
  )


def process_match(folder, cfg):
  match = cfg["match_id"]
  clip = cfg["clip"]
  source = folder / "source" / (clip + ".mp4")
  pose_folder = folder / "unseen_matches" if cfg["split"] == "unseen_match" else folder
  with np.load(pose_folder / (clip + "_coco17.npz")) as data:
    times = data["times"]
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    scale = (
      640 / cap.get(cv2.CAP_PROP_FRAME_WIDTH),
      360 / cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
    )
    cap.set(cv2.CAP_PROP_POS_MSEC, cfg["wide_reference_s"] * 1000)
    ok, ref = cap.read()
    if not ok:
      raise ValueError(f"Missing court reference in {match}")

    def gray(frame):
      return cv2.cvtColor(
        cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
      )

    corners, matrix, probes = calibrate(gray(ref), match)
    valid_ref, _ = check_lines(gray(ref), probes)
    if not valid_ref:
      raise ValueError(f"Reference lines fail calibration for {match}")
    indices = np.rint(times * fps).astype(int)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(indices[0]))
    valid = []
    errors = []
    pos = 0
    for idx in range(indices[0], indices[-1] + 1):
      if not cap.grab():
        break
      if idx == indices[pos]:
        ok, frame = cap.retrieve()
        accepted, err = check_lines(gray(frame), probes) if ok else (False, None)
        valid.append(accepted)
        if accepted:
          errors.append(err)
        pos += 1
        if pos == len(indices):
          break
    cap.release()
    if len(valid) != len(indices):
      raise ValueError(f"Incomplete video at {clip}")
    audit = dict(
      split=cfg["split"],
      source=cfg["url"],
      near=cfg["near"][0],
      far=cfg["far"][0],
      corners_640x360=corners.tolist(),
      homography_image_to_world=matrix.tolist(),
      accepted_camera_frames=int(sum(valid)),
      candidate_pose_frames=len(times),
      independent_line_residual_px=quantiles(errors),
      players={},
    )
    outputs = {}
    for player in PLAYERS:
      if player not in data:
        continue
      output = analyse_player(
        times, data[player], scale, matrix, np.array(valid), cfg["near"][0] == player
      )
      outputs[player] = output
      audit["players"][player] = dict(
        bouts=len(output), moving_windows=sum(len(b["dt"]) for b in output)
      )
    return outputs, audit


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("../athlete_data"))
  args = parser.parse_args()
  folder = args.data
  sets = {s: {p: [] for p in PLAYERS} for s in ("train", "unseen_match")}
  audit = {}
  for cfg in json.loads((folder / "expanded_video_sources.json").read_text())[
    "matches"
  ]:
    outputs, entry = process_match(folder, cfg)
    audit[cfg["clip"]] = dict(match_id=cfg["match_id"], **entry)
    print(
      cfg["match_id"], entry["accepted_camera_frames"], entry["players"], flush=True
    )
    for p, bouts in outputs.items():
      sets[cfg["split"]][p].extend(bouts)
  train = {p: summarise(b) for p, b in sets["train"].items()}
  report = dict(
    method="Fit four outer doubles lines per broadcast reference; gate each frame by both singles sidelines and at least three of four service lines. Confidence-filter hips, knees and ankles; continuously track fixed-length windows in the same view.",
    conventions="Ground-plane ankle midpoint proxy; +x to the right while facing the net, +y away from net. Inward speed is positive radial approach to the training median when at least 1 m away. Stance width is projected ankle separation. Stride period measures intervals between separation maxima; single-view data do not identify foot contact or flight. Moving bouts can include repositioning between points; hip and knee angles are 2D. Court dimensions refer to the regulation 6.10 by 13.40 m doubles outer boundary.",
    camera_limit="Absolute depth of a projected ankle is sensitive to height above the court. The four original training excerpts show Lin on the near end and Lee on the far end. Camera, opponents and play situation confound independent estimates of athlete differences.",
    sources=audit,
    train=train,
    unseen_match={
      p: summarise(b, train[p]["base_xy_m"]) for p, b in sets["unseen_match"].items()
    },
  )
  out = folder / "footwork_priors.json"
  tmp = out.with_suffix(".partial.json")
  tmp.write_text(
    json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
  )
  tmp.replace(out)


if __name__ == "__main__":
  main()
