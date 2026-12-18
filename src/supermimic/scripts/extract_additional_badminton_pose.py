"""Extract the named players from verified single-game broadcast excerpts."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from supermimic.scripts.extract_badminton_pose import wide_view


def shirt_fraction(frame, keypoints, color):
  torso = keypoints[[5, 6, 12, 11], :2]
  # The torso centre excludes the opponent's court and bare arms.
  poly = (0.77 * torso + 0.23 * torso.mean(axis=0)).astype(np.int32)
  x, y, w, h = cv2.boundingRect(poly)
  if w < 2 or h < 2 or min(x, y) < 0 or y + h > len(frame) or x + w > frame.shape[1]:
    return 0.0
  mask = np.zeros((h, w), np.uint8)
  cv2.fillConvexPoly(mask, poly - [x, y], 1)
  hsv = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)
  hue, sat, val = hsv[mask.astype(bool)].T
  rules = {
    "red": ((hue < 13) | (hue > 163)) & (sat > 85) & (val > 65),
    "yellow": (hue >= 15) & (hue < 42) & (sat > 70) & (val > 95),
    "blue": (hue >= 90) & (hue < 138) & (sat > 68) & (val > 55),
    "white": (sat < 65) & (val > 145),
    "neutral": (sat < 64) & (val > 72),
    "black": val < 89,
    "green": (hue >= 37) & (hue < 87) & (sat > 75) & (val > 70),
    "pink": (hue >= 140) & (hue < 176) & (sat > 75) & (val > 85),
  }
  return float(np.logical_or.reduce([rules[c] for c in color.split("+")]).mean())


def read_pair(frame, pred, cfg):
  height, width = frame.shape[:2]
  matches = [[], []]
  if pred.keypoints is None:
    return None
  for box, kp in zip(
    pred.boxes.xyxy.cpu().numpy(), pred.keypoints.data.cpu().numpy(), strict=True
  ):
    x1, y1, x2, y2 = box
    x = (x1 + x2) / (2 * width)
    feet = y2 / height
    tall = (y2 - y1) / height
    if not (0.065 < tall < 0.5 and kp[[5, 6, 11, 12], 2].min() > 0.32):
      continue
    if abs(x - 0.5) > min(0.44, 0.17 + 0.49 * (feet - 0.38)) or not 0.35 < feet <= 1.01:
      continue
    for end, (_label, color) in enumerate((cfg["far"], cfg["near"])):
      limits = cfg["far_feet"] if end == 0 else cfg["near_feet"]
      if limits[0] <= feet <= limits[1] and shirt_fraction(frame, kp, color) >= 0.24:
        matches[end].append((kp, feet))
  if any(len(m) != 1 for m in matches):
    return None
  (far, fy), (near, ny) = (m[0] for m in matches)
  if ny - fy < 0.06:
    return None
  return {cfg["far"][0]: far, cfg["near"][0]: near}


def extract(model, folder, cfg):
  stem = cfg["clip"]
  path = folder / "source" / (stem + ".mp4")
  cap = cv2.VideoCapture(str(path))
  fps = cap.get(cv2.CAP_PROP_FPS)
  if not cap.isOpened() or fps <= 0:
    raise ValueError(f"Cannot open {path}")
  step = max(1, round(fps / 12.5))
  cap.set(cv2.CAP_PROP_POS_MSEC, cfg["wide_reference_s"] * 1000)
  ok, ref = cap.read()
  if not ok:
    raise ValueError(f"Missing reference in {stem}")
  reference = cv2.resize(ref, (128, 72), interpolation=cv2.INTER_AREA).astype(np.int16)
  start, end = cfg["accepted_local_s"]
  cap.set(cv2.CAP_PROP_POS_FRAMES, round(start * fps))
  samples = {cfg[which][0]: [] for which in ("near", "far")}
  times, images, sample_times = [], [], []
  viewed = 0

  def infer():
    if not images:
      return
    estimates = model.predict(
      images, imgsz=960, conf=0.28, classes=[0], device=0, half=True, verbose=False
    )
    for frame, t, pred in zip(images, sample_times, estimates, strict=True):
      pair = read_pair(frame, pred, cfg)
      if pair:
        for key, pose in pair.items():
          samples[key].append(pose)
        times.append(t)
    images.clear()
    sample_times.clear()

  for index in range(round(start * fps), round(end * fps)):
    if not cap.grab():
      break
    if (index - round(start * fps)) % step == 0:
      ok, frame = cap.retrieve()
      if ok and wide_view(frame, reference):
        viewed += 1
        images.append(frame)
        sample_times.append(index / fps)
        if len(images) == 18:
          infer()
  infer()
  cap.release()
  if not times:
    raise ValueError(f"No confidently identified pairs in {stem}")
  output = folder / "unseen_matches" if cfg["split"] == "unseen_match" else folder
  output.mkdir(exist_ok=True)
  dest = output / (stem + "_coco17.npz")
  with path.open("rb") as fp:
    checksum = hashlib.file_digest(fp, "sha256").hexdigest()
  work_file = dest.with_suffix(".partial.npz")
  np.savez_compressed(
    work_file,
    times=times,
    fps=fps,
    near=cfg["near"][0],
    far=cfg["far"][0],
    match_id=cfg["match_id"],
    source_sha256=checksum,
    **samples,
  )
  work_file.replace(dest)
  print(stem, len(times), viewed, times[0], times[-1], flush=True)
  return {
    "accepted_frames": len(times),
    "wide_frames": viewed,
    "fps": fps,
    "sample_stride_frames": step,
    "source_sha256": checksum,
    "file": str(dest.relative_to(folder)),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("../athlete_data"))
  parser.add_argument("--only", nargs="*")
  args = parser.parse_args()
  config = json.loads((args.data / "expanded_video_sources.json").read_text())
  model = YOLO(args.data / "source/yolo11s-pose.pt")
  for cfg in config["matches"]:
    if args.only is None or cfg["clip"] in args.only:
      audit = extract(model, args.data, cfg)
      (args.data / (cfg["clip"] + "_pose_audit.json")).write_text(
        json.dumps(audit, indent=2) + "\n"
      )


if __name__ == "__main__":
  main()
