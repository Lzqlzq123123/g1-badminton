"""Extract court-view COCO joints from the two identity-checked broadcast excerpts."""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Within these first-game excerpts the players stay at the same court ends.
# Identity was checked against team jerseys, their names, and the score graphics.
CLIPS = {
  "london2012_09m_15m": (62.0, "lin_dan", "lee_chong_wei"),
  "england2018_12m_16m": (186.0, "lee_chong_wei", "lin_dan"),
}


def wide_view(frame, reference):
  small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA).astype(np.int16)
  # Court perimeter, advertising hoardings and court lines distinguish the broadcast camera.
  delta = np.abs(small[22:70, 8:120] - reference[22:70, 8:120]).mean(axis=2)
  return np.minimum(delta, 70).mean() < 12.5


def identify(result, frame, london):
  h, w = frame.shape[:2]
  players = []
  for box, kp in zip(
    result.boxes.xyxy.cpu().numpy(), result.keypoints.data.cpu().numpy(), strict=True
  ):
    x1, y1, x2, y2 = box
    feet_y = y2 / h
    x = (x1 + x2) / (2 * w)
    height = (y2 - y1) / h
    if not (
      0.445 < feet_y < 1.01
      and 0.075 < height < 0.45
      and 0.5 - (0.20 + 0.32 * (feet_y - 0.45))
      < x
      < 0.5 + (0.20 + 0.32 * (feet_y - 0.45))
    ):
      continue
    if min(kp[[5, 6, 11, 12], 2]) < 0.30:
      continue
    poly = kp[[5, 6, 12, 11], :2].astype(np.int32)
    mask = np.zeros((int(y2 - y1) + 2, int(x2 - x1) + 2), np.uint8)
    origin = np.array([int(x1), int(y1)])
    cv2.fillConvexPoly(mask, poly - origin, 1)
    patch = frame[
      origin[1] : origin[1] + mask.shape[0], origin[0] : origin[0] + mask.shape[1]
    ]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    fg = (
      (mask[: len(hsv), : hsv.shape[1]] > 0) & (hsv[:, :, 1] > 85) & (hsv[:, :, 2] > 85)
    )
    total = max(1, np.count_nonzero(mask))
    red = np.count_nonzero(fg & ((hsv[:, :, 0] < 13) | (hsv[:, :, 0] > 164))) / total
    yellow = np.count_nonzero(fg & (hsv[:, :, 0] >= 16) & (hsv[:, :, 0] < 42)) / total
    if (max(red, yellow) if london else red) < 0.19:
      continue
    players.append((feet_y, kp, red, yellow))
  if len(players) != 2:
    return None
  far, near = sorted(players, key=lambda v: v[0])
  if near[0] - far[0] < 0.055 or far[0] > 0.74 or near[0] < 0.58:
    return None
  if london and not (near[2] > near[3] and far[3] > far[2]):
    return None
  return near[1], far[1]


def extract(model, path, out):
  reference_second, near_name, far_name = CLIPS[path.stem]
  cap = cv2.VideoCapture(str(path))
  fps = cap.get(cv2.CAP_PROP_FPS)
  cap.set(cv2.CAP_PROP_POS_MSEC, reference_second * 1000)
  ok, frame = cap.read()
  if not ok:
    raise ValueError(f"Missing reference frame in {path}")
  reference = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA).astype(
    np.int16
  )
  cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
  records = {near_name: [], far_name: []}
  times = []
  batch = []
  stamps = []
  viewed = 0

  def infer():
    if not batch:
      return
    predictions = model.predict(
      batch, imgsz=960, conf=0.30, classes=[0], verbose=False, device=0, half=True
    )
    for pred, img, sec in zip(predictions, batch, stamps, strict=True):
      identified = identify(pred, img, path.stem.startswith("london"))
      if identified:
        records[near_name].append(identified[0])
        records[far_name].append(identified[1])
        times.append(sec)
    batch.clear()
    stamps.clear()

  index = 0
  while cap.grab():
    if index % 2 == 0:
      ok, frame = cap.retrieve()
      if ok and wide_view(frame, reference):
        viewed += 1
        batch.append(frame)
        stamps.append(index / fps)
        if len(batch) >= 12:
          infer()
    index += 1
  infer()
  cap.release()
  if not times:
    raise RuntimeError(f"No valid two-player camera frames for {path}")
  np.savez_compressed(out, times=times, fps=fps, near=near_name, **records)
  print(
    path.stem,
    "wide frames",
    viewed,
    "identified pairs",
    len(times),
    "span",
    times[0],
    times[-1],
    flush=True,
  )


def tagged_motion(model, folder):
  from supermimic.scripts.train_badminton_styles import (
    FAMILIES,
    TRAIN_MATCHES,
    match_payload,
    motion_windows,
  )

  slug = TRAIN_MATCHES[1]
  match = match_payload((folder / "source" / (slug + ".html")).read_text())
  people = {
    match[s][0]["label"]: match[s][0]["slug"].replace("-", "_")
    for s in ("sideA", "sideB")
  }
  games = {r["rallyNumber"]: r["gameNumber"] for r in match["pointProgression"]}
  stamps = {}
  for window in ("three", "five"):
    for pattern in match["shotPatterns"][window]:
      first = pattern["key"].split(">")[0].split("|")
      if first[2] not in FAMILIES:
        continue
      for occurrence in pattern["occurrences"]:
        stamps[occurrence["timestampSeconds"]] = (
          people[first[0]],
          first[2],
          occurrence["rallyNumber"],
        )
  video = str(folder / "source/england2018_full.mp4")
  meta = json.loads(
    subprocess.check_output(
      [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate",
        "-of",
        "json",
        video,
      ]
    )
  )["streams"][0]
  fps = float(Fraction(meta["avg_frame_rate"]))

  def read_frames(start, length):
    raw = subprocess.check_output(
      [
        "ffmpeg",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-ss",
        f"{start / fps:.6f}",
        "-i",
        video,
        "-frames:v",
        str(length),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-threads",
        "1",
        "pipe:1",
      ]
    )
    return np.frombuffer(raw, np.uint8).reshape(-1, meta["height"], meta["width"], 3)

  reference = read_frames(round((720 + 186) * fps), 1)[0]
  reference = cv2.resize(reference, (128, 72), interpolation=cv2.INTER_AREA).astype(
    np.int16
  )
  accepted = []
  for stamp, (player, family, rally) in sorted(stamps.items()):
    # Only the first shot of each published motif has an exact video timestamp.
    # Restrict each snippet to the correct camera and the annotated striker.
    game = games[rally]
    near = "lee_chong_wei" if game == 1 else "lin_dan"
    start = max(0, round((stamp - 0.56) * fps))
    frames, times = [], []
    for offset, frame in enumerate(read_frames(start, round(0.99 * fps))):
      if wide_view(frame, reference):
        frames.append(frame)
        times.append((start + offset) / fps)
    if len(frames) < 9:
      continue
    tracks, clock = [], []
    result = model.predict(
      frames, imgsz=960, conf=0.30, classes=[0], verbose=False, device=0, half=True
    )
    for prediction, frame, t in zip(result, frames, times, strict=True):
      poses = identify(prediction, frame, False)
      if poses is not None:
        tracks.append(poses[0 if player == near else 1])
        clock.append(t)
    if len(tracks) < 8:
      continue
    windows = motion_windows(
      np.asarray(tracks), np.asarray(clock), "left" if player == "lin_dan" else "right"
    )
    if len(windows):
      best = windows[np.argmin(np.abs(windows[:, -1] - stamp))]
      if abs(best[-1] - stamp) <= 0.22:
        accepted.append((player, family, rally, stamp, best))
  if not accepted:
    raise ValueError("No matched human stroke/pose observations")
  players, families, rallies, times, values = zip(*accepted, strict=True)
  np.savez_compressed(
    folder / "england2018_tagged_motor.npz",
    players=players,
    families=families,
    rallies=rallies,
    source_times=times,
    windows=values,
    candidate_count=len(stamps),
  )
  print(
    "Directly matched named motor windows",
    len(accepted),
    "of",
    len(stamps),
    list(zip(players, families, strict=True)),
    flush=True,
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--data", type=Path, required=True)
  p.add_argument(
    "--tagged-match",
    action="store_true",
    help="Match the exact first-stroke timestamps to pose in the complete BWF video",
  )
  a = p.parse_args()
  model = YOLO(a.data / "source/yolo11s-pose.pt")
  if a.tagged_match:
    tagged_motion(model, a.data)
    return
  for name in CLIPS:
    extract(model, a.data / "source" / (name + ".mp4"), a.data / (name + "_coco17.npz"))


if __name__ == "__main__":
  main()
