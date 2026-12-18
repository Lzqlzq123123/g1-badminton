"""Track named, annotated strokes directly in each Fine-Badminton source video."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from supermimic.badminton.fine_intent import FIXTURES, LABELS
from supermimic.scripts.extract_badminton_pose import wide_view

PLAYERS = ("lin_dan", "lee_chong_wei")
# These references are inside an annotated rally of the released camera feed.
REF = {1: [7480], 2: [7300], 6: [3749], 7: [7490, 15977]}


def events(root, fixture, limit, max_frame, labels=None, identity=None):
  slug, roster, _, sections, split, *_ = FIXTURES[fixture]
  csv_path = root / f"match{fixture:02}.csv"
  rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig")))
  index = json.loads((root / "archive_index.json").read_text())
  assert (
    hashlib.sha256(csv_path.read_bytes()).hexdigest()
    == index["members"][fixture - 1]["sha256"]
  )
  selected = []
  if identity is not None:
    if identity["upper"] not in roster or identity["match"] != fixture:
      raise ValueError("Verified identity must name a player in the source fixture")
    sections = [(0, len(rows), identity["upper"])]
    split = identity["split"]
  for a, b, upper in sections:
    lower = next(p for p in roster if p != upper)
    for j in range(a, b):
      r = rows[j]
      left, right = int(r["start"]), int(r["end"])
      if identity is not None:
        start, end = identity["verified_frames"]
        if left < start or right > end:
          continue
      near = r["location"] in ("Lower Half", "下半区")
      player = lower if near else upper
      family = LABELS.get(r["label"])
      if (
        player not in PLAYERS
        or family is None
        or family == "service"
        or (labels and r["label"] not in labels)
        or right - left < 6
        or right > max_frame
      ):
        continue
      selected.append(
        dict(
          row=j + 1,
          player=player,
          family=family,
          view="near" if near else "far",
          start=left,
          end=right,
          label=r["label"],
          match=slug,
          split=split,
        )
      )
  keep = []
  for key in sorted({(r["player"], r["family"]) for r in selected}):
    group = [r for r in selected if (r["player"], r["family"]) == key]
    # Sample across the available interval, rather than the best-looking poses.
    keep.extend(
      group[q]
      for q in np.linspace(0, len(group) - 1, min(limit, len(group)), dtype=int)
    )
  return sorted(keep, key=lambda r: r["start"])


def court_pair(pred, h, w):
  if pred.keypoints is None:
    return None
  athletes = []
  for box, kp in zip(
    pred.boxes.xyxy.cpu().numpy(), pred.keypoints.data.cpu().numpy(), strict=True
  ):
    x1, y1, x2, y2 = box
    x = (x1 + x2) / (2 * w)
    feet = y2 / h
    tall = (y2 - y1) / h
    if not (
      0.06 < tall < 0.46
      and 0.36 < feet <= 1.01
      and abs(x - 0.5) < min(0.43, 0.16 + 0.46 * (feet - 0.37))
    ):
      continue
    if np.min(kp[[5, 6, 11, 12], 2]) < 0.34:
      continue
    athletes.append((feet, kp))
  if len(athletes) != 2:
    return None
  (fy, far), (ny, near) = sorted(athletes, key=lambda v: v[0])
  if fy > 0.72 or ny < 0.55 or ny - fy < 0.067:
    return None
  return {"near": near, "far": far}


def extract(args):
  root = args.data / "source/fine_badminton"
  media = (args.media or root / "pose_media") / f"match{args.match:02}_prefix.mp4"
  cap = cv2.VideoCapture(str(media))
  fps = cap.get(cv2.CAP_PROP_FPS)
  if fps <= 0:
    raise ValueError(str(media))
  n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  first_frame = round(fps * args.context_seconds[0])
  last_frame = round(fps * args.context_seconds[1])
  final = n - round(2 * fps)
  with media.open("rb") as video:
    source_hash = hashlib.file_digest(video, "sha256").hexdigest()
  identity = None
  if args.verified_identity:
    identity = json.loads(args.verified_identity.read_text())
    if identity["source_sha256"] != source_hash:
      raise ValueError("Identity manifest is for a different video")
    a, b = identity["verified_frames"]
    if not 0 <= a + first_frame < b - last_frame < n:
      raise ValueError("Insufficient context inside the verified video interval")
    identity = dict(identity, verified_frames=[a + first_frame, b - last_frame])
  ann = events(
    root, args.match, args.per_family, final - last_frame, args.label, identity
  )
  if not ann:
    raise ValueError("No annotations in recovered media")
  references = []
  ref_frames = args.reference_frames or REF.get(args.match)
  if not ref_frames:
    raise ValueError("Provide a wide broadcast reference with --reference-frames")
  for ref_frame in ref_frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_frame)
    ok, im = cap.read()
    if not ok:
      raise ValueError("Reference frame missing")
    references.append(
      cv2.resize(im, (128, 72), interpolation=cv2.INTER_AREA).astype(np.int16)
    )
  lookup = {}
  for j, r in enumerate(ann):
    r["context_start"] = max(0, r["start"] - first_frame)
    r["context_end"] = r["end"] + last_frame
    for k in range(r["context_start"], r["context_end"] + 1):
      lookup.setdefault(k, []).append(j)
  model = YOLO(str(args.data / "source/yolo11s-pose.pt"))
  keys = sorted(lookup)
  kept = {}
  batch = []
  nums = []

  def infer():
    if not batch:
      return
    results = model.predict(
      batch,
      imgsz=args.imgsz,
      conf=0.27,
      classes=[0],
      verbose=False,
      device=args.device,
      half=args.device != "cpu",
    )
    for t, im, pred in zip(nums, batch, results, strict=True):
      pair = court_pair(pred, *im.shape[:2])
      if pair:
        kept[t] = pair
    batch.clear()
    nums.clear()

  head = 0
  wide = 0
  for k in keys:
    if k - head > 56 or k < head:
      cap.set(cv2.CAP_PROP_POS_FRAMES, k)
      head = k
    while head < k:
      if not cap.grab():
        raise EOFError(str(k))
      head += 1
    ok, frame = cap.read()
    head += 1
    if ok and any(wide_view(frame, reference) for reference in references):
      batch.append(frame)
      nums.append(k)
      wide += 1
    if len(batch) == args.batch:
      infer()
  infer()
  cap.release()
  args.out.mkdir(exist_ok=True, parents=True)
  track, opponent_track, stroke_mask = [], [], []
  fr = []
  which = []
  for j, r in enumerate(ann):
    for k in range(r["context_start"], r["context_end"] + 1):
      if k in kept:
        fr.append(k)
        which.append(j)
        track.append(kept[k][r["view"]])
        opponent_track.append(kept[k]["far" if r["view"] == "near" else "near"])
        stroke_mask.append(r["start"] <= k <= r["end"])
  if not track:
    raise ValueError("No paired poses passed the broadcast-camera and pose filters")
  base = args.out / f"match{args.match:02}_tracks.npz"
  np.savez_compressed(
    base,
    frame=np.asarray(fr, np.int32),
    event=np.asarray(which, np.int32),
    kp=np.asarray(track, np.float32),
    opponent_kp=np.asarray(opponent_track, np.float32),
    stroke_mask=np.asarray(stroke_mask, bool),
    fps=fps,
  )
  info = dict(
    fixture=args.match,
    source_sha256=source_hash,
    verified_identity=str(args.verified_identity) if identity else None,
    annotation_sha256=hashlib.sha256(
      (root / f"match{args.match:02}.csv").read_bytes()
    ).hexdigest(),
    frame_reference=ref_frames,
    context_seconds=args.context_seconds,
    source_frames=n,
    total_requested=len(keys),
    wide_camera_frames=wide,
    paired_pose_frames=len(kept),
    candidate_events=len(ann),
    per_family_cap=args.per_family,
    events=ann,
    pose_model="YOLO11s-pose",
    pose_input_pixels=args.imgsz,
  )
  base.with_suffix(".json").write_text(
    json.dumps(info, indent=2, ensure_ascii=False) + "\n"
  )
  print(
    args.match,
    wide,
    len(kept),
    len(keys),
    Counter((r["player"], r["family"]) for r in ann),
    flush=True,
  )


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--data", type=Path, default=Path("../athlete_data"))
  ap.add_argument("--out", type=Path, default=Path("../athlete_data/swing_tracks"))
  ap.add_argument(
    "--match",
    type=int,
    required=True,
    choices=[index for index, fixture in FIXTURES.items() if fixture[1]],
  )
  ap.add_argument("--verified-identity", type=Path)
  ap.add_argument("--reference-frames", type=int, nargs="+")
  ap.add_argument("--context-seconds", type=float, nargs=2, default=(0.0, 0.0))
  ap.add_argument("--label", action="append", help="Exact annotation label, repeatable")
  ap.add_argument("--per-family", type=int, default=28)
  ap.add_argument(
    "--media",
    type=Path,
    help="Directory containing the verified remuxed source prefixes",
  )
  ap.add_argument("--device", default="0")
  ap.add_argument("--imgsz", type=int, default=960)
  ap.add_argument("--batch", type=int, default=16)
  args = ap.parse_args()
  if not all(0 <= seconds <= 10 for seconds in args.context_seconds):
    ap.error("Expected up to ten seconds of context before and after the strike")
  extract(args)
