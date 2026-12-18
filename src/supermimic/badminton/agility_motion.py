"""Audit G1 motion sources and fit a phase-free locomotion prior from PHUMA."""

import argparse
import csv
import hashlib
import json
import pickle
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter1d

CONTEXTS = (
  "forward",
  "running",
  "backward",
  "left",
  "right",
  "turn_left",
  "turn_right",
)


class _ArrayUnpickler(pickle.Unpickler):
  """PHUMA stores a NumPy dictionary. Resolve only the array reconstruction types."""

  def find_class(self, module, name):
    if module == "numpy" and name in ("ndarray", "dtype"):
      return getattr(np, name)
    if module in ("numpy.core.multiarray", "numpy._core.multiarray"):
      if name in ("_reconstruct", "scalar"):
        return getattr(np._core.multiarray, name)
    raise pickle.UnpicklingError(f"Unexpected constructor in PHUMA: {module}.{name}")


def read_clip(stream):
  version = np.lib.format.read_magic(stream)
  headers = {
    (1, 0): np.lib.format.read_array_header_1_0,
    (2, 0): np.lib.format.read_array_header_2_0,
  }
  shape, _, dtype = headers[version](stream)
  if shape != () or dtype != np.dtype(object):
    raise ValueError(f"Expected PHUMA's scalar object array, got {shape} {dtype}")
  return _ArrayUnpickler(stream).load().item()


def source_group(name, humanml):
  name = re.sub(r"_chunk_\d+$", "", name.removesuffix(".npy"))
  parts = name.split("/")
  if parts[0] == "humanml":
    item = parts[-1].removeprefix("M") + ".npy"
    return "humanml/" + humanml.get(item, item)
  if parts[0] == "EgoBody" and parts[1].startswith("recording_"):
    return "/".join(parts[:2])
  path = "/".join(part for part in parts if not re.fullmatch(r"subset_\d+", part))
  return re.sub(r"(?:_clip_?\d+)+$", "", path, flags=re.IGNORECASE)


def motion_context(velocity):
  x, y, yaw = velocity.T
  speed = np.hypot(x, y)
  context = np.where(x >= 1.4, 1, np.where(x >= 0.0, 0, 2))
  context = np.where(np.abs(y) > np.abs(x), np.where(y >= 0.0, 3, 4), context)
  context = np.where(speed >= 0.30, context, -1)
  return np.where(
    (np.abs(yaw) >= 0.6) & (speed < 0.65), np.where(yaw >= 0, 5, 6), context
  )


def _run_duration(mask, fps):
  edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
  return np.max(edges[1::2] - edges[::2], initial=0) / fps


def features(clip, joint_range):
  pos = np.asarray(clip["root_trans"], dtype=np.float64)
  quat = np.asarray(clip["root_ori"], dtype=np.float64)
  joint = np.asarray(clip["dof_pos"], dtype=np.float64)
  fps = float(clip["fps"])
  n = len(pos)
  if not 15 <= fps <= 120 or n < max(12, 0.4 * fps):
    return None
  if pos.shape != (n, 3) or quat.shape != (n, 4) or joint.shape != (n, 29):
    return None
  if any(not np.all(np.isfinite(value)) for value in (pos, quat, joint)):
    return None
  norm = np.linalg.norm(quat, axis=1)
  if np.any(np.abs(norm - 1.0) > 0.05):
    return None
  x, y, z, w = (quat / norm[:, None]).T
  heading = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
  smooth_pos = gaussian_filter1d(pos, 0.045 * fps, axis=0, mode="nearest")
  vx, vy, vz = (np.gradient(smooth_pos, axis=0) * fps).T
  wz = np.gradient(gaussian_filter1d(heading, 0.045 * fps, mode="nearest")) * fps
  cos_yaw, sin_yaw = np.cos(heading), np.sin(heading)
  body_v = np.column_stack(
    (cos_yaw * vx + sin_yaw * vy, -sin_yaw * vx + cos_yaw * vy, wz)
  )
  speed = np.hypot(vx, vy)
  dq = np.gradient(joint, axis=0) * fps
  gravity = np.column_stack((-2 * (x * z - w * y), -2 * (y * z + w * x)))
  upright = 1 - 2 * (x * x + y * y) > 0.65
  legal = (
    (joint >= joint_range[:, 0] - 0.07) & (joint <= joint_range[:, 1] + 0.07)
  ).all(1)
  frame_ok = upright & legal & (pos[:, 2] > 0.4) & (speed < 6.5) & (np.abs(wz) < 8)
  frame_ok &= (np.abs(dq) < 32).all(1)
  margin = max(2, int(0.09 * fps))
  frame_ok[:margin] = False
  frame_ok[-margin:] = False
  if frame_ok.sum() < 6:
    return None
  context = motion_context(body_v)
  skill = {
    label
    for col, label in enumerate(CONTEXTS)
    if _run_duration(frame_ok & (context == col), fps) >= 0.18
  }
  if _run_duration(frame_ok & (body_v[:, 0] >= 2.2), fps) >= 0.18:
    skill.add("sprint")
  if _run_duration(frame_ok & (np.abs(body_v[:, 1]) >= 0.7), fps) >= 0.18:
    skill.add("fast_lateral")
  braking = (speed > 0.7) & (np.gradient(speed) * fps < -2.5)
  if _run_duration(frame_ok & braking, fps) >= 0.12:
    skill.add("braking_candidate")
  if (
    np.any(frame_ok & (vz > 0.9))
    and np.any(frame_ok & (vz < -0.65))
    and np.ptp(pos[:, 2]) > 0.16
  ):
    skill.add("jump_candidate")
  vector = np.column_stack((joint, 0.14 * dq, 0.6 * gravity)).astype(np.float32)
  return vector, context, frame_ok, skill, n / fps


def _held_out(group):
  return (
    int.from_bytes(hashlib.blake2b(group.encode(), digest_size=2).digest(), "big")
    < 6554
  )


def fit_prior(archive, source_index, out, *, seed=120619):
  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  assert model.nq == 36 and model.njnt == 30
  joints = [model.joint(i).name for i in range(1, model.njnt)]
  joint_range = model.jnt_range[1:]
  rng = np.random.default_rng(seed)
  pool = [defaultdict(list) for _ in CONTEXTS]
  counts = Counter()
  skills_by_source = defaultdict(set)
  sources = defaultdict(set)
  duration = Counter()
  with source_index.open(newline="") as stream:
    humanml = {row["new_name"]: row["source_path"] for row in csv.DictReader(stream)}
  out.mkdir(parents=True, exist_ok=True)
  with zipfile.ZipFile(archive) as bank, (out / "clips.jsonl").open("w") as report:
    for entry in bank.infolist():
      name = entry.filename
      if not name.startswith("data/g1/") or not name.endswith(".npy"):
        continue
      group = source_group(name.removeprefix("data/g1/"), humanml)
      split = "holdout" if _held_out(group) else "train"
      counts[f"{split}_archive_clips"] += 1
      sources[f"{split}_archive"].add(group)
      with bank.open(entry) as stream:
        result = features(read_clip(stream), joint_range)
      if result is None:
        counts[f"{split}_rejected_clips"] += 1
        continue
      vector, context, usable, skill, seconds = result
      duration[split] += seconds
      counts[f"{split}_usable_clips"] += 1
      sources[f"{split}_usable"].add(group)
      for label in skill:
        skills_by_source[f"{split}_{label}"].add(group)
      report.write(
        json.dumps(
          dict(
            clip=name, source=group, split=split, skills=sorted(skill), seconds=seconds
          )
        )
        + "\n"
      )
      if split == "holdout":
        continue
      for col, label in enumerate(CONTEXTS):
        if label not in skill:
          continue
        selected = np.flatnonzero(usable & (context == col))
        rows = pool[col][group]
        if len(rows) < 6:
          take = rng.choice(selected, min(2, len(selected)), replace=False)
          rows.extend(vector[take])
  centers = []
  scales = []
  fitted_sources = set()
  for groups in pool:
    fitted_sources.update(groups)
    representatives = [rows[0] for rows in groups.values()]
    extra = [row for rows in groups.values() for row in rows[1:]]
    remaining = max(0, 28000 - len(representatives))
    if len(extra) > remaining:
      extra = [extra[i] for i in rng.choice(len(extra), remaining, replace=False)]
    points = np.asarray(representatives + extra, dtype=np.float32)
    if len(points) < 24:
      raise ValueError(
        f"Insufficient locomotion examples for {CONTEXTS[len(centers)]}: {len(points)}"
      )
    scale = np.maximum(
      (np.quantile(points, 0.85, axis=0) - np.quantile(points, 0.15, axis=0)) * 0.5,
      0.12,
    )
    scaled = (points / scale).astype(np.float32)
    prototype, _ = kmeans2(scaled, 24, minit="++", iter=18, rng=rng)
    centers.append(prototype)
    scales.append(scale)
  np.savez_compressed(
    out / "prior.npz",
    centers=np.stack(centers),
    scales=np.stack(scales),
    joint_names=joints,
  )
  summary = dict(
    archive=str(archive.resolve()),
    clips=counts,
    hours={k: v / 3600 for k, v in duration.items()},
    distinct_sources={k: len(items) for k, items in sources.items()},
    skills_by_distinct_source={k: len(items) for k, items in skills_by_source.items()},
    prior_train_sources=len(fitted_sources),
    sources_per_context={
      key: len(group) for key, group in zip(CONTEXTS, pool, strict=True)
    },
    holdout_fraction=0.1,
    seed=seed,
    context_order=CONTEXTS,
  )
  (out / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n"
  )
  print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--archive", required=True, type=Path)
  parser.add_argument("--humanml-source-index", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  if args.out.exists() and any(args.out.iterdir()):
    parser.error("Use a fresh output directory")
  fit_prior(args.archive, args.humanml_source_index, args.out)


if __name__ == "__main__":
  main()
