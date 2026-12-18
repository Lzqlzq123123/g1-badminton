"""Player-specific, broadcast-projected G1 pose reward for stroke execution."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from supermimic.scripts.train_badminton_styles import motion_windows

from .additional_tactics import ARCHIVE, SHOT_TYPES
from .athletes import FAMILIES
from .spatial_tactics import MATCH_ROSTER, read_rows

PLAYERS = ("lin_dan", "lee_chong_wei")
PHASES = np.array([-0.13, -0.065, 0.0, 0.08])
FEATURES = (
  "racket_elbow_flex_rad",
  "offhand_elbow_flex_rad",
  "left_knee_flex_rad",
  "right_knee_flex_rad",
  "racket_wrist_above_shoulder_torsos",
)
JOINTS = tuple(
  f"{leg}_{joint}_link"
  for joint in (
    "shoulder_pitch",
    "elbow",
    "wrist_roll",
    "hip_pitch",
    "knee",
    "ankle_pitch",
  )
  for leg in ("left", "right")
)


def pose_features(xy, role, confidence=None):
  """COCO landmarks 5..16 already projected with vertical positive upwards."""
  sh, el, wr, hip, knee, ankle = xy.split(2, dim=-2)
  torso = (sh.mean(-2) - hip.mean(-2)).norm(dim=-1)
  eps = torch.finfo(xy.dtype).eps

  def flex(u, v):
    norm = u.norm(dim=-1) * v.norm(dim=-1)
    cos = (u * v).sum(-1) / norm.clamp_min(eps)
    good = torch.minimum(u.norm(dim=-1), v.norm(dim=-1)) > 0.06 * torso[..., None]
    return (torch.pi - torch.acos(cos.clamp(-0.99999, 0.99999))).masked_fill(
      ~good, torch.nan
    )

  arm = flex(sh - el, wr - el)
  leg = flex(hip - knee, ankle - knee)
  wrist = (wr[..., 1] - sh[..., 1]) / torso.clamp_min(eps)[..., None]
  if confidence is not None:
    s, e, w, h, k, a = confidence.split(2, dim=-1)
    arm = arm.masked_fill(torch.minimum(torch.minimum(s, e), w) < 0.47, torch.nan)
    leg = leg.masked_fill(torch.minimum(torch.minimum(h, k), a) < 0.47, torch.nan)
    wrist = wrist.masked_fill(
      (torch.minimum(s, w) < 0.47)
      | (torch.minimum(s.amin(-1), h.amin(-1)) < 0.47)[..., None],
      torch.nan,
    )
  role = role.long()[..., None]
  feats = torch.cat(
    (arm.gather(-1, role), arm.gather(-1, 1 - role), leg, wrist.gather(-1, role)),
    dim=-1,
  )
  return feats.masked_fill(~(torso > eps)[..., None], torch.nan)


class MotionReward(nn.Module):
  def __init__(self, centres, scales, tilt_degrees):
    super().__init__()
    for name, array in (("centres", centres), ("scales", scales), ("phases", PHASES)):
      self.register_buffer(name, torch.as_tensor(array, dtype=torch.float32))
    theta = np.deg2rad(tilt_degrees)
    self.register_buffer(
      "image_up", torch.tensor([np.sin(theta), 0, np.cos(theta)], dtype=torch.float32)
    )

  @classmethod
  def load(cls, path, device="cpu"):
    s = torch.load(path, weights_only=True, map_location="cpu")
    if (
      s["version"] != 1
      or tuple(s["features"]) != FEATURES
      or tuple(s["families"]) != FAMILIES
    ):
      raise ValueError("Unsupported athlete motion reward")
    return cls(s["centres"], s["scales"], s["tilt_degrees"]).to(device).eval()

  def body_ids(self, mj_model):
    from .scene import SIDES

    return torch.tensor(
      [[mj_model.body(f"{side}/{name}").id for name in JOINTS] for side in SIDES],
      device=self.centres.device,
    )

  def observe(self, world_xpos, body_ids):
    """MuJoCo world body origins in metres. Output [2*n,5], near player then far."""
    xyz = world_xpos[:, body_ids].transpose(0, 1)
    projected = torch.stack((xyz[..., 1], (xyz * self.image_up).sum(-1)), -1)
    role = torch.arange(2, device=xyz.device)[:, None].expand(xyz.shape[:2])
    return pose_features(projected, role).reshape(-1, len(FEATURES))

  def style_reward(self, x, role, family, phase_seconds, view=None):
    """Tensor-only reward, first contact occurs at t=0; -1 requests untyped style."""
    role = role.long()
    view = role if view is None else view.long()
    family = family.long()
    family = torch.where((family >= 0) & (family < 7), family, 7)
    t = phase_seconds.reshape_as(role).to(self.phases.dtype)
    after = torch.searchsorted(self.phases, torch.nan_to_num(t).contiguous()).clamp(
      1, len(PHASES) - 1
    )
    before = after - 1
    ratio = (
      (torch.nan_to_num(t) - self.phases[before])
      / (self.phases[after] - self.phases[before])
    ).clamp(0, 1)[..., None]
    centre = torch.lerp(
      self.centres[role, view, family, before],
      self.centres[role, view, family, after],
      ratio,
    )
    scale = torch.lerp(
      self.scales[role, view, family, before],
      self.scales[role, view, family, after],
      ratio,
    )
    valid = torch.isfinite(x)
    delta = (torch.where(valid, x, centre) - centre) / scale
    # Student-t-like distance limits the contribution of foreshortened limbs.
    loss = (torch.log1p(delta.square()) * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    return torch.exp(-loss) * (valid.sum(-1) >= 3) * (t >= -0.18) * (t <= 0.12)


def project_image(points, role):
  v = torch.as_tensor(np.asarray(points), dtype=torch.float32)
  p = v[..., 5:17, :2] * v.new_tensor([1, -1])
  c = v[..., 5:17, 2] if v.shape[-1] == 3 else None
  out = pose_features(p, torch.full(p.shape[:-2], role, dtype=torch.long), c)
  return out.numpy()


def motion_rows(root):
  out = []
  for path in sorted(root.rglob("*_coco17.npz")):
    with np.load(path, allow_pickle=False) as d:
      match = (
        str(d["match_id"])
        if "match_id" in d
        else ("england2018_qf" if "england2018" in path.name else "london2012_final")
      )
      # The complete England 2018 match is reserved for independent typed testing.
      if match == "england2018_qf":
        continue
      split = "test" if path.parent.name == "unseen_matches" else "train"
      t = d["times"]
      for role, player in enumerate(PLAYERS):
        if player not in d:
          continue
        kp = d[player]
        view = int(str(d["near"]) != player)
        windows = motion_windows(kp, t, ("left", "right")[role])
        vals = project_image(kp, role)
        for centre in windows[:, -1]:
          target = centre + PHASES
          hi = np.searchsorted(t, target).clip(1, len(t) - 1)
          lo = hi - 1
          # Adjacent samples in one continuous tracking span. Never bridge scene cuts.
          if (t[hi] - t[lo] > 0.13).any() or target[0] < t[0] or target[-1] > t[-1]:
            continue
          a = (target - t[lo]) / (t[hi] - t[lo])
          values = vals[lo] + a[:, None] * (vals[hi] - vals[lo])
          values[a == 1] = vals[hi[a == 1]]
          values[a == 0] = vals[lo[a == 0]]
          if np.isfinite(values).sum(axis=1).min() < 3:
            continue
          out.append(
            dict(
              match=match, view=view, role=role, family=-1, values=values, split=split
            )
          )
  return out


def contact_rows(root):
  # Reuse the checked 88-column join, action one-hot and per-rally clock test.
  paired = {(p["match"], p["rally"], p["row"]): p for p in read_rows(root)}
  out = []
  with ZipFile(root / "source" / ARCHIVE) as z:
    for match in MATCH_ROSTER:
      for path in sorted(
        p
        for p in z.namelist()
        if p.startswith(f"stroke{match}/") and p.endswith(".csv")
      ):
        rally = Path(path).stem
        coord = f"S{match}/{rally}.csv"
        if coord not in z.namelist():
          continue
        arr = np.loadtxt(io.BytesIO(z.read(coord)), delimiter=",", ndmin=2)
        for i, r in enumerate(
          csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig")))
        ):
          identity = paired.get((match, rally, i + 1))
          if identity is None:
            continue
          role = PLAYERS.index(identity["player"])
          view = int(r["Player"] == "B")
          raw = arr[i, 5:39] if view else arr[i, 41:75]
          pos = raw.reshape(17, 2)
          torso = np.linalg.norm(pos[[5, 6]].mean(0) - pos[[11, 12]].mean(0))
          if torso <= 9:
            continue
          x = project_image(pos, role)
          if np.isfinite(x).sum() < 3:
            continue
          out.append(
            dict(
              match=f"Ding-S{match}",
              role=role,
              view=view,
              family=FAMILIES.index(SHOT_TYPES[r["Stroke Type"]]),
              values=x,
              split="test" if match == 1 else "train",
            )
          )
  return out


def camera_pitch(root):
  sources = json.loads((root / "footwork_priors.json").read_text())["sources"]
  matches = {}
  for v in sources.values():
    if v["split"] != "train":
      continue
    h = np.linalg.inv(v["homography_image_to_world"])
    a, b = h[:, 0], h[:, 1]
    u = a[:2] - a[2] * np.array([320.0, 180.0])
    w = b[:2] - b[2] * np.array([320.0, 180.0])
    focal = np.sqrt((u @ u - w @ w) / (b[2] ** 2 - a[2] ** 2))
    normal = np.cross([*u / focal, a[2]], [*w / focal, b[2]])
    tilt = np.rad2deg(np.arcsin(abs(normal[2]) / np.linalg.norm(normal)))
    matches.setdefault(v["match_id"], []).append(float(tilt))
  return {k: float(np.mean(v)) for k, v in matches.items()}


def robust(rows):
  v = np.stack([r["values"] for r in rows])
  m = np.nanmedian(v, axis=0)
  spread = 1.4826 * np.nanmedian(abs(v - m), axis=0)
  return m, spread


def mix(target, data, strength):
  if not data:
    return target.copy()
  # Each fixture has an equal vote inside a view; duplicate clips contribute to the same fixture.
  anchors = [
    robust([r for r in data if r["match"] == m])[0]
    for m in sorted({r["match"] for r in data})
  ]
  median = np.nanmean(anchors, axis=0)
  n = np.isfinite(np.stack([r["values"] for r in data])).sum(0)
  weight = n / (n + strength)
  return np.where(np.isfinite(median), weight * median + (1 - weight) * target, target)


def fit_motion(root, out):
  torch.set_num_threads(1)
  out.mkdir(parents=True, exist_ok=True)
  swings = motion_rows(root)
  hits = contact_rows(root)
  pitch = camera_pitch(root)
  angle = float(np.median(list(pitch.values())))
  centre = np.zeros((2, 2, 8, 4, 5))
  scale = np.zeros_like(centre)
  train = [r for r in swings if r["split"] == "train"]
  contact = [r for r in hits if r["split"] == "train"]
  for role in range(2):
    rows = [r for r in train if r["role"] == role]
    base, spread = robust(rows)
    for view in range(2):
      sv = [r for r in rows if r["view"] == view]
      trend = mix(base, sv, 14)
      view_spread = robust(sv)[1]
      typical = np.nan_to_num(0.5 * spread + 0.5 * view_spread, nan=0.5)
      hv = [r for r in contact if r["role"] == role and r["view"] == view]
      any_contact = mix(trend[2], hv, 10)
      for f in range(8):
        scoped = [r for r in contact if r["role"] == role and r["family"] == f]
        svh = [r for r in scoped if r["view"] == view]
        shape = mix(mix(any_contact, scoped, 12), svh, 8) if f < 7 else any_contact
        # The corpus identifies family at impact, phase in untyped swing windows. Near
        # impact, interpolate the observed contact correction onto the phase trajectory.
        centre[role, view, f] = trend + np.exp(-np.abs(PHASES) / 0.065)[:, None] * (
          shape - trend[2]
        )
        scale[role, view, f] = np.maximum(typical, [0.32, 0.40, 0.30, 0.30, 0.30])
  if not np.isfinite(centre).all() or not np.isfinite(scale).all():
    raise ValueError("Insufficient finite pose observations")
  torch.save(
    dict(
      version=1,
      features=list(FEATURES),
      families=list(FAMILIES),
      centres=torch.tensor(centre, dtype=torch.float32),
      scales=torch.tensor(scale, dtype=torch.float32),
      tilt_degrees=angle,
    ),
    out / "motion.pt",
  )
  model = MotionReward.load(out / "motion.pt")
  report = dict(
    features=list(FEATURES),
    phase_seconds=PHASES.tolist(),
    tilt_by_train_fixture=pitch,
    simulated_broadcast_pitch_degrees=angle,
    contact_source="https://github.com/Ning-D/Evaluate_Badminton_Stroke",
    target="Torso-normalized image-plane wrist elevation and projected limb flexion; frontal oblique monocular observations. No true 3D joint torque or impact timing from wrist-speed peaks. Court-end labels/priors separate near and far views; these broadcasts are independent cameras and are not a synchronized stereo pair. Family-specific targets use named annotated poses at impact. The measured generic phase profile uses wrist-speed peaks; the shorter family correction away from impact is a regularization assumption.",
    athletes={},
  )
  for role, player in enumerate(PLAYERS):
    stats = {}
    for label, allrows in [("phase_windows", swings), ("family_contacts", hits)]:
      rr = [r for r in allrows if r["role"] == role]
      training = [r for r in rr if r["split"] == "train"]
      test = [r for r in rr if r["split"] == "test"]
      assert not ({r["match"] for r in training} & {r["match"] for r in test})
      pred = []
      neutral = []
      observed = []
      rewards = []
      baseline = (
        robust(training)[0]
        if label == "phase_windows"
        else np.nanmedian(np.stack([r["values"] for r in training]), axis=0)
      )
      if label == "phase_windows":
        baseline = np.nanmedian(baseline, axis=0)
      for r in test:
        f = r["family"] if label == "family_contacts" else 7
        phases = [2] if label == "family_contacts" else range(4)
        for i in phases:
          x = r["values"] if label == "family_contacts" else r["values"][i]
          expected = centre[role, r["view"], f, i]
          pred.append(abs(x - expected))
          neutral.append(abs(x - baseline))
          observed.append(x)
          rewards.append(
            float(
              model.style_reward(
                torch.tensor(x).float()[None],
                torch.tensor([role]),
                torch.tensor([f]),
                torch.tensor([PHASES[i]]),
                torch.tensor([r["view"]]),
              )[0]
            )
          )
      stats[label] = dict(
        train=len(training),
        test=len(test),
        train_fixtures=dict(Counter(r["match"] for r in training)),
        test_fixtures=dict(Counter(r["match"] for r in test)),
        train_by_view=dict(Counter(("near", "far")[r["view"]] for r in training)),
        mean_abs_error=np.nanmean(pred, axis=0).tolist(),
        unconditioned_player_median_error=np.nanmean(neutral, axis=0).tolist(),
        heldout_mean_reward=float(np.mean(rewards)),
        observed_validity=np.isfinite(observed).mean(0).tolist(),
      )
    # Independent, named GGAB windows on the same held-out S1 fixture. Only
    # the three racket-elbow samples and wrist peak are phase-resolved here.
    from supermimic.scripts.train_badminton_styles import TRAIN_MATCHES, match_payload

    match = match_payload((root / "source" / (TRAIN_MATCHES[1] + ".html")).read_text())
    games = {r["rallyNumber"]: r["gameNumber"] for r in match["pointProgression"]}
    with np.load(root / "england2018_tagged_motor.npz", allow_pickle=False) as tags:
      use = tags["players"] == player
      angles = []
      wrists = []
      offsets = []
      family_counts = Counter()
      for family, rally, stamp, values in zip(
        tags["families"][use],
        tags["rallies"][use],
        tags["source_times"][use],
        tags["windows"][use],
        strict=True,
      ):
        near = PLAYERS[1] if games[int(rally)] == 1 else PLAYERS[0]
        view = int(near != player)
        family = str(family)
        fi = FAMILIES.index(family)
        expect = centre[role, view, fi]
        angles.append(abs(values[6:9] - expect[:3, 0]))
        wrists.append(abs(values[0] - expect[2, 4]))
        offsets.append(abs(values[-1] - stamp))
        family_counts[family] += 1
      stats["ggab_typed_phase_holdout"] = dict(
        match="england2018_qf (same fixture as Ding-S1)",
        windows=len(angles),
        types=dict(family_counts),
        racket_elbow_phase_mae_rad=np.mean(angles, axis=0).tolist(),
        racket_wrist_peak_mae_torsos=float(np.mean(wrists)),
        median_abs_peak_to_published_anchor_s=float(np.median(offsets)),
      )
    report["athletes"][player] = stats
  (out / "evaluation.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  return report


if __name__ == "__main__":
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--data", type=Path, default=Path("../athlete_data"))
  cli.add_argument("--out", type=Path, default=Path("../checkpoints/athletes_motion"))
  args = cli.parse_args()
  print(json.dumps(fit_motion(args.data, args.out)["athletes"], indent=2))
