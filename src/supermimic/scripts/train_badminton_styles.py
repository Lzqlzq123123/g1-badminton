"""Fit shot distributions and movement descriptors from two identified athletes."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from supermimic.badminton.athletes import (
  CONTACTS,
  DIRECTIONS,
  FAMILIES,
  HEIGHTS,
  HISTORY,
  PlayerStyle,
  TacticalStudent,
)

TRAIN_MATCHES = (
  "lee-chong-wei-vs-lin-dan-2011-08-14",
  "lin-dan-vs-lee-chong-wei-2018-03-16",
)
TEST_MATCHES = (
  "taufik-hidayat-vs-lin-dan-2012-03-09",
  "lee-chong-wei-vs-tommy-sugiarto-2018-06-30",
)
PLAYERS = ("lin_dan", "lee_chong_wei")


def match_payload(html):
  def find(node):
    if isinstance(node, dict):
      data = node.get("data")
      if isinstance(data, dict) and "tape" in data and "sideA" in data:
        return data
      children = node.values()
    elif isinstance(node, list):
      children = node
    else:
      return None
    for child in children:
      found = find(child)
      if found is not None:
        return found
    return None

  for raw in re.findall(
    r"<script[^>]*>self\.__next_f\.push\((.*?)\)</script>", html, re.S
  ):
    message = json.loads(raw)
    if (
      len(message) < 2 or not isinstance(message[1], str) or '"tape":' not in message[1]
    ):
      continue
    obj = find(json.loads(message[1].partition(":")[2]))
    if obj is not None:
      return obj
  raise ValueError("No named player statistics in source HTML")


def match_counts(data, player):
  counts = np.zeros((3, len(FAMILIES), len(DIRECTIONS)))
  responses = np.zeros((3, len(FAMILIES), 3, len(FAMILIES), 3))
  heights = np.zeros((len(HEIGHTS), len(FAMILIES)))
  featured = [
    person
    for side in ("sideA", "sideB")
    for person in data[side]
    if (person["slug"] or "").replace("-", "_") == player
  ]
  if not featured:
    return counts, responses, heights
  person = featured[0]
  for family, entries in person["drilldowns"]["used"].items():
    if family not in FAMILIES:
      continue
    for event in entries:
      side, direction = event["strikingSideCode"], event["directionCode"]
      if side in CONTACTS and direction in DIRECTIONS:
        counts[
          CONTACTS.index(side), FAMILIES.index(family), DIRECTIONS.index(direction)
        ] += event["total"]
  for group in (person.get("contactHeights") or {}).get("scopes", []):
    family = group["familyCode"]
    if family in FAMILIES:
      for row in group["slices"]:
        heights[HEIGHTS.index(row["key"]), FAMILIES.index(family)] += row["count"]

  # A motif occurrence has an exact first-stroke timestamp. Distinct anchored
  # repetitions are real observations. De-duplicate overlapping internal pairs
  # conservatively when the publisher has not timestamped those individual shots.
  occurrences = {}
  for length in ("three", "five"):
    for motif in data["shotPatterns"][length]:
      sequence = [tuple(s.split("|")) for s in motif["key"].split(">")]
      for index, (before, after) in enumerate(
        zip(sequence, sequence[1:], strict=False)
      ):
        if (
          after[0] != person["label"]
          or before[2] not in FAMILIES
          or after[2] not in FAMILIES
          or after[1] not in CONTACTS
          or before[3] not in DIRECTIONS
          or after[3] not in DIRECTIONS
        ):
          continue
        for event in motif["occurrences"]:
          key = (event["rallyId"], before, after)
          anchored = occurrences.setdefault(key, set())
          if index == 0:
            anchored.add(event["timestampSeconds"])
  for (_, before, after), anchored in occurrences.items():
    responses[
      CONTACTS.index(after[1]),
      FAMILIES.index(before[2]),
      DIRECTIONS.index(before[3]),
      FAMILIES.index(after[2]),
      DIRECTIONS.index(after[3]),
    ] += max(1, len(anchored))
  return counts, responses, heights


def censored_family_prior(data, player):
  # Only the six most-used families have a complete hand/line table. For an
  # omitted family use its observed point-ending labels and, where available,
  # its annotated contact-height total. Otherwise its use is interval censored
  # between the observed lower bound and the sixth-ranked family's frequency.
  person = next(
    p
    for side in ("sideA", "sideB")
    for p in data[side]
    if p["slug"] and p["slug"].replace("-", "_") == player
  )
  added = np.zeros((len(CONTACTS), len(FAMILIES), len(DIRECTIONS)))
  height_totals = {
    s["familyCode"]: s["annotated"]
    for s in (person.get("contactHeights") or {}).get("scopes", [])
  }
  cutoff = min(x["value"] for x in person["families"])
  for j, family in enumerate(FAMILIES):
    if family in person["drilldowns"]["used"]:
      continue
    observed = np.zeros((len(CONTACTS), len(DIRECTIONS)))
    for key in ("won", "lost"):
      for row in person["drilldowns"][key].get("family:" + family, []):
        c, d = row["strikingSideCode"], row["directionCode"]
        if c in CONTACTS and d in DIRECTIONS:
          observed[CONTACTS.index(c), DIRECTIONS.index(d)] += row["total"]
    mass = height_totals.get(family, (min(cutoff, observed.sum()) + cutoff) / 2)
    added[:, j] = mass * (observed + 0.5) / (observed.sum() + 0.5 * observed.size)
  return added


def distill(profile, rank=14):
  # Factorised embedding classifier. Each row is a receiving context and each
  # column is one of 21 joint stroke/line decisions. Minimise forward KL from
  # the corresponding player's smoothed source posterior, never the opponent's.
  teacher = np.array(
    [
      profile.probabilities(c, p, h).ravel()
      for c in range(len(CONTACTS))
      for h in range(len(HEIGHTS))
      for p in HISTORY
    ]
  )
  logits = np.log(teacher)
  logits -= logits.mean(axis=1, keepdims=True)
  bias = logits.mean(axis=0)
  u, singular, vt = np.linalg.svd(logits - bias, full_matrices=False)
  weights = [
    u[:, :rank] * np.sqrt(singular[:rank]),
    np.sqrt(singular[:rank, None]) * vt[:rank],
    bias.copy(),
  ]
  m, v = ([np.zeros_like(w) for w in weights] for _ in range(2))
  for step in range(1, 121):
    e, d, b = weights
    logits = e @ d + b
    pred = np.exp(logits - logits.max(axis=1, keepdims=True))
    pred /= pred.sum(axis=1, keepdims=True)
    diff = (pred - teacher) / len(teacher)
    for i, grad in enumerate((diff @ d.T, e.T @ diff, diff.sum(axis=0))):
      m[i] = 0.9 * m[i] + 0.1 * grad
      v[i] = 0.999 * v[i] + 0.001 * grad**2
      weights[i] -= (
        0.009 * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-9)
      )
  e, d, b = weights
  student = TacticalStudent(
    e.reshape(len(CONTACTS), len(HEIGHTS), len(HISTORY), -1), d, b
  )
  out = np.array(
    [
      student.probabilities(c, h, p).ravel()
      for c in range(len(CONTACTS))
      for h in range(len(HEIGHTS))
      for p in HISTORY
    ]
  )
  return student, float(np.mean(np.sum(teacher * np.log(teacher / out), axis=1)))


def heldout_scores(profile, observations):
  counts, pairs, heights = observations
  height_prior = profile.heights.sum(axis=1) + 1
  height_prior /= height_prior.sum()

  def prediction(c, previous):
    return sum(
      height_prior[h] * profile.student.probabilities(c, h, previous)
      for h in range(len(HEIGHTS))
    )

  marginal = np.stack([prediction(c, None) for c in range(len(CONTACTS))])
  pair_loss, blind_loss = 0.0, 0.0
  for c, f, d, j, k in zip(*np.nonzero(pairs), strict=True):
    observed = pairs[c, f, d, j, k]
    pair_loss -= observed * np.log(prediction(c, (FAMILIES[f], DIRECTIONS[d]))[j, k])
    blind_loss -= observed * np.log(marginal[c, j, k])
  active = heights.sum(axis=0) > 0
  contact_prior = profile.counts.sum(axis=(1, 2))
  contact_prior /= contact_prior.sum()
  height_loss = 0.0
  for h in range(len(HEIGHTS)):
    p = sum(
      contact_prior[c] * profile.student.probabilities(c, h, None).sum(axis=1)
      for c in range(len(CONTACTS))
    )[active]
    height_loss -= np.dot(heights[h, active], np.log(p / p.sum()))
  supported = counts.sum(axis=(0, 2)) > 0
  censored_eval = marginal[:, supported]
  censored_eval /= censored_eval.sum(axis=(1, 2), keepdims=True)
  return dict(
    top_listed_family_and_direction_nll=float(
      -(counts[:, supported] * np.log(censored_eval)).sum() / counts.sum()
    ),
    tagged_strokes=int(counts.sum()),
    contextual_pairs=int(pairs.sum()),
    height_observations=int(heights.sum()),
    shot_and_direction_nll=float(-(counts * np.log(marginal)).sum() / counts.sum()),
    contextual_pair_nll=float(pair_loss / pairs.sum()),
    without_previous_shot_nll=float(blind_loss / pairs.sum()),
    height_conditioned_shot_nll=float(height_loss / heights.sum()),
  )


MOTOR_FEATURES = (
  "wrist_height",
  "travel",
  "peak_speed",
  "elbow_flexion",
  "offhand_height",
  "knee_flexion",
  "elbow_early",
  "elbow_mid",
  "elbow_peak",
)


def motion_windows(points, times, hand):
  sh, el, wr = (5, 7, 9) if hand == "left" else (6, 8, 10)
  xy = points[:, :, :2]
  torso = xy[:, [5, 6]].mean(axis=1) - xy[:, [11, 12]].mean(axis=1)
  scale = np.maximum(np.linalg.norm(torso, axis=1), 1.0)
  wrist = (xy[:, wr] - xy[:, sh]) / scale[:, None]
  upper, lower = xy[:, sh] - xy[:, el], xy[:, wr] - xy[:, el]
  cos_angle = (upper * lower).sum(axis=1) / np.maximum(
    np.linalg.norm(upper, axis=1) * np.linalg.norm(lower, axis=1), 1.0e-6
  )
  flex = np.pi - np.arccos(np.clip(cos_angle, -1, 1))
  other_sh, other_wr = (6, 10) if hand == "left" else (5, 9)
  offhand = (xy[:, other_sh, 1] - xy[:, other_wr, 1]) / scale
  upper_leg, lower_leg = (
    xy[:, [11, 12]] - xy[:, [13, 14]],
    xy[:, [15, 16]] - xy[:, [13, 14]],
  )
  cos_knee = (upper_leg * lower_leg).sum(axis=2) / np.maximum(
    np.linalg.norm(upper_leg, axis=2) * np.linalg.norm(lower_leg, axis=2), 1e-6
  )
  knee = (np.pi - np.arccos(np.clip(cos_knee, -1, 1))).mean(axis=1)
  valid = (points[:, [sh, el, wr, 11, 12], 2].min(axis=1) > 0.48) & (scale > 9)
  offhand[points[:, [other_sh, other_wr], 2].min(axis=1) < 0.45] = np.nan
  knee[points[:, 11:17, 2].min(axis=1) < 0.45] = np.nan
  # Never differentiate across cuts, dropped people or changes of camera.
  chunks = np.split(
    np.flatnonzero(valid), np.flatnonzero(np.diff(times[valid]) > 0.13) + 1
  )
  samples = []
  for idx in chunks:
    if len(idx) < 8:
      continue
    t = times[idx]
    w = wrist[idx]
    smooth = (w[:-2] + 2 * w[1:-1] + w[2:]) / 4
    velocity = np.linalg.norm(np.gradient(smooth, t[1:-1], axis=0), axis=1)
    peaks, _ = find_peaks(
      velocity,
      height=1.4,
      prominence=0.65,
      distance=max(2, round(0.32 / np.median(np.diff(t)))),
    )
    for peak in peaks:
      j = peak + 1
      pre = np.searchsorted(t, t[j] - 0.16)
      if t[j] - t[0] < 0.13 or t[-1] - t[j] < 0.08:
        continue
      travel = float(np.linalg.norm(w[j] - w[pre]))
      if travel < 0.12 or travel > 2.8 or velocity[peak] > 18:
        continue
      samples.append(
        (
          float(-w[j, 1]),
          travel,
          float(velocity[peak]),
          float(np.median(flex[idx[pre : j + 1]])),
          offhand[idx[j]],
          knee[idx[j]],
          *np.interp(t[j] + np.array([-0.13, -0.065, 0.0]), t, flex[idx]),
          t[j],
        )
      )
  return np.asarray(samples).reshape(-1, len(MOTOR_FEATURES) + 1)


BASE_POSES = ("england2018_12m_16m_coco17.npz", "london2012_09m_15m_coco17.npz")


def motor_profile(folder, player, extra_poses=False):
  rows, test_rows = {"near": [], "far": []}, []
  audit = {}
  files = (
    sorted(folder.glob("*_coco17.npz"))
    if extra_poses
    else [folder / k for k in BASE_POSES]
  )
  for f in files:
    with np.load(f, allow_pickle=False) as data:
      if player not in data:
        continue
      windows = motion_windows(
        data[player], data["times"], "left" if player == "lin_dan" else "right"
      )
      if len(windows) < 8:
        raise ValueError(f"Too few tracked movement windows for {player} in {f}")
      cut = np.quantile(windows[:, -1], 0.8)
      train, test = (
        windows[windows[:, -1] <= cut - 0.21, :-1],
        windows[windows[:, -1] >= cut + 0.21, :-1],
      )
      match_id = str(data["match_id"]) if "match_id" in data else f.stem.split("_")[0]
      end = "near" if str(data["near"]) == player else "far"
      audit[f.stem] = dict(
        pose_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        training_windows=len(train),
        heldout_windows=len(test),
        identified_frames=len(data["times"]),
        match_id=match_id,
        windows=len(windows),
        court_end=end,
      )
    rows[end].append((match_id, train))
    test_rows.append(test)
  if {x["court_end"] for x in audit.values()} != {"near", "far"}:
    raise ValueError("Each player needs verified footage from both camera depths")
  profile = {}
  for phase, above in (("low", False), ("high", True)):
    views = []
    for clips in rows.values():
      per_match = {}
      for match_id, windows in clips:
        per_match.setdefault(match_id, []).append(windows)
      medians = []
      for grouped in per_match.values():
        windows = np.concatenate(grouped)
        group = windows[(windows[:, 0] > -0.12) == above]
        medians.append(np.nanmedian(group if len(group) >= 4 else windows, axis=0))
      views.append(np.nanmean(medians, axis=0))
    vals = np.nanmean(views, axis=0)
    if not np.isfinite(vals).all():
      raise ValueError(f"Incomplete motor features for {player} in {phase}")
    profile[phase] = dict(
      zip(
        MOTOR_FEATURES,
        vals.tolist(),
        strict=True,
      )
    )
  test = np.concatenate(test_rows)
  predicted = np.array(
    [
      [profile["high" if r[0] > -0.12 else "low"][k] for k in MOTOR_FEATURES]
      for r in test
    ]
  )
  errors = np.nanmean(np.abs(predicted - test), axis=0)
  return profile, audit, dict(zip(MOTOR_FEATURES, errors.tolist(), strict=True))


def fit_tagged_motor(path, player):
  if not path.exists():
    return {}, {}
  with np.load(path, allow_pickle=False) as data:
    use = data["players"] == player
    families = data["families"][use]
    samples, times, rallies = (
      data["windows"][use, :-1],
      data["source_times"][use],
      data["rallies"][use],
    )
  result, audit = {}, {}
  for family in sorted(set(families)):
    mask = families == family
    audit[str(family)] = dict(
      windows=int(mask.sum()),
      rally_numbers=rallies[mask].astype(int).tolist(),
      video_seconds=times[mask].round(3).tolist(),
    )
    if len(np.unique(rallies[mask])) < 2:
      continue
    vals = np.nanmedian(samples[mask], axis=0)
    result[str(family)] = dict(
      samples=int(mask.sum()),
      features={
        k: float(v) for k, v in zip(MOTOR_FEATURES, vals, strict=True) if np.isfinite(v)
      },
    )
  return result, audit


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("../athlete_data"))
  parser.add_argument("--output", type=Path, default=Path("../checkpoints/athletes"))
  parser.add_argument(
    "--extra-poses",
    action="store_true",
    help="Fit original and newly identified broadcast clips",
  )
  parser.add_argument(
    "--extra-tactics",
    action="store_true",
    help="Use additional named, shot-level rallies for family statistics",
  )
  parser.add_argument(
    "--tempo",
    action="store_true",
    help="Fit contact-to-contact timing from named rallies",
  )
  args = parser.parse_args()
  args.output.mkdir(exist_ok=True, parents=True)
  matches = {
    name: match_payload((args.data / "source" / (name + ".html")).read_text())
    for name in (*TRAIN_MATCHES, *TEST_MATCHES)
  }
  profiles, heldout, audits = {}, {}, {}
  for player in PLAYERS:
    matches_used = {k: match_counts(matches[k], player) for k in TRAIN_MATCHES}
    counts, pairs, heights = [
      np.sum(x, axis=0) for x in zip(*matches_used.values(), strict=True)
    ]
    heldout[player] = [
      np.sum(x, axis=0)
      for x in zip(
        *(match_counts(matches[k], player) for k in TEST_MATCHES), strict=True
      )
    ]
    motor, audit, motor_mae = motor_profile(args.data, player, args.extra_poses)
    motor["by_family"], tagged_audit = fit_tagged_motor(
      args.data / "england2018_tagged_motor.npz", player
    )
    rhythm_audit = {}
    if args.tempo:
      from supermimic.badminton.rhythm import fit_rhythm

      motor["rhythm"], rhythm_audit = fit_rhythm(args.data, player)
    transitions = pairs.sum(axis=(0, 2, 4))
    censored = sum(censored_family_prior(matches[k], player) for k in TRAIN_MATCHES)
    teacher_counts = counts + censored + 0.5
    extra_pairs, extra_audit = None, {}
    rear_counts, rear_source, static, spatial = None, {}, {}, None
    if args.extra_tactics:
      from supermimic.badminton.additional_tactics import (
        load_additional_tactics,
        load_rear_family_counts,
      )
      from supermimic.badminton.ding_motor import load_static_motor

      rear_counts, rear_source = load_rear_family_counts(args.data, player)
      static = load_static_motor(args.data, player)
      motor["static_by_family"] = static
      spatial = json.loads((args.data / "spatial_policy.json").read_text())["policies"][
        player
      ]
      motor["footwork"] = json.loads((args.data / "footwork_priors.json").read_text())[
        "train"
      ][player]

      families, extra_pairs, extra_audit = load_additional_tactics(args.data, player)
      # Rake the family marginal without assigning fabricated hand or line
      # labels to individual observations from the additional source.
      original_mass = teacher_counts.sum(axis=(0, 2))
      teacher_counts *= ((original_mass + families) / original_mass)[None, :, None]
    profile = PlayerStyle(
      player,
      teacher_counts,
      transitions,
      motor,
      pairs,
      heights,
      extra_family_pairs=extra_pairs,
      rear_counts=rear_counts,
      spatial=spatial,
    )
    profile.student, kl = distill(profile)
    student_file = player + "_policy.npz"
    profile.student.save(args.output / student_file)
    profiles[player] = profile
    audits[player] = dict(
      source_counts={k: int(v[0].sum()) for k, v in matches_used.items()},
      additional_tactics=extra_audit,
      rear_court_source=rear_source,
      stroke_timing=rhythm_audit,
      static_poses_by_family={k: v["samples"] for k, v in static.items()},
      additional_family_strokes=0 if extra_pairs is None else int(families.sum()),
      additional_adjacent_pairs=0 if extra_pairs is None else int(extra_pairs.sum()),
      censored_prior_mass=round(float(censored.sum()), 2),
      training_contextual_pairs=int(pairs.sum()),
      training_heights=int(heights.sum()),
      student_teacher_kl=kl,
      video_windows=audit,
      source_aligned_strokes=tagged_audit,
      heldout_video_descriptor_mae=motor_mae,
    )
    result = dict(
      player=player,
      hand="left" if player == "lin_dan" else "right",
      families=FAMILIES,
      directions=DIRECTIONS,
      counts=profile.counts.tolist(),
      transitions=transitions.tolist(),
      responses=pairs.astype(int).tolist(),
      heights=heights.astype(int).tolist(),
      motor=motor,
      student=student_file,
      **audits[player],
    )
    if extra_pairs is not None:
      result["extra_family_pairs"] = extra_pairs.astype(int).tolist()
      result["rear_counts"] = rear_counts.tolist()
      result["spatial"] = spatial
    (args.output / (player + ".json")).write_text(
      json.dumps(result, separators=(",", ":")) + "\n"
    )
  for player, other in zip(PLAYERS, reversed(PLAYERS), strict=True):
    audits[player]["heldout_matches"] = [
      k for k in TEST_MATCHES if match_counts(matches[k], player)[0].sum()
    ]
    audits[player]["own_model"] = heldout_scores(profiles[player], heldout[player])
    audits[player]["opponents_model"] = heldout_scores(profiles[other], heldout[player])
    probes = {}
    for prev in (
      ("smash", "straight"),
      ("smash", "cross"),
      ("net", "middle"),
      ("lift", "straight"),
    ):
      p = profiles[player].student.probabilities(0, 2, prev)
      probes["/".join(prev)] = {
        f: round(float(q), 5) for f, q in zip(FAMILIES, p.sum(axis=1), strict=True)
      }
    audits[player]["same_input_probes_forehand_below_net_midline"] = probes
  report = args.output / "imitation_validation.json"
  report.write_text(json.dumps(audits, indent=2) + "\n")
  print(json.dumps(audits, indent=2))


if __name__ == "__main__":
  main()
