"""Predict a player's stroke and the opponent's subsequent receiving position."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from supermimic.badminton.additional_tactics import (
  ARCHIVE,
  ATHLETES,
  MATCHES,
  REPOSITORY,
  SHOT_TYPES,
)
from supermimic.badminton.athletes import FAMILIES
from supermimic.badminton.ding_motor import ENCODED_SHOTS

LEVELS = np.linspace(0.05, 0.95, 10)
MATCH_ROSTER = {1: ("LIN D.", "LEE C.W."), **MATCHES}
NAME_TO_PLAYER = {v: k for k, v in ATHLETES.items()}
PRIOR_WEIGHT = 5.0
BANDWIDTH = 0.27


def read_rows(data_dir):
  records = []
  with ZipFile(Path(data_dir) / "source" / ARCHIVE) as source:
    members = set(source.namelist())
    for match, names in MATCH_ROSTER.items():
      prefix = f"stroke{match}/"
      for path in sorted(
        p for p in members if p.startswith(prefix) and p.endswith(".csv")
      ):
        rally = Path(path).stem
        features = f"S{match}/{rally}.csv"
        if features not in members:
          continue
        with source.open(path) as raw:
          events = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))
        with source.open(features) as raw:
          rows = np.loadtxt(raw, delimiter=",", ndmin=2)
        if rows.shape != (len(events), 88):
          raise ValueError(f"Rally structure mismatch in {features}")
        offsets = rows[:, 0] / 25 - np.array([float(e["Start time"]) for e in events])
        synced = np.abs(offsets - np.median(offsets)) <= 2 / 25 + 1e-6
        # Position columns are the midpoint of the ankles in normalised image XY.
        far, near = rows[:, 3:5], rows[:, 39:41]
        valid = (
          synced
          & (far[:, 1] < near[:, 1])
          & (np.minimum(far, near).min(axis=1) >= 0)
          & (np.maximum(far, near).max(axis=1) <= 1)
        )
        for i, (e, r) in enumerate(zip(events, rows, strict=True)):
          who = e["Player name"]
          side = e["Player"]
          shot = e["Stroke Type"]
          if (
            who not in names
            or side not in ("F", "B")
            or e["Row"] != "Hit"
            or int(e["Instance number"]) != i + 1
            or not np.array_equal(r[75:85], np.eye(10)[ENCODED_SHOTS.index(shot)])
            or list(r[85:87]) != ([0, 1] if side == "F" else [1, 0])
            or (
              i
              and (
                who == events[i - 1]["Player name"] or side == events[i - 1]["Player"]
              )
            )
          ):
            raise ValueError(f"Annotation mismatch {path} row {i + 1}")
          if who not in NAME_TO_PLAYER or shot not in SHOT_TYPES or not valid[i]:
            continue
          own, opp = (near, far) if side == "F" else (far, near)
          receiver = opp[i + 1].tolist() if i + 1 < len(rows) and valid[i + 1] else None
          records.append(
            dict(
              player=NAME_TO_PLAYER[who],
              match=match,
              rally=rally,
              row=i + 1,
              frame=int(r[0]),
              hitter_near=side == "F",
              family=SHOT_TYPES[shot],
              previous=SHOT_TYPES.get(events[i - 1]["Stroke Type"]) if i else None,
              own_image_xy=own[i].tolist(),
              opponent_image_xy=opp[i].tolist(),
              next_receiver_image_xy=receiver,
            )
          )
  return records


def oriented(image_xy, near):
  return np.asarray(image_xy) * (1 if near else -1)


def observation_knots(rows):
  values = {True: [], False: []}
  for r in rows:
    near = r["hitter_near"]
    values[near].append(oriented(r["own_image_xy"], near))
    values[not near].append(oriented(r["opponent_image_xy"], not near))
  return {near: np.quantile(x, LEVELS, axis=0) for near, x in values.items()}


def rank_position(xy, knots):
  return [np.interp(xy[i], knots[:, i], LEVELS, left=0, right=1) for i in range(2)]


def encode(r, knots):
  near = r["hitter_near"]
  own = rank_position(oriented(r["own_image_xy"], near), knots[near])
  opp = rank_position(oriented(r["opponent_image_xy"], not near), knots[not near])
  next_xy = r["next_receiver_image_xy"]
  zone = None
  if next_xy is not None:
    ranks = np.asarray(rank_position(oriented(next_xy, not near), knots[not near]))
    lane, depth = np.minimum((ranks * 3).astype(int), 2)
    zone = int(3 * lane + depth)
  return own + opp, zone


class SpatialPolicy:
  """A smoothed conditional distribution fitted to verified named hit events."""

  def __init__(self, state):
    if (
      state.get("version", 1) != 1
      or tuple(state.get("family_order", FAMILIES)) != FAMILIES
    ):
      raise ValueError("Unsupported spatial policy configuration")
    self.bandwidth = float(state.get("bandwidth", BANDWIDTH))
    self.prior_weight = float(state.get("prior_weight", PRIOR_WEIGHT))
    self.xy = np.asarray(state["ranks"], dtype=float)
    self.family = np.array(state["family_indices"])
    self.receiver = np.array(state["receiver_indices"])
    self.previous = np.array(state["previous_indices"])
    self.court_knots = np.asarray(state["court_knots_xy_m"])
    n = len(self.family)
    if (
      not n
      or self.xy.shape != (n, 4)
      or self.receiver.shape != (n,)
      or self.previous.shape != (n,)
      or self.court_knots.shape != (len(LEVELS), 2)
      or np.any(np.diff(self.court_knots, axis=0) <= 0)
      or not np.isfinite(self.xy).all()
      or not np.isfinite(self.court_knots).all()
      or not np.all((self.family >= 0) & (self.family < 7))
      or not np.all((self.receiver >= -1) & (self.receiver < 9))
      or self.bandwidth <= 0
      or self.prior_weight <= 0
    ):
      raise ValueError("Invalid dimensions or values in spatial policy")
    self.family_prior = (np.bincount(self.family, minlength=7) + 1) / (
      len(self.family) + 7
    )
    valid = self.receiver >= 0
    counts = np.bincount(
      9 * self.family[valid] + self.receiver[valid], minlength=63
    ).reshape(7, 9)
    global_prior = (counts.sum(axis=0) + 0.5) / (counts.sum() + 4.5)
    self.region_prior = (counts + 3 * global_prior) / (
      counts.sum(axis=1, keepdims=True) + 3
    )

  @classmethod
  def load(cls, path, player=None):
    payload = json.loads(Path(path).read_text())
    return cls(payload if player is None else payload["policies"][player])

  def _predict(self, xy, previous, spatial=True):
    context = np.ones(len(self.family))
    if spatial:
      context *= np.exp(-0.5 * ((self.xy - xy) ** 2).sum(axis=1) / self.bandwidth**2)
    if previous in FAMILIES:
      context *= np.where(self.previous == FAMILIES.index(previous), 1.0, 0.40)
    f = (
      np.bincount(self.family, weights=context, minlength=7)
      + self.prior_weight * self.family_prior
    )
    valid = self.receiver >= 0
    joint = np.bincount(
      9 * self.family[valid] + self.receiver[valid],
      weights=context[valid],
      minlength=63,
    ).reshape(7, 9)
    z = joint + self.prior_weight * self.region_prior
    return f / f.sum(), (z / z.sum(axis=1, keepdims=True)).reshape(7, 3, 3)

  def probabilities(self, own_xy_m, opponent_xy_m, previous=None):
    """Inputs use each actor's own rightward lateral x and depth from the net y."""
    xy = rank_position(own_xy_m, self.court_knots) + rank_position(
      opponent_xy_m, self.court_knots
    )
    return self._predict(xy, previous)

  def receiver_xy_m(self, lane, depth):
    """Return a representative receiving stance in the opponent's own court coordinates."""
    return np.array(
      [
        np.interp((k + 0.5) / 3, LEVELS, self.court_knots[:, i])
        for i, k in enumerate((lane, depth))
      ]
    )


def fit_state(rows, knots, court):
  xy, z = zip(*(encode(r, knots) for r in rows), strict=True)
  return dict(
    version=1,
    family_order=list(FAMILIES),
    bandwidth=BANDWIDTH,
    prior_weight=PRIOR_WEIGHT,
    ranks=xy,
    family_indices=[FAMILIES.index(r["family"]) for r in rows],
    previous_indices=[
      FAMILIES.index(r["previous"]) if r["previous"] in FAMILIES else -1 for r in rows
    ],
    receiver_indices=[-1 if k is None else k for k in z],
    court_knots_xy_m=np.asarray(court).tolist(),
  )


def score(train, test, court):
  knots = observation_knots(train)
  model = SpatialPolicy(fit_state(train, knots, court))
  out = {}
  for enabled, key in [
    (True, "position_conditioned"),
    (False, "same_head_without_positions"),
  ]:
    family = []
    zone = []
    right = []
    zone_right = []
    for r in test:
      xy, z = encode(r, knots)
      fp, rp = model._predict(xy, r["previous"], enabled)
      f = FAMILIES.index(r["family"])
      family.append(-np.log(fp[f]))
      right.append(int(f == np.argmax(fp)))
      if z is not None:
        p = rp[f].ravel()
        zone.append(-np.log(p[z]))
        zone_right.append(int(z == np.argmax(p)))
    out[key] = dict(
      family_n=len(family),
      family_nll_sum=float(sum(family)),
      family_correct=sum(right),
      response_zone_n=len(zone),
      response_zone_nll_sum=float(sum(zone)),
      response_zone_correct=sum(zone_right),
    )
  return out


def metrics(folds):
  out = {}
  for key in folds[0]:
    sums = {k: sum(f[key][k] for f in folds) for k in folds[0][key]}
    for label in ("family", "response_zone"):
      n = sums[label + "_n"]
      if n:
        sums[label + "_nll"] = sums.pop(label + "_nll_sum") / n
        sums[label + "_accuracy"] = sums.pop(label + "_correct") / n
    out[key] = sums
  return out


def train(data_dir):
  root = Path(data_dir)
  source = read_rows(root)
  footwork = json.loads((root / "footwork_priors.json").read_text())["train"]
  # Use equal-weight training-athlete percentile curves to map metric positions.
  # This is a rank transfer between broadcasts, not a camera reconstruction.
  court = np.mean([v["position_quantiles_xy_m"] for v in footwork.values()], axis=0)
  report = dict(
    source=REPOSITORY,
    families=list(FAMILIES),
    region_axes=["receiver_left_middle_right", "receiver_front_middle_back"],
    position_coordinates="Both players' own facing-net rightward lateral x and distance from net y. Source X and Y are ranked after image-axis reversal in the far end, with separate training reference distributions for camera ends. Real-court metric ranks use a pooled, equal-athlete reference from the training broadcasts.",
    target="The receiver's ankle midpoint at the following verified hit. Terminal and unsynchronised responses carry no receiver label. This is a coarse relative stance proxy, without a measured shuttle landing or racket contact XY.",
    evaluation="S1 is excluded from fitting and rank calibration here; the main separate GGAB shot model saw this match. Cross-validation below is match-level for Lin and rally-level for Lee because only S8 has paired Lee training data.",
    policies={},
    validation={},
  )
  for p in ATHLETES:
    trainrows = [r for r in source if r["player"] == p and r["match"] != 1]
    test = [r for r in source if r["player"] == p and r["match"] == 1]
    groups = sorted({r["match"] if p == "lin_dan" else r["rally"] for r in trainrows})
    folds = []
    for g in groups:
      inside = [
        r for r in trainrows if (r["match"] if p == "lin_dan" else r["rally"]) != g
      ]
      outside = [
        r for r in trainrows if (r["match"] if p == "lin_dan" else r["rally"]) == g
      ]
      folds.append(score(inside, outside, court))
    state = fit_state(trainrows, observation_knots(trainrows), court)
    state["by_match"] = {
      str(m): sum(r["match"] == m for r in trainrows)
      for m in sorted({r["match"] for r in trainrows})
    }
    report["policies"][p] = state
    report["validation"][p] = dict(
      train_hits=len(trainrows),
      train_receiver_labels=sum(k >= 0 for k in state["receiver_indices"]),
      train_group_cv=metrics(folds),
      s1_heldout=metrics([score(trainrows, test, court)]),
    )
  evaluation = {k: v for k, v in report.items() if k != "policies"}
  outputs = {
    "spatial_evaluation.json": evaluation,
    "spatial_policy.json": {"policies": report["policies"]},
  }
  for filename, content in outputs.items():
    out = root / filename
    tmp = out.with_suffix(".partial.json")
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
  out = root / "spatial_stroke_rows.jsonl"
  tmp = out.with_suffix(".partial.jsonl")
  with tmp.open("w") as f:
    for r in source:
      f.write(json.dumps(r, allow_nan=False) + "\n")
  tmp.replace(out)
  return report


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("../athlete_data"))
  print(json.dumps(train(parser.parse_args().data)["validation"], indent=2))
