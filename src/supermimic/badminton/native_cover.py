"""Learn a compact defensive base from historical physical returns."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .native_duel_receive import Reception
from .scene import SIDES


def fit_cover(points_path):
  raw = Path(points_path).read_bytes()
  groups = [[[], []], [[], []]]
  sources = {"contact": 0, "floor": 0}
  points = json.loads(raw)["points"]
  for point in points:
    for decision, cover in zip(
      point["decisions"], point["cover_decisions"], strict=True
    ):
      hitter, defender = decision["side"], cover["side"]
      stroke = next(
        (s for s in point["strokes"] if s["time"] > decision["time_s"]), None
      )
      if not stroke or stroke["side"] != SIDES[hitter] or hitter == defender:
        continue
      sample = stroke.get("next_contact_xyz")
      src = "contact"
      if (
        sample is None
        and stroke is point["strokes"][-1]
        and point["outcome"]["reason"] == "landed_in"
      ):
        sample = point["terminal_shuttle_xyz"]
        src = "floor"
      if sample is None:
        continue
      x, y = sample[:2]
      if not 0 < (2 * defender - 1) * x <= 6.7 or abs(y) > 2.59:
        continue
      wing = int(decision["incoming_intercept"][1] >= 0.0)
      groups[defender][wing].append([x, y])
      sources[src] += 1
  if any(not wing for side in groups for wing in side):
    raise ValueError("An observed return direction has no physical examples")
  return dict(
    median_world_xy=[
      [np.median(wing, axis=0).tolist() for wing in side] for side in groups
    ],
    counts=[[len(wing) for wing in side] for side in groups],
    samples=sources,
    source_sha256=hashlib.sha256(raw).hexdigest(),
    source_seeds=[p["seed"] for p in points],
  )


class CoverageReception(Reception):
  def __init__(self, *args, cover, **kwargs):
    super().__init__(*args, **kwargs)
    self.medians = np.asarray(cover["median_world_xy"], dtype=float)
    if self.medians.shape != (2, 2, 2) or not np.isfinite(self.medians).all():
      raise ValueError(
        "Coverage checkpoint must contain four finite world-space positions"
      )

  def choose(self, planner, data, side):
    super().choose(planner, data, side)
    defender = 1 - side
    if not planner.covers or planner.covers[-1]["side"] != defender:
      return
    court = planner.court
    # Freeze the visible receiving direction at turn start, before the return.
    # The originally drawn cover action supplies the other part of the target.
    observed = planner.turns[-1]["incoming_intercept"]
    center = self.medians[defender, int(observed[1] >= 0.0)]
    base = center - planner._pelvis_offset(defender)
    original = court.goals[defender].copy()
    shift = 0.8 * (base - original)
    shift *= min(1.0, 0.90 / max(np.linalg.norm(shift), 1e-12))
    court.goals[defender] = original + shift
    planner.covers[-1].update(
      original_cover_xy=original.tolist(),
      observed_receive_xyz=list(observed),
      fitted_shuttle_xy=center.tolist(),
      target_xy=court.goals[defender].tolist(),
    )
