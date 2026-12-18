"""Player-specific shot and preparation policies fitted to broadcast observations."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FAMILIES = ("lift", "smash", "net", "block", "clear", "drop", "drive")
DIRECTIONS = ("straight", "middle", "cross")
CONTACTS = ("fh", "bh", "ath")
# Cooperative envelope for this pair of standing G1s. The columns are the
# intended net clearance height, speed at the receiving plane and contact height.
SHOT_TARGETS = np.array(
  [
    [2.12, 3.15, 1.30],
    [1.77, 4.17, 1.25],
    [1.84, 3.58, 1.26],
    [1.91, 3.53, 1.265],
    [2.065, 3.27, 1.29],
    [1.87, 3.49, 1.255],
    [1.80, 4.06, 1.265],
  ]
)


@dataclass(frozen=True)
class ShotIntent:
  family: str
  direction: str
  crossing_height: float
  receive_speed: float
  receive_height: float
  lateral_offset: float
  backswing: float
  elbow_bias: float
  shoulder_bias: float
  speed_gain: float
  offhand_pitch: float = 0.0
  knee_bias: float = 0.0
  elbow_phase: tuple[float, float, float] = (0.0, 0.0, 0.0)


HEIGHTS = ("above_tape", "above_net_midline", "below_net_midline", "below_net")
HISTORY = (None,) + tuple((f, d) for f in FAMILIES for d in DIRECTIONS)


def classify_contact(lateral, height):
  return 0 if lateral < 0.04 else (2 if height > 1.48 else 1)


def classify_height(height):
  # Map the broadcaster's ordinal contact bins to the smaller upright G1.
  return int(np.searchsorted([-1.48, -1.32, -1.18], -height))


def normalized(weights):
  return weights / weights.sum()


@dataclass
class TacticalStudent:
  embedding: np.ndarray
  decoder: np.ndarray
  bias: np.ndarray

  def probabilities(self, contact, height, previous):
    state = self.embedding[contact, height, HISTORY.index(previous)]
    logits = state @ self.decoder + self.bias
    return normalized(np.exp(logits - logits.max())).reshape(
      len(FAMILIES), len(DIRECTIONS)
    )

  def save(self, path):
    np.savez_compressed(
      path, embedding=self.embedding, decoder=self.decoder, bias=self.bias
    )


@dataclass
class PlayerStyle:
  name: str
  counts: np.ndarray
  transitions: np.ndarray
  motor: dict
  responses: np.ndarray | None = None
  heights: np.ndarray | None = None
  student: TacticalStudent | None = None
  extra_family_pairs: np.ndarray | None = None
  rear_counts: np.ndarray | None = None
  spatial: dict | None = None

  @classmethod
  def load(cls, path):
    path = Path(path)
    data = json.loads(path.read_text())
    student = None
    if "student" in data:
      with np.load(path.parent / data["student"], allow_pickle=False) as weights:
        student = TacticalStudent(**dict(weights))
    return cls(
      data["player"],
      np.asarray(data["counts"]),
      np.asarray(data["transitions"]),
      data["motor"],
      np.asarray(data["responses"]) if "responses" in data else None,
      np.asarray(data["heights"]) if "heights" in data else None,
      student,
      np.asarray(data["extra_family_pairs"]) if "extra_family_pairs" in data else None,
      np.asarray(data["rear_counts"]) if "rear_counts" in data else None,
      data.get("spatial"),
    )

  def probabilities(self, contact, previous=None, height=None):
    # Marginal labels cover the whole match. Heights and adjacent strokes are
    # only annotated for subsets, so they update an explicitly smoothed prior.
    weights = normalized(self.counts[contact].copy())
    if height is not None and self.heights is not None:
      totals = self.heights.sum(axis=0)
      hprior = (self.heights.sum(axis=1) + 1) / (totals.sum() + len(HEIGHTS))
      likelihood = (self.heights[height] + 12 * hprior[height]) / (totals + 12)
      weights = normalized(weights * (likelihood / hprior[height])[:, None])
    if previous in HISTORY[1:] and self.extra_family_pairs is not None:
      # These external rallies identify the two successive shot types but
      # carry no receiving-hand or directional label. Update only family odds.
      pairs = self.extra_family_pairs
      background = normalized(pairs.sum(axis=0) + 1.0)
      row = pairs[FAMILIES.index(previous[0])]
      given_previous = normalized(row + 24 * background)
      weights = normalized(weights * (given_previous / background)[:, None])
    if isinstance(previous, str) and previous in FAMILIES:
      row = self.transitions[FAMILIES.index(previous)]
      if row.sum():
        weights = normalized(
          weights * (0.85 + 0.15 * len(row) * normalized(row))[:, None]
        )
    if previous in HISTORY[1:] and self.responses is not None:
      f = FAMILIES.index(previous[0])
      d = DIRECTIONS.index(previous[1])
      pairs = self.responses[:, f]
      broad = pairs.sum(axis=(0, 1))
      # The source publishes its most common motifs; limit the influence of
      # this selected subset when generalising to an unobserved incoming ball.
      if broad.sum():
        weights = normalized(weights + min(0.34, broad.sum() / 55) * normalized(broad))
      row = pairs[contact, d]
      weights = normalized(10 * weights + np.minimum(row, 32))
    return weights

  def action_probabilities(self, contact, h, previous, rear_court=False):
    prob = (
      self.student.probabilities(contact, h, previous)
      if self.student
      else self.probabilities(contact, previous, h)
    )
    if rear_court and self.rear_counts is not None:
      # The paper sampled just these rear-court shot families. Its conditional
      # distribution is identifiable, their prevalence among ALL shots is not.
      ids = [FAMILIES.index(k) for k in ("clear", "smash", "drop")]
      local = prob[ids].sum(axis=1)
      posterior = normalized(self.rear_counts[contact] + 12 * normalized(local))
      prob = prob.copy()
      prob[ids] *= (posterior * local.sum() / local)[:, None]
    return prob

  def decide(
    self,
    lateral,
    height,
    forward_speed,
    previous,
    rng,
    rear_court=False,
    family_weights=None,
  ):
    contact, h = classify_contact(lateral, height), classify_height(height)
    prob = self.action_probabilities(contact, h, previous, rear_court)
    if family_weights is not None:
      prob = normalized(prob * np.asarray(family_weights)[:, None])
    which = rng.choice(prob.size, p=prob.ravel())
    family, direction = np.unravel_index(which, prob.shape)
    return self.realize(family, direction, height, forward_speed)

  def realize(self, family, direction, height, forward_speed):
    """Map a selected shot and direction to this player's fitted motor features."""
    net, speed, z = SHOT_TARGETS[family]
    pose = self.motor["high" if height > 1.28 else "low"]
    tagged = self.motor.get("by_family", {}).get(FAMILIES[family])
    if tagged:
      n = tagged["samples"]
      mix = n / (n + 5)
      pose = {
        k: (1 - mix) * value + mix * tagged["features"].get(k, value)
        for k, value in pose.items()
      }
    static = self.motor.get("static_by_family", {}).get(FAMILIES[family])
    if static:
      pose = pose.copy()
      for key, value in static["features"].items():
        n = static["feature_samples"][key]
        pose[key] = (16 * pose[key] + n * value) / (16 + n)
    backswing = 0.175 + 0.062 * np.tanh((pose["travel"] - 0.38) / 0.42)
    elbow = float(np.clip(0.20 * (pose["elbow_flexion"] - 0.90), -0.15, 0.18))
    shoulder = float(np.clip(-0.12 * (pose["wrist_height"] + 0.15), -0.14, 0.14))
    speed_gain = 1 + 0.055 * np.tanh((pose["peak_speed"] - 3.5) / 2.0)
    # Both policies use the same feasibility mapping and only control motors.
    return ShotIntent(
      FAMILIES[family],
      DIRECTIONS[direction],
      float(net),
      float(speed),
      float(z),
      (-0.055, 0.0, 0.055)[direction],
      float(backswing),
      elbow,
      shoulder,
      float(speed_gain * np.clip(1 - 0.008 * (forward_speed - 3.8), 0.97, 1.03)),
      float(np.clip(-0.15 * (pose.get("offhand_height", -0.45) + 0.45), -0.12, 0.12)),
      float(np.clip(0.12 * (pose.get("knee_flexion", 0.45) - 0.45), -0.035, 0.045)),
      tuple(
        float(
          np.clip(0.25 * (pose.get(key, 0) - pose.get("elbow_peak", 0)), -0.16, 0.16)
        )
        for key in ("elbow_early", "elbow_mid", "elbow_peak")
      ),
    )
