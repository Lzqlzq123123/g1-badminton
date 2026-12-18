"""Learned lower-body correction for the native G1 moving jump and landing."""

import json
from pathlib import Path

import numpy as np


def _ramp(seconds, start, end):
  u = np.clip((seconds - start) / (end - start), 0.0, 1.0)
  return u * u * (3.0 - 2.0 * u)


def leg_residuals(seconds, coefficients):
  """Joint-angle residual in radians on top of an actual free-base G1 jump."""
  t = np.atleast_1d(seconds)
  phase = np.stack(
    (
      _ramp(t, 0.02, 0.19) * (1.0 - _ramp(t, 0.40, 0.51)),
      _ramp(t, 0.32, 0.425) * (1.0 - _ramp(t, 0.50, 0.65)),
      _ramp(t, 0.51, 0.69) * (1.0 - _ramp(t, 0.94, 1.10)),
    )
  )
  values = phase.T @ np.asarray(coefficients).reshape(3, 5)
  legs = np.zeros((len(t), 12))
  for j in (0, 6):
    legs[:, [j, j + 1, j + 3, j + 4, j + 5]] = values
  return legs


class MovingJumpSkill:
  """Load the touchdown residual trained on an actual moving launch."""

  def __init__(self, coefficients, dt):
    if not (0 < dt <= 0.02):
      raise ValueError(
        "The jump skill expects a positive native control tick up to 20 ms"
      )
    c = np.asarray(coefficients)
    if c.size != 15 or not np.isfinite(c).all():
      raise ValueError("Expected 15 finite leg feedback coefficients")
    self.dt = dt
    self.targets = leg_residuals(np.arange(0, 1.101, dt), c)

  @classmethod
  def load(cls, path, dt):
    spec = json.loads(Path(path).read_text())
    if (
      spec.get("version") != 1
      or spec.get("policy") != "three_phase_mujoco_G1_leg_residual"
    ):
      raise ValueError("Unknown G1 jump correction checkpoint")
    return cls(spec["coefficients"], dt)

  def apply(self, actuators, command, elapsed):
    """Apply once after composing the normal jump targets; never modify root state."""
    i = round(elapsed / self.dt)
    if 0 <= i < len(self.targets):
      command[actuators[:12]] += self.targets[i]


class MovingJumpLibrary:
  """Retrieve native rollout residuals for the G1's measured takeoff state."""

  def __init__(self, checkpoint):
    saved = json.loads(Path(checkpoint).read_text())
    if saved.get("version") != 1 or saved.get("policy") != "G1_moving_jump_library":
      raise ValueError("Unknown moving jump library")
    self.rows = saved["rows"]
    self.scale = np.asarray(saved["scale"], dtype=float)
    self.anchor = np.asarray(saved["earlier_weights"], dtype=float)
    self.features = np.asarray([r["state"] for r in self.rows])
    if (
      self.features.ndim != 2
      or self.features.shape[1:] != self.scale.shape
      or np.any(self.scale <= 0)
    ):
      raise ValueError("Malformed jump library feature dimensions")

  @staticmethod
  def observation(court, data, side):
    w = court.walkers[side]
    rot = data.xmat[w.pelvis].reshape(3, 3)
    jump = court.jump_planners[side].jump
    feet = np.array([data.geom_xpos[g, :2].mean(0) for g in jump.feet])
    return np.r_[
      rot[2, :2],
      data.qvel[w.angular - 3 : w.angular - 1] @ rot[:2, :2],
      data.qvel[w.angular : w.angular + 3],
      (data.subtree_com[w.pelvis, :2] - feet.mean(0)) @ rot[:2, :2],
      jump.feet_on_floor(data),
      data.qpos[w.q[[0, 3, 6, 9]]],
    ]

  def candidates(self, observation, side, count=6):
    if count < 1:
      raise ValueError("At least one jump candidate is required")
    state = np.asarray(observation)
    if state.shape != self.scale.shape or not np.isfinite(state).all():
      raise ValueError("Expected one finite takeoff state")
    distances = np.mean(((self.features - state) / self.scale) ** 2, axis=1)
    ranked = np.argsort(distances)
    chosen = [("neutral", np.zeros(15))]
    if count == 1:
      return chosen
    anchor = ("original_moving_launch", self.anchor)
    if count == 2:
      return [*chosen, anchor]
    for i in ranked:
      row = self.rows[i]
      if row["side"] == side and row["late_upright"] and row["airborne"]:
        chosen.append((f"seed_{row['seed']}", np.asarray(row["coefficients"])))
        if len(chosen) >= count - 1:
          break
    if len(chosen) == 1:
      for i in ranked:
        row = self.rows[i]
        if row["side"] == side:
          chosen.append((f"seed_{row['seed']}", np.asarray(row["coefficients"])))
          break
    chosen.append(anchor)
    return chosen
