"""Bilateral motor-driven squat jump for an upright, floating-base G1."""

import numpy as np

from .scene import SIDES


class JumpPrimitive:
  """Controls six sagittal leg motors. The caller retains every other motor.

  Trigger from settled double support with the CooperativeCourt position gains.
  Both near/left-hand and far/right-hand robots use identical leg targets.
  """

  duration = 1.21
  nominal_contact_time = 0.65

  def __init__(self, court, side):
    self.model = model = court.model
    self.side = side = SIDES[side] if isinstance(side, int) else side
    self.legs = np.array(
      [
        [
          model.actuator(f"{side}/{leg}_{joint}_joint").id
          for joint in ("hip_pitch", "knee", "ankle_pitch")
        ]
        for leg in ("left", "right")
      ]
    )
    self.ready = court.ready[self.legs].copy()
    self.feet = np.array(
      [
        [model.geom(f"{side}/{leg}_foot{i}_collision").id for i in range(1, 8)]
        for leg in ("left", "right")
      ]
    )
    self.floor = model.geom("floor").id
    self.pelvis = model.body(f"{side}/pelvis").id
    self.times = np.array([0, 0.34, 0.40, 0.4757, 0.4947, 0.5747, 0.90, self.duration])
    self.knee_targets = np.array([0, 0.6509, 0.6509, -0.4578, -0.4578, 0.53, 0.53, 0])
    self.ratios = np.array([-0.6576, 1, -0.2876])

  def apply(self, data, base_ctrl, elapsed):
    """Return a motor command at elapsed seconds after the requested takeoff sequence."""
    return self.controls(base_ctrl, elapsed)

  def controls(self, base_ctrl, elapsed):
    """Also accept a time vector to project the jump in a native MuJoCo rollout."""
    t = np.asarray(elapsed)
    ctrl = np.broadcast_to(base_ctrl, t.shape + (self.model.nu,)).copy()
    tick = np.floor(t / 0.005 + 1e-8) * 0.005
    delta = np.interp(tick, self.times, self.knee_targets)
    targets = self.ready + delta[..., None, None] * self.ratios
    # Preserve the caller's posture outside the movement interval.
    ctrl[..., self.legs] = np.where(
      ((t >= 0) & (t <= self.duration))[..., None, None], targets, ctrl[..., self.legs]
    )
    return ctrl

  def feet_on_floor(self, data):
    """Report left/right collision pairs against the floor, including toe contact."""
    pairs = data.contact.geom
    other = np.concatenate(
      (pairs[pairs[:, 0] == self.floor, 1], pairs[pairs[:, 1] == self.floor, 0])
    )
    return np.isin(self.feet, other).any(axis=1)

  def sole_clearance(self, data):
    """Lowest actual capsule point per foot in world z, metres above the floor."""
    feet, model = self.feet, self.model
    return (
      data.geom_xpos[feet, 2]
      - model.geom_size[feet, 0]
      - model.geom_size[feet, 1] * np.abs(data.geom_xmat[feet, 8])
    ).min(axis=1)
