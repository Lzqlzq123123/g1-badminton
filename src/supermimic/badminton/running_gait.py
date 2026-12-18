"""Feedback adjustments for forward running over the G1 walking policy."""

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


@dataclass(frozen=True)
class RunningGait:
  velocity_gain: float
  height_offset: float
  torso_pitch: float
  swing_flexion: float
  stance_extension: float
  toe_off: float
  stance_velocity_feedback: float = 0.0

  @classmethod
  def load(cls, path):
    return cls(**json.loads(Path(path).read_text())["weights"])

  def activation(self, command, upright):
    return float(
      np.clip((command[0] - 0.65) / 0.65, 0, 1) * np.clip((upright - 0.84) / 0.13, 0, 1)
    )

  def apply_targets(self, targets, gate, walker, data):
    # The leg that is flexing leads the swing. A grounded trailing leg can
    # extend and push through the ankle. No phase clock or free-root force.
    knees = data.qpos[walker.q[[3, 9]]]
    rate = data.qvel[walker.dq[[3, 9]]]
    lead = knees + 0.055 * rate
    swing = np.tanh(3.0 * (lead - lead[::-1]))
    support = np.clip(1 - walker.sole_clearance(data) / 0.025, 0, 1)
    push = np.maximum(-swing, 0) * support
    bend = gate * (
      self.swing_flexion * np.maximum(swing, 0) - self.stance_extension * push
    )
    legs = targets[:12].reshape(2, 6)
    legs[:, 3] += bend
    legs[:, 0] -= 0.53 * bend
    legs[:, 4] -= 0.47 * bend + gate * self.toe_off * push
    if self.stance_velocity_feedback:
      self.brake_soles(legs, gate, walker, data)
    np.clip(targets, *walker.model.actuator_ctrlrange[walker.actuators].T, out=targets)

  def brake_soles(self, legs, gate, walker, data):
    # Match the near-ground material velocity to the court through ordinary
    # joint position commands, including the forward velocity of the base.
    m = walker.model
    jac = np.empty((3, m.nv))
    for i, ids in enumerate(walker.foot_capsules):
      axis = data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
      ends = (
        data.geom_xpos[ids]
        - axis * (np.sign(axis[:, 2]) * m.geom_size[ids, 1])[:, None]
      )
      ends[:, 2] -= m.geom_size[ids, 0]
      j = int(ends[:, 2].argmin())
      weight = np.clip((0.045 - ends[j, 2]) / 0.045, 0, 1)
      if weight == 0:
        continue
      mujoco.mj_jac(m, data, jac, None, ends[j], int(m.geom_bodyid[ids[j]]))
      leg_jac = jac[:2, walker.dq[i * 6 : i * 6 + 6]]
      vxy = jac[:2] @ data.qvel
      correction = leg_jac.T @ np.linalg.solve(
        leg_jac @ leg_jac.T + 0.025 * np.eye(2), vxy
      )
      legs[i] -= (
        gate * weight * np.clip(self.stance_velocity_feedback * correction, -0.14, 0.14)
      )
