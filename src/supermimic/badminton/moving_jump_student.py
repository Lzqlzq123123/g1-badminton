"""A 30 Hz proprioceptive student for free-base G1 takeoff and landing."""

from pathlib import Path

import numpy as np

from .moving_jump_skill import _ramp


def jump_features(pose, last_pose, clearance, start, time, elapsed):
  """Takeoff context and backward differences; no reference or future positions."""
  pose = np.asarray(pose)
  w, x, y, z = np.moveaxis(pose[..., 3:7], -1, 0)
  up = np.stack(
    (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1
  )
  vx, vy, vz = np.moveaxis((pose[..., :3] - last_pose[..., :3]) / elapsed, -1, 0)
  local_v = np.stack(
    (
      vx * (1 - 2 * (y * y + z * z)) + vy * 2 * (x * y + w * z),
      vx * 2 * (x * y - w * z) + vy * (1 - 2 * (x * x + z * z)),
      vz,
    ),
    axis=-1,
  )
  ph = np.stack(
    (
      time,
      _ramp(time, 0.02, 0.19) * (1 - _ramp(time, 0.40, 0.51)),
      _ramp(time, 0.32, 0.425) * (1 - _ramp(time, 0.50, 0.65)),
      _ramp(time, 0.51, 0.69) * (1 - _ramp(time, 0.94, 1.10)),
    ),
    axis=-1,
  )
  return np.concatenate(
    (
      start,
      ph,
      pose[..., 2:3],
      up,
      local_v,
      pose[..., 7:19],
      np.clip((pose[..., 7:19] - last_pose[..., 7:19]) / elapsed, -12.0, 12.0) * 0.1,
      np.clip(clearance, -0.02, 0.35),
    ),
    axis=-1,
  )


class MovingJumpStudent:
  """Compute lower-body five-joint residuals from current measured motion."""

  def __init__(self, checkpoint):
    with np.load(Path(checkpoint)) as z:
      self.mean = z["xmean"].copy()
      self.std = z["xstd"].copy()
      self.layers = [(z[f"w{k}"].copy(), z[f"b{k}"].copy()) for k in range(3)]
      self.output_scale = z["scale"].copy()
    t = np.arange(2201) * 0.0005
    self.phases = np.stack((
      _ramp(t, 0.02, 0.19) * (1 - _ramp(t, 0.40, 0.51)),
      _ramp(t, 0.32, 0.425) * (1 - _ramp(t, 0.50, 0.65)),
      _ramp(t, 0.51, 0.69) * (1 - _ramp(t, 0.94, 1.10)),
    ), axis=-1)
    self.residual_joints = np.array((0, 1, 3, 4, 5, 6, 7, 9, 10, 11))
    self.last_ready = False

  def reset(self, launch_observation):
    self.start = np.asarray(launch_observation).copy()
    self.next_time = 0.0
    self.last_ready = False
    self.last_time = 0.0

  def step(self, court, data, side, time, cmd):
    if time < 0 or time >= 1.10:
      return
    w = court.walkers[side]
    if time + 1e-8 >= self.next_time:
      floating = int(
        court.model.joint(("near", "far")[side] + "/floating_base_joint").qposadr[0]
      )
      pose = np.r_[data.qpos[floating : floating + 7], data.qpos[w.q]]
      old = self.last_pose if self.last_ready else pose
      dt = max(0.001, time - self.last_time) if self.last_ready else 1 / 30
      c = court.jump_planners[side].jump.sole_clearance(data)
      obs = jump_features(pose, old, c, self.start, np.asarray(time), dt)
      h = np.clip((obs - self.mean) / self.std, -5.0, 5.0)
      for matrix, bias in self.layers[:-1]:
        h = np.tanh(h @ matrix.T + bias)
      matrix, bias = self.layers[-1]
      self.parameters = np.tanh(h @ matrix.T + bias) * self.output_scale
      self.last_pose = pose
      self.last_time = time
      self.next_time += 1 / 30
      self.last_ready = True
    targets = self.phases[round(time / 0.0005)] @ self.parameters.reshape(3, 5)
    cmd[w.actuators[self.residual_joints]] += np.tile(targets, 2)
