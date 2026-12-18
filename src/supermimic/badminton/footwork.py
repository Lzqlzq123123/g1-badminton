"""Free-base G1 lower-body position control using NVIDIA's decoupled WBC policies."""

from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

WEIGHTS = Path(__file__).resolve().parents[4] / "checkpoints/g1_footwork"
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARMS = (
  "shoulder_pitch",
  "shoulder_roll",
  "shoulder_yaw",
  "elbow",
  "wrist_roll",
  "wrist_pitch",
  "wrist_yaw",
)
JOINTS = (
  *(f"{leg}_{joint}" for leg in ("left", "right") for joint in LEGS),
  "waist_yaw",
  "waist_roll",
  "waist_pitch",
  *(f"{arm}_{joint}" for arm in ("left", "right") for joint in ARMS),
)
DEFAULT_ANGLES = np.zeros(29)
DEFAULT_ANGLES[:12] = [-0.1, 0, 0, 0.3, -0.2, 0] * 2
KP = np.array([150, 150, 150, 200, 40, 40] * 2 + [250] * 3)
KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5] * 3)
CONTROL_DT = 0.02


@lru_cache(maxsize=4)
def _session(path):
  import onnxruntime as ort

  opts = ort.SessionOptions()
  opts.intra_op_num_threads = 1
  opts.inter_op_num_threads = 1
  session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
  return session, session.get_inputs()[0].name


class G1Footwork:
  """Track body-frame (forward, left, yaw) commands using only joint servos.

  Call once per simulator tick, after filling upper-body targets. The 50 Hz
  action is held between policy updates and only the 15 lower-body/waist
  indices are overwritten. Call reset() when starting or branching rollouts.
  """

  def __init__(self, model, side, weights_dir=WEIGHTS):
    self.model = model
    self.pelvis = model.body(f"{side}/pelvis").id
    root = model.joint(f"{side}/floating_base_joint")
    if root.type[0] != mujoco.mjtJoint.mjJNT_FREE:
      raise ValueError("Footwork requires a freely simulated pelvis")
    self.angular = root.dofadr[0] + 3
    self.foot_capsules = np.array(
      [
        [model.geom(f"{side}/{leg}_foot{i}_collision").id for i in range(1, 8)]
        for leg in ("left", "right")
      ]
    )
    self.measure_soles = False
    joints = [model.joint(f"{side}/{name}_joint").id for name in JOINTS]
    self.q = model.jnt_qposadr[joints]
    self.dq = model.jnt_dofadr[joints]
    self.actuators = np.array(
      [model.actuator(f"{side}/{j}_joint").id for j in JOINTS[:15]]
    )
    if not np.array_equal(model.actuator_trnid[self.actuators, 0], joints[:15]):
      raise ValueError("G1 position actuator transmission does not match its joint")
    self.policies = [
      _session(Path(weights_dir) / n) for n in ("stand.onnx", "walk.onnx")
    ]
    model.actuator_gainprm[self.actuators, 0] = KP
    model.actuator_biasprm[self.actuators, 1] = -KP
    model.actuator_biasprm[self.actuators, 2] = -KD
    model.actuator_ctrlrange[self.actuators] = (
      model.jnt_range[joints[:15]]
      + model.actuator_forcerange[self.actuators] / KP[:, None]
    )
    self.reset()

  def reset(self):
    self.history = np.zeros((6, 86), dtype=np.float32)
    self.action = np.zeros(15, dtype=np.float32)
    self.targets = DEFAULT_ANGLES[:15].copy()
    self.next_update = None
    self.last_sole_clearance = None

  def snapshot(self):
    """Copy the entire feedback state including the optional 50 Hz sole sample."""
    return (
      self.history.copy(),
      self.action.copy(),
      self.targets.copy(),
      self.next_update,
      None if self.last_sole_clearance is None else self.last_sole_clearance.copy(),
    )

  def restore(self, state):
    (
      self.history,
      self.action,
      self.targets,
      self.next_update,
      self.last_sole_clearance,
    ) = state

  def sole_clearance(self, data):
    """Lowest collision capsule surface per foot above the horizontal court."""
    feet = self.foot_capsules
    return (
      data.geom_xpos[feet, 2]
      - self.model.geom_size[feet, 0]
      - self.model.geom_size[feet, 1] * np.abs(data.geom_xmat[feet, 8])
    ).min(axis=1)

  def apply(self, data, command, ctrl, *, height=0.74, torso_rpy=(0, 0, 0)):
    """Update ctrl in place, return lower-body targets in named joint order."""
    if self.next_update is None or data.time + 1e-8 >= self.next_update:
      if self.measure_soles:
        self.last_sole_clearance = self.sole_clearance(data)
      vx, vy, wz = command
      stride = getattr(self, "stride_input", None)
      if stride is not None and stride[0]:
        gain, lower_height, speed_boost = stride
        moving = np.clip((np.hypot(vx, vy) - 0.06) / 0.65, 0.0, 1.0)
        height -= gain * moving * lower_height
        vx *= 1 + gain * moving * speed_boost
        vy *= 1 + gain * moving * speed_boost
      run = getattr(self, "running_gait", None)
      run_gain = (
        run.activation(command, data.xmat[self.pelvis, 8]) if run is not None else 0.0
      )
      if run_gain:
        vx *= 1 + run_gain * run.velocity_gain
        height += run_gain * run.height_offset
        torso_rpy = (
          torso_rpy[0],
          torso_rpy[1] + run_gain * run.torso_pitch,
          torso_rpy[2],
        )
      self.history[:-1] = self.history[1:]
      obs = self.history[-1]
      obs[0:3] = [2 * vx, 2 * vy, 0.5 * wz]
      obs[3:7] = [height, *torso_rpy]
      obs[7:10] = 0.5 * data.qvel[self.angular : self.angular + 3]
      obs[10:13] = -data.xmat[self.pelvis].reshape(3, 3)[2]
      obs[13:42] = data.qpos[self.q] - DEFAULT_ANGLES
      obs[42:71] = data.qvel[self.dq] * 0.05
      obs[71:86] = self.action
      policy, name = self.policies[int(np.linalg.norm(command) >= 0.05)]
      self.action = policy.run(None, {name: self.history.reshape(1, -1)})[0].ravel()
      self.targets = DEFAULT_ANGLES[:15] + self.action * 0.25
      if run_gain:
        run.apply_targets(self.targets, run_gain, self, data)
      self.next_update = data.time + CONTROL_DT
    ctrl[self.actuators] = self.targets
    return self.targets

  def command_to(
    self, data, xy, heading, *, speed=1.0, lateral_speed=0.80, max_yaw_rate=0.95
  ):
    """Convert a world-space interception/ready location to a body velocity.

    The position servo tapers its command on approach and corrects accumulated
    yaw using the pelvis heading, so successive strides can cross the court.
    """
    rotation = data.xmat[self.pelvis].reshape(3, 3)
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = np.asarray(xy) - data.xpos[self.pelvis, :2]
    local = np.array([c * dx + s * dy, -s * dx + c * dy])
    # Measured left/right speed is lower than the forward speed. Compensate
    # separately and preserve diagonal direction within the speed envelope.
    cmd = local * [2.0, 2.6]
    cmd /= max(1.0, np.linalg.norm(cmd / [speed, lateral_speed]))
    error = heading - yaw
    turn = np.clip(
      2.5 * np.arctan2(np.sin(error), np.cos(error)), -max_yaw_rate, max_yaw_rate
    )
    if np.linalg.norm(local) < 0.055 and abs(turn) < 0.12:
      return np.zeros(3)
    return np.array([*cmd, turn])


def benchmark():
  """Measure unassisted mobility of both handed players on the rally court."""
  from .cooperative import CooperativeCourt

  court = CooperativeCourt(hands=("left", "right"))
  model = court.model
  controllers = [G1Footwork(model, side) for side in ("near", "far")]
  pelves = [c.pelvis for c in controllers]
  floor = model.geom("floor").id
  foot_geoms = {}
  for i, side in enumerate(("near", "far")):
    for j, leg in enumerate(("left", "right")):
      foot = model.body(f"{side}/{leg}_ankle_roll_link").id
      for geom in np.flatnonzero(model.geom_bodyid == foot):
        foot_geoms[geom] = (i, j)
  result = {}
  for name, goal in (
    ("stand", (0.0, 0.0)),
    ("forward", (0.60, 0.0)),
    ("backward", (-0.60, 0.0)),
    ("left", (0.0, 0.55)),
    ("right", (0.0, -0.55)),
    ("corners", None),
  ):
    data = court.new_data()
    for policy in controllers:
      policy.reset()
    starts = data.xpos[pelves].copy()
    min_height = starts[:, 2].copy()
    min_up = np.ones(2)
    support_counts = np.zeros((2, 4), dtype=int)
    path = [(-1.2, 1.65), (-5.6, -1.7), (-1.35, -1.7), (-5.6, 1.7), (-2.65, 0.0)]
    index = 0
    visits = []
    deadline = 0.5
    previous_arrival = 0.5
    commands = np.zeros((2, 3))
    duration = 70 if goal is None else 4.5
    for tick in range(round(duration / model.opt.timestep)):
      if tick % round(CONTROL_DT / model.opt.timestep) == 0:
        if goal is None and data.time >= 0.5:
          xy = np.array(path[index]) * np.array([[1], [-1]])
          error = np.linalg.norm(data.xpos[pelves, :2] - xy, axis=1)
          if np.max(error) > 0.21:
            deadline = data.time + 0.16
          if data.time >= deadline:
            visits.append(
              dict(
                target_world_xy=xy.tolist(),
                elapsed_s=data.time - previous_arrival,
                arrival_error_m=error.tolist(),
              )
            )
            previous_arrival = data.time
            index += 1
            if index == len(path):
              break
            xy = np.array(path[index]) * np.array([[1], [-1]])
            deadline = data.time + 0.16
          commands = [
            p.command_to(data, target, heading)
            for p, target, heading in zip(controllers, xy, (0.0, np.pi), strict=True)
          ]
        elif goal is not None and 0.5 < data.time < 3.6:
          commands[:] = [*goal, 0.0]
        else:
          commands[:] = 0
      for ctrl, command in zip(controllers, commands, strict=True):
        ctrl.apply(data, command, data.ctrl)
      mujoco.mj_step(model, data)
      min_height = np.minimum(min_height, data.xpos[pelves, 2])
      min_up = np.minimum(min_up, data.xmat[pelves, 8])
      if tick % 20 == 0:
        support = [0, 0]
        for con in data.contact:
          if floor not in (con.geom1, con.geom2):
            continue
          pair = foot_geoms.get(con.geom2 if con.geom1 == floor else con.geom1)
          if pair:
            player, leg = pair
            support[player] |= 1 << leg
        for player, state in enumerate(support):
          support_counts[player, state] += 1
      if np.min(min_height) < 0.4:
        break
    result[name] = dict(
      elapsed_s=data.time,
      min_pelvis_height_m=min_height.tolist(),
      max_pelvis_tilt_deg=np.rad2deg(np.arccos(np.clip(min_up, -1, 1))).tolist(),
      delta_world_xy_m=(data.xpos[pelves, :2] - starts[:, :2]).tolist(),
      null_left_right_both_contact_samples=support_counts.tolist(),
      **({"waypoints": visits} if goal is None else {}),
    )
  return result


if __name__ == "__main__":
  import argparse
  import json

  parser = argparse.ArgumentParser(
    description="Exercise free G1s in the badminton court"
  )
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  report = json.dumps(benchmark(), indent=2)
  if args.output:
    args.output.write_text(report + "\n")
  print(report)
