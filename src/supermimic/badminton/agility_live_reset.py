"""Restore recorded G1 sprint states at a new control cue (50 Hz)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

BRANCHES = ("lateral", "reverse", "stop")
CONTROL_DT = 0.02
GAIT_PERIOD = 0.6
FOOT_GEOMS = tuple(
  f"robot/{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
)


def physical_fingerprint(qpos, qvel, previous_target, friction) -> str:
  """Hash the restorable fields, in native model order and little-endian float64."""
  fields = (qpos, qvel, previous_target, [friction])
  return hashlib.sha256(
    b"".join(np.asarray(field, dtype="<f8").tobytes() for field in fields)
  ).hexdigest()


class LiveResetBank:
  """Read the versioned NPZ format emitted by the native state builder."""

  def __init__(self, path: str | Path):
    with np.load(path, allow_pickle=False) as payload:
      self.data = dict(payload)
    if self.data["format_version"].item() != 1:
      raise ValueError("Unsupported live reset bank version")
    self.joint_names = tuple(self.data["joint_names"].tolist())
    if len(set(self.joint_names)) != 29:
      raise ValueError("Expected 29 unique G1 joints")
    size = len(self.data["tick"])
    shapes = {
      "qpos": (size, 36),
      "qvel": (size, 35),
      "actions": (size, 3, 29),
      "previous_target": (size, 29),
      "friction": (size,),
      "cue_command_b": (size, len(BRANCHES), 3),
      "cue_velocity_w": (size, len(BRANCHES), 2),
      "physical_sha256": (size,),
    }
    if size == 0 or any(self.data[key].shape != shape for key, shape in shapes.items()):
      raise ValueError("Incomplete or malformed live reset bank")
    for key in shapes.keys() - {"physical_sha256"}:
      if not np.isfinite(self.data[key]).all():
        raise ValueError(f"Non-finite live reset field {key}")
    for i in range(size):
      fingerprint = physical_fingerprint(
        self.data["qpos"][i],
        self.data["qvel"][i],
        self.data["previous_target"][i],
        self.data["friction"][i],
      )
      if fingerprint != self.data["physical_sha256"][i]:
        raise ValueError(f"Physical fingerprint mismatch at row {i}")

  def __len__(self) -> int:
    return len(self.data["tick"])


def restore_native(model, data, bank: LiveResetBank, row: int) -> str:
  """Write one cue to native MuJoCo. Subsequent actions belong to the caller."""
  names = tuple(
    model.joint(i).name.removeprefix("robot/") for i in range(1, model.njnt)
  )
  if (model.nq, model.nv, model.nu, model.na) != (
    36,
    35,
    29,
    0,
  ) or names != bank.joint_names:
    raise ValueError("Native model does not match the G1 reset bank")
  actuator_for_joint = [
    int(np.flatnonzero(model.actuator_trnid[:, 0] == j).item())
    for j in range(1, model.njnt)
  ]
  if len(set(actuator_for_joint)) != 29:
    raise ValueError("Expected a unique actuator for each G1 joint")
  fields = bank.data
  friction = fields["friction"][row]
  model.geom_friction[[model.geom(name).id for name in FOOT_GEOMS], 0] = friction
  mujoco.mj_resetData(model, data)
  data.qpos[:] = fields["qpos"][row]
  data.qvel[:] = fields["qvel"][row]
  data.ctrl[actuator_for_joint] = fields["previous_target"][row]
  mark = physical_fingerprint(
    data.qpos, data.qvel, data.ctrl[actuator_for_joint], friction
  )
  if mark != fields["physical_sha256"][row]:
    raise ValueError(f"Restored physical fingerprint mismatch at row {row}")
  mujoco.mj_forward(model, data)
  return mark


def live_gait_phase(env):
  """Resume the native clock without shortening the episode horizon."""
  command = env.command_manager.get_command("twist")
  tick = (env.episode_length_buf + env.live_phase_tick + 2) % round(
    GAIT_PERIOD / CONTROL_DT
  )
  phase = tick * (CONTROL_DT * 2 * math.pi / GAIT_PERIOD)
  return torch.stack((phase.sin(), phase.cos()), dim=1) * (
    command.norm(dim=1, keepdim=True) >= 0.1
  )


class LiveResetEnv(ManagerBasedRlEnv):
  """Drop-in agility environment with selected episodes starting at live cues.

  The trainer passes its standard agility configuration, including the Unitree
  deployment and gait terms. Training continues through normal env.step actions.
  """

  def __init__(
    self,
    cfg,
    device: str,
    *,
    bank_path: str | Path,
    reset_probability: float,
    cue_seconds: float = 1.30,
    branches: tuple[str, ...] = ("lateral", "reverse"),
    **kwargs,
  ):
    if (
      not 0.0 <= reset_probability <= 1.0
      or not math.isfinite(cue_seconds)
      or cue_seconds < CONTROL_DT
      or not branches
    ):
      raise ValueError("Invalid live reset probability, duration or branches")
    if not math.isclose(cfg.decimation * cfg.sim.mujoco.timestep, CONTROL_DT):
      raise ValueError("Live reset bank requires a 50 Hz control step")
    # The stock agility push event rewrites root velocity between actions.
    cfg.events.pop("push_robot", None)
    for group in ("actor", "critic"):
      cfg.observations[group].terms["gait_phase"].func = live_gait_phase

    self.live_bank = LiveResetBank(bank_path)
    self.live_phase_tick = torch.zeros(
      cfg.scene.num_envs, dtype=torch.long, device=device
    )
    self._cue_rows = None
    super().__init__(cfg, device=device, **kwargs)
    self._live_probability = reset_probability
    self._cue_seconds = cue_seconds
    self._cue_branches = torch.tensor(
      [BRANCHES.index(b) for b in branches], device=device
    )
    self._live_random = torch.Generator(device=device)
    self._live_random.manual_seed(cfg.seed if cfg.seed is not None else 0)

    self._live_robot = self.scene["robot"]
    self._live_command = self.command_manager.get_term("twist")
    self._live_action = self.action_manager.get_term("joint_pos")
    if (
      self.action_manager.active_terms != ["joint_pos"]
      or not isinstance(self._live_action, JointPositionAction)
      or not isinstance(self._live_command, UniformVelocityCommand)
      or self._live_command.robot is not self._live_robot
      or set(self._live_robot.joint_names) != set(self.live_bank.joint_names)
      or set(self._live_action.target_names) != set(self.live_bank.joint_names)
    ):
      raise ValueError(
        "Live reset requires G1, a 29D joint position action, and a twist command"
      )
    self._live_joint_ids = torch.tensor(
      [self._live_robot.joint_names.index(name) for name in self.live_bank.joint_names],
      device=device,
    )
    self._live_action_order = [
      self.live_bank.joint_names.index(n) for n in self._live_action.target_names
    ]
    self._live_data = {
      key: torch.as_tensor(self.live_bank.data[key], device=device)
      for key in ("qpos", "qvel", "actions", "cue_command_b", "cue_velocity_w", "tick")
    }

  def reset_to_cue(self, env_ids: torch.Tensor, rows: torch.Tensor, branch: str):
    """Reset specific environments to specific bank rows through the normal reset flow."""
    env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
    rows = torch.as_tensor(rows, device=self.device, dtype=torch.long)
    if env_ids.ndim != 1 or env_ids.shape != rows.shape or len(env_ids) == 0:
      raise ValueError("Supply one row for each environment to reset")
    if env_ids.unique().numel() != len(env_ids) or torch.any(
      (env_ids < 0)
      | (env_ids >= self.num_envs)
      | (rows < 0)
      | (rows >= len(self.live_bank))
    ):
      raise ValueError("Invalid environment IDs or bank rows")
    self._cue_rows = (rows, torch.full_like(rows, BRANCHES.index(branch)))
    try:
      return self.reset(env_ids=env_ids)
    finally:
      self._cue_rows = None

  def _reset_idx(self, env_ids=None):
    super()._reset_idx(env_ids)
    self.live_phase_tick[env_ids] = 0
    if self._cue_rows is not None:
      self._restore_cues(env_ids, *self._cue_rows)
      return
    if self._live_probability == 0.0 or len(env_ids) == 0:
      return
    random = self._live_random
    ids = env_ids[
      torch.rand(len(env_ids), device=self.device, generator=random)
      < self._live_probability
    ]
    rows = torch.randint(
      len(self.live_bank), (len(ids),), device=self.device, generator=random
    )
    branch_indices = torch.randint(
      len(self._cue_branches), (len(ids),), device=self.device, generator=random
    )
    self._restore_cues(ids, rows, self._cue_branches[branch_indices])

  def _restore_cues(self, env_ids, rows, branches):
    if len(env_ids) == 0:
      return
    bank = self._live_data
    pos, vel = bank["qpos"][rows], bank["qvel"][rows]
    robot = self._live_robot
    pose = pos[:, :7].clone()
    pose[:, :3] += self.scene.env_origins[env_ids]
    robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    # MuJoCo free joint uses world linear velocity and local angular velocity.
    self.sim.data.qvel[env_ids[:, None], robot.indexing.free_joint_v_adr] = vel[:, :6]
    robot.write_joint_state_to_sim(
      pos[:, 7:], vel[:, 6:], self._live_joint_ids, env_ids
    )
    self.live_phase_tick[env_ids] = bank["tick"][rows]

    last, previous, older = bank["actions"][rows][:, :, self._live_action_order].unbind(
      dim=1
    )
    manager = self.action_manager
    manager.action[env_ids] = last
    manager.prev_action[env_ids] = previous
    manager.prev_prev_action[env_ids] = older
    action = self._live_action
    action.raw_action[env_ids] = last
    scale = (
      action.scale[env_ids] if isinstance(action.scale, torch.Tensor) else action.scale
    )
    offset = (
      action.offset[env_ids]
      if isinstance(action.offset, torch.Tensor)
      else action.offset
    )
    target = last * scale + offset
    if action.cfg.clip is not None:
      limits = action._clip[env_ids]
      target = target.clamp(min=limits[..., 0], max=limits[..., 1])
    encoder_bias = robot.data.encoder_bias[env_ids][:, action.target_ids]
    robot.set_joint_position_target(target - encoder_bias, action.target_ids, env_ids)

    command = self._live_command
    command.vel_command_b[env_ids] = bank["cue_command_b"][rows, branches]
    command.vel_command_w[env_ids, :2] = bank["cue_velocity_w"][rows, branches].to(
      command.vel_command_w.dtype
    )
    command.vel_command_w[env_ids, 2] = command.vel_command_b[env_ids, 2]
    command.is_standing_env[env_ids] = False
    command.is_forward_env[env_ids] = False
    command.is_world_env[env_ids] = True
    command.is_heading_env[env_ids] = False
    command.time_left[env_ids] = self._cue_seconds
    if hasattr(command, "transition_end"):
      command.transition_end[env_ids] = self._cue_seconds - 0.8
      reversing = branches == BRANCHES.index("reverse")
      command.reverse_start_direction_w[env_ids] = (
        command.vel_command_w[env_ids, :2] / 1.2 * reversing[:, None]
      )
      command.reverse_end[env_ids] = (
        self._cue_seconds - min(self._cue_seconds, 1.25) * reversing
      )
