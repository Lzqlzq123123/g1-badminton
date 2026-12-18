"""Sample stops and reversals after physically achieved approach speeds."""

from dataclasses import dataclass, fields

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import quat_apply


class TransitionVelocityCommand(UniformVelocityCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.transition_end = torch.zeros_like(self.time_left)
    self.reverse_start_direction_w = torch.zeros_like(self.vel_command_w[:, :2])
    self.reverse_end = torch.zeros_like(self.time_left)
    self.metrics["qualified_reverse_count"] = torch.zeros_like(self.time_left)
    self.metrics["qualified_brake_count"] = torch.zeros_like(self.time_left)

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    if self.cfg.sprint_fraction > 0.0:
      self._sample_agility_approach(env_ids)
    self.transition_end[env_ids] = self.time_left[env_ids]
    self.reverse_end[env_ids] = self.time_left[env_ids]
    velocity = self.robot.data.root_link_lin_vel_w[env_ids, :2]
    speed = velocity.norm(dim=1)
    moving = (speed >= 0.6) & (self.command_counter[env_ids] > 0)
    sample = torch.rand_like(speed)
    reverse = moving & (sample < self.cfg.reverse_fraction)
    if self.cfg.reversal_drill:
      feet = self._env.scene["feet_ground_contact"].data.current_contact_time[env_ids]
      reverse &= (feet > 0.0).sum(dim=1) == 1
    brake = (
      moving
      & (speed >= 1.2)
      & (sample >= self.cfg.reverse_fraction)
      & (sample < self.cfg.reverse_fraction + 0.24)
    )
    chosen = reverse | brake
    ids = env_ids[chosen]
    if len(ids) == 0:
      return
    # Keep the approach heading and issue a world-frame correction. The root
    # state remains entirely governed by the simulated contacts and actuators.
    self.is_heading_env[ids] = True
    self.is_world_env[ids] = True
    self.is_standing_env[ids] = False
    self.is_forward_env[ids] = False
    self.heading_target[ids] = self.robot.data.heading_w[ids]
    direction = -velocity[chosen] / speed[chosen, None]
    self.vel_command_w[ids, :2] = direction * (1.2 * reverse[chosen, None])
    self.transition_end[ids] = self.time_left[ids] - 0.8
    if self.cfg.reversal_drill:
      reverse_ids = env_ids[reverse]
      self.reverse_start_direction_w[reverse_ids] = (
        self.vel_command_w[reverse_ids, :2] / 1.2
      )
      self.reverse_end[reverse_ids] = self.time_left[reverse_ids] - 1.25
    self.metrics["qualified_reverse_count"][ids] += reverse[chosen]
    self.metrics["qualified_brake_count"][ids] += brake[chosen]

  def _sample_agility_approach(self, env_ids):
    draw = torch.rand(len(env_ids), device=self.device)
    active = ~self.is_standing_env[env_ids]
    forward = active & (draw < self.cfg.sprint_fraction)
    sideways = (
      active
      & (draw >= self.cfg.sprint_fraction)
      & (draw < self.cfg.sprint_fraction + self.cfg.lateral_fraction)
    )
    forward_ids = env_ids[forward]
    sideways_ids = env_ids[sideways]
    self.vel_command_b[forward_ids, :2] = 0.0
    self.vel_command_b[sideways_ids, :2] = 0.0
    lower, upper = self.cfg.forward_approach_range
    self.vel_command_b[forward_ids, 0] = lower + torch.rand_like(draw[forward]) * (
      upper - lower
    )
    side_draw = torch.rand_like(draw[sideways])
    side_speed = 0.85 + torch.rand_like(side_draw) * 0.40
    self.vel_command_b[sideways_ids, 1] = torch.where(
      side_draw < 0.5, -side_speed, side_speed
    )
    heading_ids = env_ids[forward | sideways]
    self.is_world_env[heading_ids] = False
    self.is_heading_env[heading_ids] = True
    self.heading_target[heading_ids] = self.robot.data.heading_w[heading_ids]


@dataclass
class TransitionVelocityCommandCfg(UniformVelocityCommandCfg):
  sprint_fraction: float = 0.0
  lateral_fraction: float = 0.0
  forward_approach_range: tuple[float, float] = (1.55, 2.5)
  reverse_fraction: float = 0.38
  reversal_drill: bool = False

  def build(self, env):
    return TransitionVelocityCommand(self, env)

  @classmethod
  def from_uniform(cls, cfg):
    return cls(**{key.name: getattr(cfg, key.name) for key in fields(cfg)})


def transition_speed_error(env, command_name: str):
  term = env.command_manager.get_term(command_name)
  moving = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  error = (term.command[:, :2] - moving).norm(dim=1).clamp(max=3.0)
  return error * (term.time_left > term.transition_end)


def reversal_progress(env, command_name: str):
  term = env.command_manager.get_term(command_name)
  velocity = env.scene["robot"].data.root_link_lin_vel_w[:, :2]
  forward = (velocity * term.reverse_start_direction_w).sum(1)
  perpendicular = (velocity - forward[:, None] * term.reverse_start_direction_w).norm(
    dim=1
  )
  # This velocity reward integrates to real progress from the command cue.
  return (forward.clamp(-2.5, 1.35) - 0.25 * perpendicular) * (
    term.time_left > term.reverse_end
  )


class AlternatingFlight:
  """Reward contact-confirmed opposite-foot transitions across short flights."""

  def __init__(self, cfg, env):
    self.previous_support = torch.zeros(
      env.num_envs, dtype=torch.int8, device=env.device
    )
    self.air_frames = torch.zeros_like(self.previous_support)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.previous_support[ids] = 0
    self.air_frames[ids] = 0

  def __call__(self, env, command_name: str):
    contact = env.scene["feet_ground_contact"].data.current_contact_time > 0.0
    left, right = contact.to(torch.int8).unbind(1)
    support = left - right
    flight = ~(contact.any(dim=1))
    transfer = (
      (support * self.previous_support == -1)
      & (self.air_frames >= 2)
      & (self.air_frames <= 8)
    )
    self.previous_support.copy_(torch.where(flight, self.previous_support, support))
    self.air_frames.copy_(torch.where(flight, (self.air_frames + 1).clamp(max=9), 0))
    cmd = env.command_manager.get_command(command_name)
    speed = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    aligned = (cmd[:, 0] >= 1.4) & (cmd[:, 0] > cmd[:, 1].abs()) & (speed >= 1.2)
    return (transfer & aligned).float()


def sprint_support(env, command_name: str):
  """Give dense credit for unloading while carrying real forward momentum."""
  cmd = env.command_manager.get_command(command_name)
  data = env.scene["robot"].data
  air = env.scene["feet_ground_contact"].data.current_air_time
  # Max air time includes the swing foot, while min requires both feet to clear.
  short_flight = (air.min(dim=1).values / 0.04).clamp(0.0, 1.0)
  swing = (air.max(dim=1).values / 0.16).clamp(0.0, 1.0)
  speed = data.root_link_lin_vel_b[:, 0]
  progress = ((speed - 1.2) / 0.7).clamp(0.0, 1.0)
  engaged = (cmd[:, 0] >= 1.5) & (cmd[:, 0] > cmd[:, 1].abs())
  return (0.8 * short_flight + 0.2 * swing) * progress * engaged


def sole_contact_samples(env, sensor_name: str, foot_ids):
  sensor = env.scene[sensor_name]
  contacts = sensor.data
  asset = env.scene["robot"].data
  pos = asset.body_link_pos_w[:, foot_ids].unsqueeze(2)
  linear = asset.body_link_lin_vel_w[:, foot_ids].unsqueeze(2)
  angular = asset.body_link_ang_vel_w[:, foot_ids].unsqueeze(2)
  points = contacts.pos.reshape(env.num_envs, 2, sensor.cfg.num_slots, 3)
  velocity = linear + torch.cross(angular.expand_as(points), points - pos, dim=3)
  speed = velocity[..., :2].norm(dim=3)
  load = contacts.force[:, :, 0].abs() * (contacts.found > 0)
  return speed, load.reshape_as(speed)


class SoleContactSlip:
  """Penalize tangential velocity of material points under terrain load."""

  def __init__(self, cfg, env):
    sensor = env.scene[cfg.params["sensor_name"]]
    robot = env.scene["robot"]
    self.foot_ids = [
      robot.body_names.index(name.removeprefix("robot/"))
      for name in sensor.primary_names
    ]
    assert len(self.foot_ids) == 2
    names = [
      f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
    ]
    self.geom_ids = [robot.geom_names.index(name) for name in names]
    size = [env.sim.mj_model.geom(f"robot/{name}").size[:2].copy() for name in names]
    size = torch.as_tensor(size, dtype=torch.float32, device=env.device)
    self.radius = size[:, 0]
    self.axis = torch.zeros((len(names), 3), device=env.device)
    self.axis[:, 2] = size[:, 1]

  def __call__(self, env, sensor_name: str):
    asset = env.scene["robot"].data
    speed, load = sole_contact_samples(env, sensor_name, self.foot_ids)
    speed, load = speed.flatten(1), load.flatten(1)
    loaded = load > 1.0
    cost = (speed - 0.15).clamp(0.0, 2.0).square() * loaded
    weighted = (cost * load).sum(1) / load.sum(1).clamp(min=1.0)
    env.extras["log"]["Metrics/sole_contact_speed"] = (
      speed * load
    ).sum() / load.sum().clamp(min=1.0)
    # Approach the next support with the lowest material point moving slowly
    # along the floor. The capsule endpoint is chosen by its world height.
    quat = asset.geom_quat_w[:, self.geom_ids]
    axis = quat_apply(quat, self.axis.expand(env.num_envs, -1, -1))
    endpoint = -axis * torch.where(axis[..., 2:] >= 0.0, 1.0, -1.0)
    offset = endpoint.clone()
    offset[..., 2] -= self.radius
    height = asset.geom_pos_w[:, self.geom_ids, 2] + offset[..., 2]
    tip_velocity = asset.geom_lin_vel_w[:, self.geom_ids] + torch.cross(
      asset.geom_ang_vel_w[:, self.geom_ids], offset, dim=2
    )
    near_floor = ((0.085 - height) / 0.072).clamp(0.0, 1.0)
    approaching = (height > 0.004) & (tip_velocity[..., 2] < -0.12)
    incoming = (tip_velocity[..., :2].norm(dim=2) - 0.18).clamp(0.0, 1.6).square()
    precontact = (near_floor * approaching * incoming).max(dim=1).values
    return 0.55 * weighted + 0.45 * cost.max(dim=1).values + 0.55 * precontact


class ContactEndpointHistory:
  """Capture both endpoints of bilateral flights on the 200 Hz physics clock."""

  def __init__(self, cfg, env):
    sensor = env.scene[cfg.params["sensor_name"]]
    robot = env.scene["robot"]
    self.foot_ids = [
      robot.body_names.index(name.removeprefix("robot/"))
      for name in sensor.primary_names
    ]
    self.air_substeps = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    self.previous_speed = torch.zeros(env.num_envs, device=env.device)
    self.launch_speed = torch.zeros_like(self.previous_speed)
    self.peak_cost = torch.zeros_like(self.previous_speed)
    self.load_substeps = torch.zeros_like(self.air_substeps)
    self.load_cost = torch.zeros_like(self.previous_speed)
    track_load = cfg.params.get("landing_window") or cfg.params.get("reversal_load")
    self.landing_substeps = round(0.05 / env.physics_dt) if track_load else 0
    self.foot_air_substeps = torch.zeros(
      (env.num_envs, 2), dtype=torch.int32, device=env.device
    )
    self.foot_load_substeps = torch.zeros_like(self.foot_air_substeps)

  def reset(self, env_ids=None):
    ids = slice(None) if env_ids is None else env_ids
    self.air_substeps[ids] = 0
    self.previous_speed[ids] = 0.0
    self.launch_speed[ids] = 0.0
    self.peak_cost[ids] = 0.0
    self.load_substeps[ids] = 0
    self.load_cost[ids] = 0.0
    self.foot_air_substeps[ids] = 0
    self.foot_load_substeps[ids] = 0

  def __call__(
    self,
    env,
    sensor_name: str,
    landing_window: bool = False,
    reversal_load: bool = False,
  ):
    speed, load = sole_contact_samples(env, sensor_name, self.foot_ids)
    normal_by_foot = load.sum(dim=2)
    airborne = normal_by_foot.amax(dim=1) <= 1.0
    loaded_speed = (speed * load).sum(dim=(1, 2)) / load.sum(dim=(1, 2)).clamp(min=1.0)
    first_unloaded = airborne & (self.air_substeps == 0)
    touchdown = ~airborne & (self.air_substeps >= 2)
    self.launch_speed.copy_(
      torch.where(first_unloaded, self.previous_speed, self.launch_speed)
    )
    self.previous_speed.copy_(loaded_speed)
    self.air_substeps.copy_(torch.where(airborne, self.air_substeps + 1, 0))
    command = env.command_manager.get_command("twist")
    forward_speed = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    active = touchdown & (command[:, 0] >= 1.5) & (forward_speed >= 1.25)
    incoming = ((loaded_speed - 0.15) / 0.35).clamp(0.0, 4.0).square()
    outgoing = ((self.launch_speed - 0.15) / 0.35).clamp(0.0, 4.0).square()
    cost = (incoming + 0.55 * outgoing) * active
    torch.maximum(self.peak_cost, cost, out=self.peak_cost)
    if landing_window:
      remaining = torch.where(active, self.landing_substeps, self.load_substeps)
      load_excess = ((normal_by_foot.sum(1) - 850.0) / 600.0).clamp(0.0, 4.0).square()
      torch.maximum(self.load_cost, load_excess * (remaining > 0), out=self.load_cost)
      self.load_substeps.copy_((remaining - 1).clamp(min=0))
    if reversal_load:
      term = env.command_manager.get_term("twist")
      reversing = term.time_left > term.reverse_end
      loaded = normal_by_foot > 1.0
      landed = loaded & (self.foot_air_substeps >= 2) & reversing[:, None]
      remaining = torch.where(landed, self.landing_substeps, self.foot_load_substeps)
      away_from_landing = ~(loaded & (remaining > 0) & reversing[:, None])
      excess = ((normal_by_foot - 800.0) / 550.0).clamp(0.0, 4.0).square()
      peak = excess.masked_fill(away_from_landing, 0.0).amax(dim=1)
      torch.maximum(self.load_cost, peak, out=self.load_cost)
      self.foot_air_substeps.copy_(torch.where(loaded, 0, self.foot_air_substeps + 1))
      self.foot_load_substeps.copy_((remaining - 1).clamp(min=0))
    return cost


def consume_sole_endpoint_cost(env):
  measurement = env.metrics_manager.cfg["sole_endpoints"].func
  cost = measurement.peak_cost.clone()
  measurement.peak_cost.zero_()
  return cost


def consume_landing_load_cost(env):
  measurement = env.metrics_manager.cfg["sole_endpoints"].func
  cost = measurement.load_cost.clone()
  measurement.load_cost.zero_()
  return cost


def landing_shock(env, sensor_name: str):
  sensor = env.scene[sensor_name]
  force = sensor.data.force_history[..., 0].abs()
  # Record peak normal load in every control interval, including impacts
  # that have already passed when the 50 Hz policy receives its next input.
  heel_and_toe_load = force.reshape(env.num_envs, 2, sensor.cfg.num_slots, -1).sum(2)
  peak = heel_and_toe_load.amax(dim=(1, 2))
  env.extras["log"]["Metrics/peak_sole_load_5ms"] = peak.mean()
  return ((peak - 700.0) / 550.0).clamp(0.0, 5.0).square()
