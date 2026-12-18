"""Live shuttle observations, alternating returns and task-space rewards."""

import torch
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from mjlab.viewer import ViewerConfig

from .curved_net import field_profile
from .rally import RallySensorCfg
from .scene import CONTROL_DT, PHYSICS_DT, READY_X, SIDES, make_scene_cfg


def random_serve(env, env_ids, players, short_fraction):
  n = len(env_ids)
  device = env.device
  receiver = torch.randint(players, (n,), device=device)
  direction = 2 * receiver - 1
  ball = env.scene["shuttle"]
  state = ball.data.default_root_state[env_ids].clone()
  draw = torch.rand((n, 6), device=device)
  state[:, 0] = -direction * (0.85 + 0.25 * draw[:, 0])
  state[:, 1] = -direction * (0.08 + 0.45 * (draw[:, 1] - 0.5))
  state[:, 2] = 1.75 + 0.15 * draw[:, 2]
  state[:, 7] = direction * (7.4 + 1.8 * draw[:, 3])
  state[:, 8] = 0.55 * (draw[:, 4] - 0.5)
  state[:, 9] = 0.75 + 1.3 * draw[:, 5]
  if short_fraction:
    # A near-hand feeding drill gives early exploration actual contact samples.
    # Both types of feed set only the free joint's initial condition.
    short = torch.rand(n, device=device) < short_fraction
    state[short, 0] = direction[short] * (1.58 + 0.16 * draw[short, 0])
    state[short, 1] = -direction[short] * (0.03 + 0.18 * (draw[short, 1] - 0.5))
    state[short, 2] = 1.60 + 0.10 * (draw[short, 2] - 0.5)
    state[short, 7] = direction[short] * (4.0 + 1.2 * draw[short, 3])
    state[short, 9] = 0.45 * draw[short, 5]
  # Start with the cork leading. Thereafter the free joint and aerodynamics
  # determine the attitude, including the turnover after racket impact.
  tail = -torch.nn.functional.normalize(state[:, 7:10], dim=1)
  state[:, 3] = 1 + tail[:, 2]
  state[:, 4] = -tail[:, 1]
  state[:, 5] = tail[:, 0]
  state[:, 6] = 0
  state[:, 3:7] = torch.nn.functional.normalize(state[:, 3:7], dim=1)
  ball.write_root_state_to_sim(state, env_ids=env_ids)
  env.scene["rally"].data.serve(env_ids, receiver, state[:, :3])


def shuttle_observation(env, asset_cfg):
  player = env.scene[asset_cfg.name].data
  ball = env.scene["shuttle"].data
  origin, rotation = player.root_link_pos_w, player.root_link_quat_w
  site = asset_cfg.site_ids[0]
  up = torch.zeros_like(origin)
  up[:, 2] = 1
  normal = quat_apply(player.site_quat_w[:, site], up)
  tail = quat_apply(ball.root_link_quat_w, up)
  # Both players use the same body frame; court centre and target distinguish
  # moving toward the net from moving laterally at the same shuttle distance.
  target = torch.zeros_like(origin)
  target[:, 0] = READY_X if asset_cfg.name == "near" else -READY_X
  vectors = (
    ball.root_link_pos_w - origin,
    ball.root_link_lin_vel_w,
    tail,
    player.site_pos_w[:, site] - origin,
    player.site_lin_vel_w[:, site],
    normal,
    target - origin,
  )
  local = [quat_apply_inverse(rotation, v) for v in vectors]
  is_receiver = env.scene["rally"].data.receiver == SIDES.index(asset_cfg.name)
  return torch.cat([*local, is_receiver[:, None].float()], dim=1)


def _observations(side):
  asset = SceneEntityCfg(side, site_names=("sweet_spot",), joint_names=(".*",))
  terms = {
    name: ObservationTermCfg(func=fn, params={"asset_cfg": asset})
    for name, fn in (
      ("gravity", mdp.projected_gravity),
      ("base_omega", mdp.base_ang_vel),
      ("base_velocity", mdp.base_lin_vel),
      ("joints", mdp.joint_pos_rel),
      ("joint_velocities", mdp.joint_vel_rel),
      ("shuttle", shuttle_observation),
    )
  }
  terms["action"] = ObservationTermCfg(
    func=mdp.last_action, params={"action_name": side}
  )
  return ObservationGroupCfg(terms, enable_corruption=False)


def approach(env, asset_cfg):
  player = env.scene[asset_cfg.name].data
  ball = env.scene["shuttle"].data
  site = asset_cfg.site_ids[0]
  diff = ball.root_link_pos_w - player.site_pos_w[:, site]
  receiving = env.scene["rally"].data.receiver == SIDES.index(asset_cfg.name)
  velocity = player.site_lin_vel_w[:, site]
  forward = velocity[:, 0] if asset_cfg.name == "near" else -velocity[:, 0]
  swing = ((forward + 0.55 * velocity[:, 2]) / 6.0).clamp(0.0, 1.0)
  return receiving * torch.exp(-3.0 * diff.square().sum(dim=1)) * (1 + 3 * swing)


def outgoing_quality(velocity, receiver):
  """Near-hand training feedback based on the measured outgoing shuttle velocity."""
  forward = velocity[:, 0] * (2 * receiver - 1)
  reach = (forward / 8).clamp(0.0, 1.0)
  lift = ((velocity[:, 2] + 1) / 5).clamp(0.0, 1.0)
  return reach * lift * torch.exp(-(velocity[:, 1] / 3).square())


class ShotReward:
  """Pay once per event, even when contact spans several control steps."""

  def __init__(self, cfg, env):
    self.paid = torch.zeros(env.num_envs, device=env.device)
    self.last_hits = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    self.singles_drill = "far" not in env.scene.entities
    if not self.singles_drill:
      self.racket_sites = [env.scene[s].find_sites("sweet_spot")[0][0] for s in SIDES]
      self.reach_width = self.paid.new_tensor([0.9, 0.55, 0.55])
      self.best_proximity = torch.zeros_like(self.paid)

  def __call__(self, env):
    r = env.scene["rally"].data
    ball = env.scene["shuttle"].data
    new_hit = r.hits > self.last_hits
    total = 0.5 * r.hits + r.returns
    if self.singles_drill:
      total = total + 2.0 * r.landed_in
    else:
      total = total + 0.5 * r.landed_in + 3.0 * (r.hits - 1).clamp_min(0)
    reward = total - self.paid
    reward += 3.0 * new_hit * outgoing_quality(ball.root_link_lin_vel_w, r.receiver)
    if not self.singles_drill:
      near, far = (
        env.scene[s].data.site_pos_w[:, i]
        for s, i in zip(SIDES, self.racket_sites, strict=True)
      )
      target = torch.where(r.receiver[:, None] == 0, near, far)
      distance = (ball.root_link_pos_w - target) / self.reach_width
      proximity = torch.exp(-distance.square().sum(dim=1))
      proximity *= (r.hits > 0) & ~r.need_cross & ~r.done
      self.best_proximity.masked_fill_(new_hit, 0)
      gain = (proximity - self.best_proximity).clamp_min(0)
      reward += 4.0 * gain
      self.best_proximity += gain
    self.paid.copy_(total)
    self.last_hits.copy_(r.hits)
    return reward

  def reset(self, env_ids):
    self.paid[env_ids] = 0
    self.last_hits[env_ids] = 0
    if not self.singles_drill:
      self.best_proximity[env_ids] = 0


def rally_stat(env, name):
  return getattr(env.scene["rally"].data, name).float()


def end_of_rally(env):
  return env.scene["rally"].data.done


def fallen(env, asset_cfg):
  player = env.scene[asset_cfg.name].data
  return (player.root_link_pos_w[:, 2] < 0.46) | (
    player.projected_gravity_b[:, 2] > -0.45
  )


def recovery_cost(env, asset_cfg):
  player = env.scene[asset_cfg.name].data
  waiting = env.scene["rally"].data.receiver != SIDES.index(asset_cfg.name)
  lean = player.projected_gravity_b[:, :2].square().sum(dim=1)
  rotation = player.root_link_ang_vel_b[:, :2].square().sum(dim=1)
  return waiting * (lean + 0.06 * rotation)


def make_env_cfg(players: int = 2, play: bool = False) -> ManagerBasedRlEnvCfg:
  scene = field_profile(make_scene_cfg(players))
  scene.num_envs = 1 if play else 64
  scene.sensors = (RallySensorCfg(name="rally"),)
  cfg = ManagerBasedRlEnvCfg(
    scene=scene,
    decimation=round(CONTROL_DT / PHYSICS_DT),
    episode_length_s=12.0,
    sim=SimulationCfg(
      mujoco=MujocoCfg(timestep=PHYSICS_DT, iterations=35, ls_iterations=50),
      nconmax=120 * players,
      njmax=300 * players,
    ),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.WORLD,
      lookat=(0, 0, 1.0),
      azimuth=85,
      elevation=-16,
      distance=8.3,
    ),
    scale_rewards_by_dt=False,
  )
  cfg.events["serve"] = EventTermCfg(
    func=random_serve,
    mode="reset",
    params={
      "players": players,
      "short_fraction": 0.5 if players == 1 and not play else 0.0,
    },
  )
  cfg.terminations = {
    "rally": TerminationTermCfg(func=end_of_rally),
    "timeout": TerminationTermCfg(func=mdp.time_out, time_out=True),
  }
  cfg.rewards = {
    "shot": RewardTermCfg(func=ShotReward, weight=1.0),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.0001 / players),
  }
  for name in ("hits", "returns", "landed_in"):
    cfg.metrics[name] = MetricsTermCfg(
      func=rally_stat, params={"name": name}, reduce="last"
    )
  for side in SIDES[:players]:
    cfg.actions[side] = JointPositionActionCfg(
      entity_name=side,
      actuator_names=(".*",),
      scale=G1_ACTION_SCALE,
      use_default_offset=True,
    )
    cfg.observations["actor" if side == "near" else "partner"] = _observations(side)
    params = {"asset_cfg": SceneEntityCfg(side, site_names=("sweet_spot",))}
    cfg.terminations[f"{side}_fall"] = TerminationTermCfg(func=fallen, params=params)
    cfg.rewards[f"{side}_fall"] = RewardTermCfg(
      func=fallen, params=params, weight=-3.0 if players == 2 else -1.0
    )
    if players == 2:
      cfg.rewards[f"{side}_recovery"] = RewardTermCfg(
        func=recovery_cost, params=params, weight=-0.055
      )
    cfg.rewards[f"{side}_approach"] = RewardTermCfg(
      func=approach, weight=0.012, params=params
    )
  return cfg
