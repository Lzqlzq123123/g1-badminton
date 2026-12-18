"""Train a 29-joint G1 velocity controller on independent flat ground."""

import argparse
import copy
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import yaml
from mjlab.envs import mdp
from mjlab.managers import ObservationTermCfg, RewardTermCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.utils.os import dump_yaml


def track_planar_twist(env, command_name: str):
  body = env.scene["robot"].data
  command = env.command_manager.get_command(command_name)
  error2 = (body.root_link_lin_vel_b[:, :2] - command[:, :2]).square().sum(1)
  return 0.7 * torch.exp(-error2 / 0.49) + 0.3 * torch.exp(-error2 / 2.56)


class LocomotionPrior:
  """Score the simulated state against command-matched motion examples."""

  def __init__(self, cfg, env):
    asset = env.scene["robot"]
    with np.load(cfg.params["path"], allow_pickle=False) as prior:
      self.ids = [
        asset.joint_names.index(name) for name in prior["joint_names"].tolist()
      ]
      self.centers = torch.as_tensor(
        prior["centers"], dtype=torch.float32, device=env.device
      )
      self.scales = torch.as_tensor(
        prior["scales"], dtype=torch.float32, device=env.device
      )
    if self.centers.shape != (7, 24, 60) or self.scales.shape != (7, 60):
      raise ValueError("Unexpected locomotion prior dimensions")
    self.centers2 = self.centers.square().sum(2).unsqueeze(1)

  def __call__(self, env, path: str, command_name: str, require_progress: bool):
    del path
    data = env.scene["robot"].data
    command = env.command_manager.get_command(command_name)
    x, y, yaw = command.unbind(1)
    speed = command[:, :2].norm(dim=1)
    direction = torch.where(x >= 1.4, 1, torch.where(x >= 0.0, 0, 2))
    direction = torch.where(y.abs() > x.abs(), torch.where(y >= 0.0, 3, 4), direction)
    turning = (yaw.abs() >= 0.6) & (speed < 0.65)
    direction = torch.where(turning, torch.where(yaw >= 0.0, 5, 6), direction)
    feature = torch.cat(
      (
        data.joint_pos[:, self.ids],
        0.14 * data.joint_vel[:, self.ids],
        0.6 * data.projected_gravity_b[:, :2],
      ),
      dim=1,
    )
    feature = feature.unsqueeze(0) / self.scales.unsqueeze(1)
    distance = (
      feature.square().sum(2, keepdim=True)
      + self.centers2
      - 2 * torch.bmm(feature, self.centers.transpose(1, 2))
    )
    best = distance.min(dim=2).values.gather(0, direction.unsqueeze(0)).squeeze(0)
    score = torch.exp(-best.clamp(min=0) / 45.0) * ((speed >= 0.30) | turning)
    if require_progress:
      actual_v = data.root_link_lin_vel_b[:, :2]
      actual_wz = data.root_link_ang_vel_b[:, 2]
      linear_progress = (actual_v * command[:, :2]).sum(1) / speed.square().clamp(
        min=0.09
      )
      turn_progress = actual_wz * yaw / yaw.square().clamp(min=0.36)
      progress = torch.where(turning, turn_progress, linear_progress).clamp(0.0, 1.0)
      score = score * progress.square()
    return score


def gait_phase(env):
  command = env.command_manager.get_command("twist")
  phase = (env.episode_length_buf + 2) * (env.step_dt * 2 * math.pi / 0.6)
  return torch.stack((phase.sin(), phase.cos()), dim=1) * (
    command.norm(dim=1, keepdim=True) >= 0.1
  )


def apply_unitree_deployment(cfg, path: Path):
  from .footwork import JOINTS

  deployment = yaml.safe_load((path / "deploy.yaml").read_text())
  assert deployment["joint_ids_map"] == list(range(29))
  assert math.isclose(deployment["step_dt"], cfg.decimation * cfg.sim.mujoco.timestep)
  positions = deployment["default_joint_pos"]
  scales = deployment["actions"]["JointPositionAction"]["scale"]
  names = [name + "_joint" for name in JOINTS]
  robot = cfg.scene.entities["robot"]
  robot.init_state = replace(
    robot.init_state,
    pos=(0.0, 0.0, 0.8),
    joint_pos=dict(zip(names, positions, strict=True)),
  )
  cfg.actions["joint_pos"].scale = dict(zip(names, scales, strict=True))
  cfg.events["reset_base"].params["pose_range"]["z"] = (-0.006, 0.012)
  for group in ("actor", "critic"):
    cfg.observations[group].terms["gait_phase"] = ObservationTermCfg(func=gait_phase)
  return cfg


@torch.no_grad()
def initialize_unitree_actor(actor, path: Path):
  import onnx
  import onnxruntime as ort
  from onnx import numpy_helper

  model = onnx.load(path)
  initializers = {
    node.name: numpy_helper.to_array(node).copy() for node in model.graph.initializer
  }
  layers = [
    layer for layer in actor.mlp.modules() if isinstance(layer, torch.nn.Linear)
  ]
  assert layers[0].in_features == 101 and layers[-1].out_features == 29
  # Teacher order is gyro, gravity, command, phase, joint position, joint velocity, last action.
  source_order = [*range(3, 9), *range(96, 101), *range(9, 96)]
  device = layers[0].weight.device
  normalization = actor.obs_normalizer
  div = next(node.input[1] for node in model.graph.node if node.op_type == "Div")
  normalization._mean[:, source_order] = torch.as_tensor(
    initializers["obs_normalizer._mean"], device=device
  )
  std = torch.as_tensor(initializers[div], device=device) - normalization.eps
  normalization._std[:, source_order] = std
  normalization._var[:, source_order] = std.square()
  normalization.until = 0
  for index, layer in enumerate(layers):
    weight = torch.as_tensor(initializers[f"mlp.{2 * index}.weight"], device=device)
    layer.bias.copy_(
      torch.as_tensor(initializers[f"mlp.{2 * index}.bias"], device=device)
    )
    if index == 0:
      layer.weight.zero_()
      layer.weight[:, source_order] = weight
    else:
      layer.weight.copy_(weight)
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  reference = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
  samples = np.random.default_rng(29101).normal(0, 0.12, (16, 101)).astype(np.float32)
  expected = np.concatenate(
    [reference.run(None, {"obs": row[None, source_order]})[0] for row in samples]
  )
  # Compare at FP32 on CPU since the GPU training path can use TF32 matmuls.
  actual = (
    copy.deepcopy(actor.mlp)
    .cpu()(copy.deepcopy(normalization).cpu()(torch.from_numpy(samples)))
    .numpy()
  )
  np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=5e-5)
  print(
    f"Unitree warm start validated against ONNX, max difference {np.max(np.abs(actual - expected)):.3g}",
    flush=True,
  )


def config(
  num_envs: int,
  seed: int,
  *,
  play: bool = False,
  balance: bool = False,
  teacher: Path | None = None,
):
  cfg = unitree_g1_flat_env_cfg(play=play)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  cfg.episode_length_s = 9.0
  cmd = cfg.commands["twist"]
  cmd.resampling_time_range = (0.8, 1.8)
  cmd.rel_standing_envs = 0.18
  cmd.rel_heading_envs = 0.20
  cmd.rel_world_envs = 0.25
  cmd.rel_forward_envs = 0.22
  if not play:
    for axis, bounds in (
      ("lin_vel_x", (-0.9, 1.2)),
      ("lin_vel_y", (-0.65, 0.65)),
      ("ang_vel_z", (-0.8, 0.8)),
    ):
      setattr(cmd.ranges, axis, bounds)
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      dict(
        step=0, lin_vel_x=(-0.9, 1.2), lin_vel_y=(-0.65, 0.65), ang_vel_z=(-0.8, 0.8)
      ),
      dict(
        step=80 * 24,
        lin_vel_x=(-1.2, 1.8),
        lin_vel_y=(-0.95, 0.95),
        ang_vel_z=(-1.1, 1.1),
      ),
      dict(
        step=160 * 24,
        lin_vel_x=(-1.5, 2.5),
        lin_vel_y=(-1.25, 1.25),
        ang_vel_z=(-1.4, 1.4),
      ),
    ]
    cfg.events["foot_friction"].params["ranges"] = (0.6, 1.15)
  cfg.rewards["track_linear_velocity"].weight = 3.0
  cfg.rewards["track_linear_velocity"].params["std"] = 0.60
  cfg.rewards["track_angular_velocity"].weight = 1.5
  cfg.rewards["pose"].weight = 0.55
  cfg.rewards["foot_slip"].weight = -0.55
  cfg.rewards["air_time"].weight = 0.65
  cfg.rewards["air_time"].params["command_threshold"] = 1.4
  if balance and not play:
    cmd.ranges.lin_vel_x = (-0.65, 1.1)
    cmd.ranges.lin_vel_y = (-0.55, 0.55)
    cmd.ranges.ang_vel_z = (-0.65, 0.65)
    cmd.resampling_time_range = (1.0, 2.8)
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      dict(
        step=0, lin_vel_x=(-0.65, 1.1), lin_vel_y=(-0.55, 0.55), ang_vel_z=(-0.65, 0.65)
      ),
      dict(
        step=220 * 24,
        lin_vel_x=(-1.0, 1.65),
        lin_vel_y=(-0.8, 0.8),
        ang_vel_z=(-0.95, 0.95),
      ),
      dict(
        step=500 * 24,
        lin_vel_x=(-1.25, 2.05),
        lin_vel_y=(-1.05, 1.05),
        ang_vel_z=(-1.2, 1.2),
      ),
      dict(
        step=730 * 24,
        lin_vel_x=(-1.5, 2.5),
        lin_vel_y=(-1.25, 1.25),
        ang_vel_z=(-1.4, 1.4),
      ),
    ]
    cfg.sim.mujoco.iterations = 24
    cfg.sim.mujoco.ls_iterations = 32
    cfg.events["push_robot"].interval_range_s = (2.5, 5.0)
    cfg.events["push_robot"].params["velocity_range"] = {
      "x": (-0.3, 0.3),
      "y": (-0.3, 0.3),
      "yaw": (-0.3, 0.3),
    }
    # Retain a reward gradient after large command changes and allow vertical
    # motion during running. Body tilt, collisions and foot impacts have costs.
    cfg.rewards["track_linear_velocity"] = RewardTermCfg(
      func=track_planar_twist, weight=3.0, params={"command_name": "twist"}
    )
    cfg.rewards["fell_over"] = RewardTermCfg(func=mdp.is_terminated, weight=-35.0)
    cfg.rewards["body_ang_vel"].weight = -0.025
    cfg.rewards["angular_momentum"].weight = -0.005
  if teacher is not None:
    apply_unitree_deployment(cfg, teacher)
    if not play:
      cfg.rewards["track_linear_velocity"].weight = 5.0
      cfg.rewards["pose"].weight = 0.3
      cfg.rewards["fell_over"].weight = -12.0
      cfg.rewards["foot_slip"].weight = -0.25
      cfg.commands["twist"].rel_standing_envs = 0.10
  return cfg


def runner_config(seed: int):
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.seed = seed
  cfg.logger = "tensorboard"
  cfg.upload_model = False
  cfg.save_interval = 40
  return cfg


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.velocity.rl.runner import VelocityOnPolicyRunner
  from mjlab.utils.torch import configure_torch_backends

  class AgilityRunner(VelocityOnPolicyRunner):
    @staticmethod
    def _get_export_paths(checkpoint_path):
      output = Path(checkpoint_path).with_suffix(".onnx")
      return output.parent, output.name, output

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--envs", type=int, default=2048)
  parser.add_argument("--iterations", type=int, default=320)
  parser.add_argument("--seed", type=int, default=120617)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--resume", type=Path)
  parser.add_argument(
    "--balance",
    action="store_true",
    help="Train with a slower command curriculum and balance shaping",
  )
  parser.add_argument(
    "--motion-prior",
    type=Path,
    help="Use an offline PHUMA prior as a reward during physical PPO",
  )
  parser.add_argument(
    "--unitree-teacher",
    type=Path,
    help="Use the official policy.onnx and deploy.yaml to seed the actor",
  )
  parser.add_argument(
    "--transitions",
    action="store_true",
    help="Learn braking and reversal from an already moving state and reward airborne running transfers",
  )
  parser.add_argument(
    "--prior-requires-progress",
    action="store_true",
    help="Scale the motion prior by achieved speed in the requested direction",
  )
  parser.add_argument(
    "--sprint",
    action="store_true",
    help="Train a forward running specialist with short alternating flight phases",
  )
  parser.add_argument(
    "--sole-contact-slip",
    action="store_true",
    help="Penalize ground-relative sole speed under load and shortly before impact",
  )
  parser.add_argument(
    "--landing-impact",
    action="store_true",
    help="Penalize peak landing load across all physics substeps",
  )
  parser.add_argument(
    "--sole-endpoints",
    action="store_true",
    help="Penalize actual sole sliding at both ends of a flight at physics frequency",
  )
  parser.add_argument(
    "--mixed-agility",
    action="store_true",
    help="Retain high-speed forward exposure while learning lateral movement and transitions",
  )
  parser.add_argument(
    "--landing-window",
    action="store_true",
    help="Limit force peaks for 50 ms following an actual touchdown",
  )
  parser.add_argument(
    "--reverse-drill",
    action="store_true",
    help="Emphasize real world-frame displacement after a single-support reversal",
  )
  parser.add_argument(
    "--reversal-load",
    action="store_true",
    help="Track the first 50 ms of every loaded step during an actual reversal",
  )
  parser.add_argument(
    "--live-reset-bank",
    type=Path,
    help="Start selected episodes at recorded physical sprint states",
  )
  parser.add_argument("--live-reset-fraction", type=float, default=0.5)
  parser.add_argument(
    "--episode-seconds",
    type=float,
    help="Set a shorter physical episode horizon for transition practice",
  )
  parser.add_argument(
    "--live-reset-branches",
    nargs="+",
    choices=("lateral", "reverse", "stop"),
    default=("lateral", "reverse"),
  )
  args = parser.parse_args()
  if min(args.iterations, args.envs) < 1:
    parser.error("Positive environment and iteration counts required")
  if args.unitree_teacher and not args.balance:
    parser.error("The Unitree warm start requires --balance")
  if args.landing_impact and not args.sole_contact_slip:
    parser.error("Landing impact needs the contact sensors from --sole-contact-slip")
  if args.sole_endpoints and not args.sole_contact_slip:
    parser.error("Flight endpoints need the contact sensors from --sole-contact-slip")
  if args.sprint and args.mixed_agility:
    parser.error("Choose one command distribution: --sprint or --mixed-agility")
  if args.reverse_drill and (args.sprint or args.mixed_agility):
    parser.error("Choose --reverse-drill as a separate command distribution")
  if args.landing_window and not args.sole_endpoints:
    parser.error("The landing window needs endpoint detection from --sole-endpoints")
  if args.reversal_load and not (args.reverse_drill and args.sole_endpoints):
    parser.error("Reversal load needs --reverse-drill and --sole-endpoints")
  if args.live_reset_bank and not args.unitree_teacher:
    parser.error("Live cue states require the matching Unitree deployment")
  if args.episode_seconds is not None and (
    not math.isfinite(args.episode_seconds) or args.episode_seconds <= 0
  ):
    parser.error("Episode seconds must be positive and finite")
  args.out.mkdir(exist_ok=True, parents=True)
  if any(args.out.iterdir()):
    parser.error("Use a fresh output directory to preserve all checkpoints")
  configure_torch_backends()
  env_cfg = config(
    args.envs, args.seed, balance=args.balance, teacher=args.unitree_teacher
  )
  if args.episode_seconds is not None:
    env_cfg.episode_length_s = args.episode_seconds
  runner_cfg = runner_config(args.seed)
  if args.balance:
    runner_cfg.actor.distribution_cfg["init_std"] = 0.35
    runner_cfg.algorithm.entropy_coef = 0.003
  if args.unitree_teacher:
    runner_cfg.actor.distribution_cfg["init_std"] = 0.2
    runner_cfg.algorithm.learning_rate = 2.0e-4
    runner_cfg.algorithm.schedule = "fixed"
  if args.motion_prior:
    env_cfg.rewards["motion_prior"] = RewardTermCfg(
      func=LocomotionPrior,
      weight=0.5,
      params={
        "path": str(args.motion_prior.resolve()),
        "command_name": "twist",
        "require_progress": args.prior_requires_progress,
      },
    )
  if args.transitions or args.mixed_agility or args.reverse_drill:
    from .agility_transition import (
      AlternatingFlight,
      TransitionVelocityCommandCfg,
      reversal_progress,
      transition_speed_error,
    )

    cmd = TransitionVelocityCommandCfg.from_uniform(env_cfg.commands["twist"])
    cmd.resampling_time_range = (1.25, 2.15)
    if args.mixed_agility:
      cmd.sprint_fraction = 0.58
      cmd.lateral_fraction = 0.23
      cmd.rel_standing_envs = 0.12
      cmd.resampling_time_range = (1.65, 2.8)
    if args.reverse_drill:
      cmd.reversal_drill = True
      cmd.reverse_fraction = 0.68
      cmd.sprint_fraction = 0.51
      cmd.lateral_fraction = 0.36
      cmd.forward_approach_range = (1.1, 1.8)
      cmd.rel_standing_envs = 0.08
      cmd.resampling_time_range = (1.4, 2.3)
    env_cfg.commands["twist"] = cmd
    params = {"command_name": "twist"}
    env_cfg.rewards["transition_speed"] = RewardTermCfg(
      func=transition_speed_error, weight=-1.8, params=params
    )
    env_cfg.rewards["alternating_flight"] = RewardTermCfg(
      func=AlternatingFlight, weight=6.0, params=params
    )
    if args.reverse_drill:
      env_cfg.rewards["reversal_progress"] = RewardTermCfg(
        func=reversal_progress, weight=4.5, params=params
      )
  if args.resume and (
    args.motion_prior or args.transitions or args.mixed_agility or args.reverse_drill
  ):
    # Continue at the mature command range while collecting fresh experience.
    stages = env_cfg.curriculum["command_vel"].params["velocity_stages"]
    stages[:] = [dict(stages[-1], step=0)]
  if args.sprint or args.mixed_agility:
    from .agility_transition import AlternatingFlight, sprint_support

    cmd = env_cfg.commands["twist"]
    if args.sprint:
      cmd.rel_forward_envs = 1.0
      cmd.rel_standing_envs = 0.15
      cmd.resampling_time_range = (1.8, 3.2)
      cmd.ranges.lin_vel_x = (1.55, 2.65)
      env_cfg.curriculum.clear()
    params = {"command_name": "twist"}
    env_cfg.rewards["sprint_support"] = RewardTermCfg(
      func=sprint_support, weight=2.4, params=params
    )
    env_cfg.rewards["alternating_flight"] = RewardTermCfg(
      func=AlternatingFlight, weight=9.0, params=params
    )
  if args.sole_contact_slip:
    from mjlab.sensor import ContactMatch, ContactSensorCfg

    from .agility_transition import SoleContactSlip, landing_shock

    sensor = ContactSensorCfg(
      name="loaded_sole_points",
      primary=ContactMatch(
        mode="body", pattern="(left|right)_ankle_roll_link", entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force", "pos"),
      reduce="maxforce",
      num_slots=4,
      history_length=env_cfg.decimation if args.landing_impact else 0,
    )
    env_cfg.scene.sensors = (*env_cfg.scene.sensors, sensor)
    env_cfg.rewards["sole_contact_slip"] = RewardTermCfg(
      func=SoleContactSlip, weight=-5.0, params={"sensor_name": sensor.name}
    )
    if args.landing_impact:
      env_cfg.rewards["landing_shock"] = RewardTermCfg(
        func=landing_shock, weight=-1.75, params={"sensor_name": sensor.name}
      )
    if args.sole_endpoints:
      from mjlab.managers import MetricsTermCfg

      from .agility_transition import (
        ContactEndpointHistory,
        consume_landing_load_cost,
        consume_sole_endpoint_cost,
      )

      env_cfg.metrics["sole_endpoints"] = MetricsTermCfg(
        func=ContactEndpointHistory,
        params={
          "sensor_name": sensor.name,
          "landing_window": args.landing_window,
          "reversal_load": args.reversal_load,
        },
        per_substep=True,
      )
      env_cfg.rewards["sole_endpoints"] = RewardTermCfg(
        func=consume_sole_endpoint_cost, weight=-9.0
      )
      if args.landing_window or args.reversal_load:
        env_cfg.rewards["post_touchdown_load"] = RewardTermCfg(
          func=consume_landing_load_cost, weight=-1.5
        )
  runner_cfg.max_iterations = args.iterations
  if args.live_reset_bank:
    from .agility_live_reset import LiveResetEnv, live_gait_phase

    for group in ("actor", "critic"):
      env_cfg.observations[group].terms["gait_phase"].func = live_gait_phase
  dump_yaml(args.out / "params/env.yaml", asdict(env_cfg))
  dump_yaml(args.out / "params/agent.yaml", asdict(runner_cfg))
  dump_yaml(
    args.out / "params/run.yaml",
    dict(
      seed=args.seed,
      num_envs=args.envs,
      iterations=args.iterations,
      steps_per_env_per_iteration=runner_cfg.num_steps_per_env,
      resume=str(args.resume.resolve()) if args.resume else None,
      unitree_teacher=str(args.unitree_teacher.resolve())
      if args.unitree_teacher
      else None,
      motion_prior=str(args.motion_prior.resolve()) if args.motion_prior else None,
      transitions=args.transitions,
      prior_requires_progress=args.prior_requires_progress,
      sprint=args.sprint,
      sole_contact_slip=args.sole_contact_slip,
      landing_impact=args.landing_impact,
      sole_endpoints=args.sole_endpoints,
      mixed_agility=args.mixed_agility,
      landing_window=args.landing_window,
      reverse_drill=args.reverse_drill,
      reversal_load=args.reversal_load,
      live_reset_bank=str(args.live_reset_bank.resolve())
      if args.live_reset_bank
      else None,
      live_reset_fraction=args.live_reset_fraction if args.live_reset_bank else None,
      live_reset_branches=list(args.live_reset_branches)
      if args.live_reset_bank
      else None,
      episode_seconds=env_cfg.episode_length_s,
    ),
  )
  if args.live_reset_bank:
    env = LiveResetEnv(
      env_cfg,
      device=args.device,
      bank_path=args.live_reset_bank,
      reset_probability=args.live_reset_fraction,
      branches=tuple(args.live_reset_branches),
    )
  else:
    env = ManagerBasedRlEnv(env_cfg, device=args.device)
  try:
    wrapped = RslRlVecEnvWrapper(env, clip_actions=runner_cfg.clip_actions)
    runner = AgilityRunner(wrapped, asdict(runner_cfg), str(args.out), args.device)
    if args.resume:
      runner.load(str(args.resume), map_location=args.device)
    if args.unitree_teacher:
      actor = runner.alg.get_policy()
      actor.obs_normalizer.until = 0
      if not args.resume:
        initialize_unitree_actor(actor, args.unitree_teacher / "policy.onnx")
    runner.learn(
      num_learning_iterations=args.iterations,
      init_at_random_ep_len=not args.live_reset_bank,
    )
  finally:
    env.close()


if __name__ == "__main__":
  main()
