"""Treat two players on a shared physical court as two samples for one actor."""

from dataclasses import dataclass

import torch
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict


@dataclass
class RallyRunnerCfg(RslRlOnPolicyRunnerCfg):
  init_checkpoint: str | None = None
  """Initialize the actor and critic from a badminton reception checkpoint."""


def player_batch(obs):
  values = torch.stack((obs["actor"], obs["partner"]), dim=1).flatten(0, 1)
  return TensorDict({"actor": values}, batch_size=[values.shape[0]])


class SharedCourt(VecEnv):
  def __init__(self, court):
    self.court = court
    self.num_envs = 2 * court.num_envs
    self.num_actions = court.num_actions // 2
    self.device = court.device
    self.cfg = court.cfg
    self.max_episode_length = court.max_episode_length

  @property
  def unwrapped(self):
    return self.court.unwrapped

  @property
  def episode_length_buf(self):
    return self.court.episode_length_buf.repeat_interleave(2)

  @episode_length_buf.setter
  def episode_length_buf(self, value):
    self.court.episode_length_buf = value[::2].clone()

  def get_observations(self):
    return player_batch(self.court.get_observations())

  def step(self, actions):
    obs, rewards, dones, info = self.court.step(
      actions.reshape(self.court.num_envs, -1)
    )
    if "time_outs" in info:
      info = {**info, "time_outs": info["time_outs"].repeat_interleave(2)}
    return (
      player_batch(obs),
      rewards.repeat_interleave(2),
      dones.repeat_interleave(2),
      info,
    )


class SharedRallyRunner(MjlabOnPolicyRunner):
  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    super().__init__(SharedCourt(env), train_cfg, log_dir, device)
    checkpoint = train_cfg.get("init_checkpoint")
    if checkpoint and not train_cfg.get("resume"):
      OnPolicyRunner.load(
        self, checkpoint, load_cfg={"actor": True, "critic": True}, map_location=device
      )
      print(f"Initialized rally actor and critic from {checkpoint}")

  def get_inference_policy(self, device=None):
    actor = super().get_inference_policy(device)

    def both_players(obs):
      return actor(player_batch(obs)).reshape(obs.batch_size[0], -1)

    return both_players
