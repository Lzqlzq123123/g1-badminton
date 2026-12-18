"""Evaluate fixed weights on seeded, full serves and report physical events."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import supermimic.tasks  # noqa: F401
from supermimic.badminton.registry import BADMINTON_TASKS


@torch.inference_mode()
def evaluate(task, checkpoint, episodes, courts, seed, device):
  if episodes < 1 or courts < 1:
    raise ValueError("episodes and courts must be positive")
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = min(courts, episodes)
  cfg.seed, cfg.auto_reset = seed, False
  agent = load_rl_cfg(task)
  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner_type = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_type(wrapped, asdict(agent), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
    policy = runner.get_inference_policy(device)
    obs = wrapped.get_observations()
    stats = env.scene["rally"].data
    n = cfg.scene.num_envs
    # Allocate trial IDs at launch. Faster failures cannot displace longer rallies.
    trial = torch.arange(n, device=device)
    next_id = n
    rows = []
    while len(rows) < episodes:
      obs, _, done, _ = wrapped.step(policy(obs))
      ended = done.nonzero().flatten()
      if len(ended) == 0:
        continue
      keep = ended[trial[ended] < episodes]
      samples = torch.stack(
        (stats.hits[keep], stats.returns[keep], stats.landed_in[keep]), dim=1
      )
      rows.extend(samples.cpu().tolist())
      trial[ended] = torch.arange(next_id, next_id + len(ended), device=device)
      next_id += len(ended)
      env.reset(env_ids=ended)
      obs = wrapped.get_observations()
  finally:
    env.close()
  hits, crossings, landings = torch.tensor(rows).T
  return {
    "task": task,
    "checkpoint": str(checkpoint),
    "seed": seed,
    "full_serves": episodes,
    "episodes_with_racket_hit": (hits > 0).sum().item(),
    "episodes_with_two_alternating_racket_hits": (hits >= 2).sum().item(),
    "episodes_with_return_over_net": (crossings > 0).sum().item(),
    "episodes_with_two_returns_over_net": (crossings >= 2).sum().item(),
    "episodes_with_in_bounds_landing_after_return": landings.sum().item(),
    "mean_returns_over_net": crossings.float().mean().item(),
    "best_returns_over_net": crossings.max().item(),
    "episodes_with_five_returns": (crossings >= 5).sum().item(),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("task", choices=BADMINTON_TASKS)
  parser.add_argument("--checkpoint", required=True, type=Path)
  parser.add_argument("--episodes", type=int, default=64)
  parser.add_argument("--courts", type=int, default=32)
  parser.add_argument("--seed", type=int, default=731)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  print(json.dumps(evaluate(**vars(args)), indent=2))


if __name__ == "__main__":
  main()
