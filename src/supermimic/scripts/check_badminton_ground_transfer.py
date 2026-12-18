"""Paired GPU rally starts for production, hint/phase and stroke/posture ablations."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from supermimic.badminton import power_court, power_rl
from supermimic.badminton.footwork import WEIGHTS
from supermimic.badminton.ground_motor import GroundPlan
from supermimic.badminton.ground_student import DEFAULT_STUDENT
from supermimic.badminton.power_rl import PlayerController, PlayerNetwork
from supermimic.badminton.power_task import make_power_cfg

MODES = (
  "production",
  "hint_and_phase",
  "native_outgoing",
  "native_outgoing_half_residual",
)


def digest(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(checkpoint, output, n, seed, device):
  sources = {m.__name__: digest(m.__file__) for m in (power_rl, power_court)}
  torch.manual_seed(seed)
  cfg = make_power_cfg(
    skill="rally",
    players=2,
    num_envs=n * len(MODES),
    physics_dt=0.001,
    episode_length_s=4,
  )
  cfg.seed = seed
  env = ManagerBasedRlEnv(cfg, device=device)
  saved = torch.load(checkpoint, map_location=device, weights_only=True)
  actor = PlayerNetwork(saved["input_dim"]).to(device)
  actor.load_state_dict(saved["network"])
  actor.eval()
  total = env.num_envs
  ctl = PlayerController(
    env, WEIGHTS.parent / "athletes_intent", True, DEFAULT_STUDENT, 0.42
  )
  env.reset(seed=seed)
  metrics = env.scene["power"].data
  data = env.sim.data
  # Replicate a single random reset in each cohort before the first physics step.
  for tensor in (data.qpos, data.qvel, metrics.court, metrics.values, metrics.skills):
    tensor[:] = tensor[:n].clone().repeat((len(MODES),) + (1,) * (tensor.ndim - 1))
  env.sim.forward()
  group = (torch.arange(total, device=device) // n).repeat(2)
  side = ctl.role
  initial = metrics.court[:, 0].long().clone()
  receiver = side == initial.repeat(2)
  live = torch.ones(total, device=device, dtype=torch.bool)
  first_hint = None
  ground = ctl.ground.direct
  out_speed = torch.zeros(2 * total, device=device)

  def test_plan(*args, **kwargs):
    nonlocal first_hint, out_speed
    args = list(args)
    point = args[3]
    sign = args[9]
    native = torch.stack(
      (sign * 9.1, 2 * (0.46 - point[:, 1]), 4.8 - 0.7 * (point[:, 2] - 1.26)), 1
    )
    args[5] = torch.where((group >= 2)[:, None], native, args[5])
    args[8] = torch.where(
      (group >= 2)[:, None],
      torch.stack((sign * 2.05, torch.full_like(sign, 0.46)), 1),
      args[8],
    )
    out_speed = args[5].norm(dim=1)
    plans = ground(*args, **kwargs)
    if first_hint is None:
      first_hint = plans.ik.clone()
      return plans
    hinted = ground(*args, **(kwargs | {"hint": first_hint}))
    return GroundPlan(
      *(
        torch.where((group == 1).reshape((-1,) + (1,) * (v.ndim - 1)), h, v)
        for v, h in zip(plans, hinted, strict=True)
      )
    )

  ctl.ground.direct = test_plan
  attempts = torch.zeros_like(receiver)
  jump_attempts = torch.zeros_like(receiver)
  ball_speed = torch.zeros_like(out_speed)
  residual = torch.zeros_like(out_speed)
  hits = torch.zeros(total, device=device)
  coups = torch.zeros_like(hits)
  falls = torch.zeros_like(hits)
  had = torch.zeros_like(live)
  maximum = torch.zeros_like(hits)
  with torch.inference_mode():
    for _ in range(200):
      states, inp = ctl.state()
      action, family, zone, *_ = actor.decide(*inp, deterministic=True)
      action = torch.where((group == 3)[:, None], 0.5 * action, action)
      prev = ctl.ground_lock.clone()
      ctl.ground_lock &= ~(
        (group == 1) & (ctl.flight[:, 0] > 0.115) & (ctl.ground_time > 0.115)
      )
      ctrl = ctl.drive(states, action, family, zone)
      entered = receiver & live.repeat(2) & ~prev & ctl.ground_lock & ~had.repeat(2)
      jump_attempts |= receiver & live.repeat(2) & (ctl.jump >= 0) & ~had.repeat(2)
      attempts |= entered
      ball_speed = torch.where(entered, out_speed, ball_speed)
      residual = torch.where(
        entered,
        (action[:, 15:29].tanh() * ctl.motor.residual_scale[15:]).abs().mean(1),
        residual,
      )
      _, _, term, trunc, _ = env.step(ctrl)
      observed = metrics.last_metrics
      rows = torch.arange(total, device=device)
      for aggregate, name in (
        (hits, "hits"),
        (coups, "legal_returns"),
        (falls, "fallen"),
      ):
        now = observed[name][rows, initial]
        aggregate.copy_(torch.where(live, torch.maximum(aggregate, now), aggregate))
      maximum = torch.where(
        live, torch.maximum(maximum, observed["hits"].sum(dim=1)), maximum
      )
      had |= hits > 0
      done = term | trunc
      live &= ~done
      ctl.after(done)
      if not torch.any(live):
        break
  result = dict(
    checkpoint=str(checkpoint),
    checkpoint_sha256=digest(checkpoint),
    seed=seed,
    source_sha256_at_start=sources,
    metric="first receiver's full 4s episode, paired initial physical states",
    variants={},
  )
  for i, name in enumerate(MODES):
    rows = slice(i * n, (i + 1) * n)
    measured = (group == i) & attempts
    result["variants"][name] = dict(
      courts=n,
      initial_players_with_hit=int((hits[rows] > 0).sum()),
      initial_players_with_return=int((coups[rows] > 0).sum()),
      max_consecutive_hits=int(maximum[rows].max()),
      two_contact_courts=int((maximum[rows] >= 2).sum()),
      fallen=int(falls[rows].sum()),
      ground_locks=int(measured.sum()),
      jump_attempts=int(((group == i) & jump_attempts).sum()),
      commanded_speed_mps=float(ball_speed[measured].mean()),
      arm_residual_mae_rad=float(residual[measured].mean()),
    )
  output.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))
  env.close()


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--courts-per-case", type=int, default=48)
  p.add_argument("--seed", type=int, default=983201)
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  audit(a.checkpoint, a.output, a.courts_per_case, a.seed, a.device)


if __name__ == "__main__":
  main()
