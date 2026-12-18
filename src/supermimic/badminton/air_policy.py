"""Episode-level policy search for a physical G1 airborne overhead stroke."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .footwork import WEIGHTS


class AirPolicy(nn.Module):
  def __init__(self):
    super().__init__()
    self.role_mean = nn.Parameter(torch.zeros(2, 6))
    self.context = nn.Sequential(nn.Linear(7, 48), nn.Tanh(), nn.Linear(48, 6))
    nn.init.zeros_(self.context[-1].weight)
    nn.init.zeros_(self.context[-1].bias)

  def forward(self, x, role):
    return self.role_mean[role] + 0.65 * self.context(x).tanh()

  @classmethod
  def load(cls, path, device):
    mdl = cls().to(device)
    mdl.load_state_dict(
      torch.load(path, map_location=device, weights_only=True)["model"]
    )
    return mdl.eval()

  @staticmethod
  def observation(states, role):
    from .power_rl import stack_sides

    b = stack_sides(states, "ball_pos")
    v = stack_sides(states, "ball_vel")
    p = stack_sides(states, "root_xy")
    sign = 1 - 2 * role
    # Mirrored shots share a reference relative to the pelvis.
    return torch.stack(
      (
        (sign * (b[:, 0] - p[:, 0]) - 3.1) * 3,
        (b[:, 1] - p[:, 1] - 0.34) * 5,
        (b[:, 2] - 2.18) * 4,
        (sign * v[:, 0] + 6.2) * 1.5,
        v[:, 1] * 2,
        (v[:, 2] - 3.0) * 2,
        sign,
      ),
      1,
    ).clamp(-4, 4)

  @staticmethod
  def apply_targets(targets, t, role, parameters):
    # A smooth contact window keeps the preparation and landing under the full
    # body's ongoing controller. Pitch/roll offsets are mirrored by racket hand.
    u = parameters.clamp(-2.5, 2.5)
    left = role == 0
    x = (t - 0.65)[:, None]
    gate = ((t - 0.41) / 0.13).clamp(0, 1) * ((0.89 - t) / 0.14).clamp(0, 1)
    scale = ((x + 0.033) / 0.085).clamp(-1.1, 1.1)[:, 0]
    correction = torch.zeros(len(t), 7, device=t.device)
    mirror = 1.0 - 2.0 * role
    correction[:, 0] = 0.17 * u[:, 0] - 0.26 * u[:, 4] * scale
    correction[:, 1] = 0.14 * u[:, 3] * mirror
    correction[:, 3] = 0.24 * u[:, 1] + 0.18 * u[:, 4] * scale
    correction[:, 4] = 0.19 * u[:, 5] * mirror
    correction[:, 5] = 0.34 * u[:, 2] + 0.40 * u[:, 4] * scale
    correction *= gate[:, None]
    targets[:, 15:22] += correction * left[:, None]
    targets[:, 22:29] += correction * (~left)[:, None]
    return targets


def main():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.termination_manager import TerminationTermCfg

  from .power_court import athletic_end, numerical_failure, prepared_serve
  from .power_rl import PlayerController, PlayerNetwork, stack_sides
  from .power_task import make_power_cfg

  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--weights", required=True, type=Path)
  ap.add_argument("--out", type=Path, default=WEIGHTS.parent / "power_air")
  ap.add_argument("--courts", type=int, default=512)
  ap.add_argument("--rounds", type=int, default=64)
  ap.add_argument("--seed", type=int, default=58831)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  ck = torch.load(args.weights, map_location="cpu", weights_only=True)
  torch.manual_seed(args.seed)
  torch.set_num_threads(1)
  cfg = make_power_cfg(
    skill="smash",
    players=2,
    num_envs=args.courts,
    physics_dt=0.0005,
    episode_length_s=2.8,
  )
  cfg.terminations["physical_end"].func = athletic_end
  cfg.terminations["numerical"] = TerminationTermCfg(func=numerical_failure)
  cfg.events["serve"].func = prepared_serve
  env = ManagerBasedRlEnv(cfg, device=args.device)
  ctl = PlayerController(env, Path(ck["profiles"]), True)
  model = PlayerNetwork(ck["input_dim"]).to(args.device)
  model.load_state_dict(ck["network"], strict=False)
  model.eval()
  actor = AirPolicy().to(args.device)
  opt = torch.optim.Adam(actor.context.parameters(), lr=0.001)
  sigma = torch.full((2, 6), 0.82, device=args.device)
  best = -1.0e6
  with (args.out / "progress.jsonl").open("w") as history:
    for iteration in range(args.rounds):
      evaluate = iteration % 5 == 0 or iteration + 1 == args.rounds
      # Validation uses a fixed set of distinct feeds. Physical evaluation of
      # the chosen checkpoint later uses other seeds and the full sensor log.
      env.reset(seed=831119 if evaluate else args.seed + iteration)
      ctl.after(torch.ones(args.courts, device=args.device, dtype=torch.bool))
      with torch.no_grad():
        states, inp = ctl.state()
        side = stack_sides(states, "receiving").reshape(2, args.courts)[1].long()
        row = torch.arange(args.courts, device=args.device)
        ids = side * args.courts + row
        features = actor.observation(states, ctl.role)[ids]
        mu = actor(features, side)
        sample = mu if evaluate else mu + torch.randn_like(mu) * sigma[side]
        selected = torch.zeros(2 * args.courts, 6, device=args.device)
        selected[ids] = sample
        ctl.active_air = selected
        live = torch.ones(args.courts, device=args.device, dtype=torch.bool)
        result = torch.zeros(args.courts, 9, device=args.device)
        for _ in range(env.max_episode_length + 1):
          a, f, z, *_ = model.decide(*inp, deterministic=True)
          cmds = ctl.drive(states, a, f, z)
          _, _, term, trunc, _ = env.step(cmds)
          done = term | trunc
          m = env.scene["power"].data.last_metrics
          metrics = torch.stack(
            [
              m[k][row, side]
              for k in (
                "air_hits",
                "legal_returns",
                "power_smash_crossings",
                "smash_landed_in",
                "complete_smash_recoveries",
                "release_speed",
                "release_vz",
                "max_clearance",
                "fallen",
              )
            ],
            1,
          )
          result = torch.where((live & done)[:, None], metrics, result)
          live &= ~done
          if not live.any():
            break
          ctl.after(done)
          states, inp = ctl.state()
        air, clear, strong, inb, recover, speed, vz, clearance, fall = torch.nan_to_num(
          result
        ).T
        quality = (
          air
          * (
            0.20
            + 0.85 * clear
            + clear
            * ((-vz / 1.6).clamp(-1, 1.8) + 0.5 * ((speed - 11) / 5).clamp(-0.6, 1.4))
          )
          + 2.5 * strong
          + 1.7 * inb
          + 3.0 * recover
          - 0.75 * fall
        )
        rec = {
          "round": iteration + 1,
          "validation": evaluate,
          "courts": args.courts,
          "air_hits": int(air.sum()),
          "clears": int(clear.sum()),
          "power": int(strong.sum()),
          "inbounds_smashes": int(inb.sum()),
          "complete": int(recover.sum()),
          "reward": float(quality.mean()),
          "sigma": float(sigma.mean()),
        }
        print(json.dumps(rec), file=history, flush=True)
        if evaluate or iteration % 5 == 1:
          print(json.dumps(rec), flush=True)
        if evaluate and rec["reward"] > best:
          best = rec["reward"]
          path = args.out / "air.pt"
          torch.save(
            dict(
              model=actor.state_dict(),
              round=iteration + 1,
              base_iteration=ck["iteration"],
              metrics=rec,
            ),
            path.with_suffix(".tmp"),
          )
          path.with_suffix(".tmp").replace(path)
      if not evaluate:
        elites = torch.zeros_like(side, dtype=torch.bool)
        for i in range(2):
          mask = side == i
          elite = mask & (quality >= quality[mask].quantile(0.88))
          elites |= elite
          if elite.any():
            with torch.no_grad():
              centre = (
                sample[elite] - 0.65 * actor.context(features[elite]).tanh()
              ).mean(0)
              actor.role_mean[i].lerp_(centre.clamp(-1.9, 1.9), 0.27)
              sigma[i].lerp_(
                sample[elite].std(0, unbiased=False).clamp(0.26, 1.0), 0.09
              )
        pred = actor(features, side)
        # Terminal rewards select conditional elite examples and shape the shared
        # mean across contexts, while exploration is estimated per handedness.
        advantage = (quality - quality.mean()) / quality.std().clamp_min(0.1)
        loss = (pred[elites] - sample[elites]).square().mean() + 0.16 * (
          (pred - sample).square().mean(1) * advantage
        ).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.context.parameters(), 1.0)
        opt.step()
  env.close()


if __name__ == "__main__":
  main()
