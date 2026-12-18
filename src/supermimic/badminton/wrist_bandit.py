"""One-stroke, goal-conditioned offline policy improvement using actual impact outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .wrist_placement import TARGETS, WRIST_SCALE, WristCourt, model_context

# Fixed probes span signed wrist coordinates. A single pre-impact calibration
# is shared by every target for this feed, with no changes to the rally state.
ANCHORS = [0, 2, 9, 18, 31, 46, 65, 84, 105]


def context(obs, calibration):
  base = model_context(obs, calibration[..., 0, :])
  other = np.clip(calibration[..., 1:, :], [-1, -1, -2, -4, -2, 0], [1, 1, 8, 4, 4, 6])
  return np.concatenate((base, other.reshape(*base.shape[:-1], -1)), axis=-1)


class Actor(nn.Module):
  def __init__(self, n):
    super().__init__()
    self.state = nn.Sequential(
      nn.Linear(n + 3, 160),
      nn.LayerNorm(160),
      nn.SiLU(),
      nn.Linear(160, 128),
      nn.SiLU(),
      nn.Linear(128, 64),
    )
    self.action = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64))

  def forward(self, x, goals, actions):
    return self.state(torch.cat((x, goals), 1)) @ self.action(actions).T / 2


def goal_features(target, high):
  return torch.cat(
    ((target[:, :1] - 3.6) / 1.8, target[:, 1:2] / 1.6, high[:, None].float()), 1
  )


def reward(results, targets, high):
  legal = results[:, :, 1]
  error = (results[:, :, 2:4] - targets[:, None]).norm(dim=-1)
  apex = (results[:, :, 5] - torch.where(high, 3.0, 2.05)[:, None]).abs()
  return torch.where(
    legal > 0.5,
    1.4 + 2.2 * torch.exp(-error.square() / 0.64) - 0.6 * error - 0.21 * apex,
    -3.0 - (1 - results[:, :, 0]),
  )


def train(args):
  torch.set_num_threads(1)
  torch.manual_seed(65507)
  data = [np.load(p) for p in args.samples]
  actions = data[0]["actions"]
  if not all(np.array_equal(z["actions"], actions) for z in data):
    raise ValueError("All shards must use the same motor commands in the same order")
  outcomes = np.concatenate([z["outcomes"] for z in data])
  obs = np.concatenate([z["obs"] for z in data])
  seeds = np.concatenate([z["seeds"] for z in data])
  if len(set(seeds)) != len(seeds):
    raise ValueError("Training shards contain overlapping feed seeds")

  def to(a):
    return torch.as_tensor(a, device=args.device, dtype=torch.float32)

  results = to(outcomes)
  u = to(actions / WRIST_SCALE)
  target_width, target_min = to([4.6, 4.0]), to([1.3, -2.0])
  output = {}
  for name, ids in [("direct", [0]), ("calibrated", ANCHORS)]:
    x = context(obs, outcomes[:, ids])
    mean = x.mean(0)
    std = np.maximum(0.055, x.std(0))
    z = to(np.clip((x - mean) / std, -8, 8))
    members = []
    for _ in range(3):
      actor = Actor(x.shape[1]).to(args.device)
      opt = torch.optim.AdamW(actor.parameters(), lr=0.0012, weight_decay=0.008)
      sampled = torch.randint(len(obs), (len(obs),), device=args.device)
      for _ in range(args.updates):
        i = sampled[torch.randint(len(obs), (160,), device=args.device)]
        t = torch.rand(160, 2, device=args.device) * target_width + target_min
        high = t[:, 0] > 3.5
        values = reward(results[i], t, high)
        # Full-information categorical policy update. The optimum of the
        # entropy-regularised one-step return is softmax(measured reward / T).
        target_pi = (values / 0.40).softmax(1)
        log_pi = actor(z[i], goal_features(t, high), u).log_softmax(1)
        loss = -(target_pi * log_pi).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 3)
        opt.step()
      members.append(actor.cpu().state_dict())
    output[name] = dict(
      mean=torch.tensor(mean), std=torch.tensor(std), members=members, calibration=ids
    )
  torch.save(
    dict(
      policies=output,
      actions=torch.tensor(actions),
      seeds=torch.tensor(seeds),
      samples=len(obs) * len(actions),
      legal=int(outcomes[:, :, 1].sum()),
      updates=args.updates,
    ),
    args.out,
  )
  print(len(obs), len(obs) * len(actions), int(outcomes[:, :, 1].sum()), flush=True)


class WristBandit:
  def __init__(self, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    self.actions = ck["actions"].numpy()
    self.seeds = ck["seeds"].tolist()
    self.parts = {}
    for key, part in ck["policies"].items():
      members = []
      for w in part["members"]:
        m = Actor(len(part["mean"]))
        m.load_state_dict(w)
        members.append(m.eval())
      self.parts[key] = (
        part["mean"].numpy(),
        part["std"].numpy(),
        part["calibration"],
        members,
      )

  @torch.inference_mode()
  def choose(self, obs, calib, target, mode):
    mean, std, idx, nets = self.parts[mode]
    x = context(obs, calib[: len(idx)])
    x = torch.as_tensor(np.clip((x - mean) / std, -8, 8), dtype=torch.float32)[None]
    t = torch.as_tensor(target, dtype=torch.float32)[None]
    g = goal_features(t, t[:, 0] > 3.5)
    a = torch.as_tensor(self.actions / WRIST_SCALE, dtype=torch.float32)
    scores = torch.stack([net(x, g, a).log_softmax(1) for net in nets]).mean(0)[0]
    return self.actions[int(scores.argmax())]


def evaluate(args):
  torch.set_num_threads(1)
  model = WristBandit(args.weights)
  lab = WristCourt(args.workers)
  rows = []
  try:
    for seed in range(args.seed, args.seed + args.feeds):
      if seed in model.seeds:
        raise ValueError("Seed already in training data")
      prepared = lab.setup(seed)
      calibration = lab.sample(prepared, model.actions[ANCHORS])
      base, _ = lab.capture(seed, np.zeros(6), TARGETS[0])
      cache = {}
      for n, t in enumerate(TARGETS):
        row = {"seed": seed, "target_id": n}
        for name in ["direct", "calibrated", "common_arm"]:
          if name == "common_arm":
            r = base.copy()
          else:
            command = model.choose(prepared[-1], calibration, t, name)
            key = command.tobytes()
            if key not in cache:
              cache[key] = lab.capture(seed, command, t)[0]
            r = cache[key].copy()
          r.update(
            target=t.tolist(),
            error=float(np.linalg.norm(np.asarray(r["landing"]) - t))
            if r["legal"]
            else None,
          )
          row[name] = r
        rows.append(row)
      args.out.write_text(json.dumps(rows, allow_nan=False) + "\n")
      print(seed, flush=True)
  finally:
    lab.planner.pool.close()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest="command", required=True)
  t = sub.add_parser("train")
  t.add_argument("--samples", nargs="+", type=Path, required=True)
  t.add_argument("--out", type=Path, required=True)
  t.add_argument("--updates", type=int, default=1250)
  t.add_argument("--device", default="cuda")
  e = sub.add_parser("evaluate")
  e.add_argument("--out", type=Path, required=True)
  e.add_argument("--weights", type=Path, required=True)
  e.add_argument("--seed", type=int, default=521000)
  e.add_argument("--feeds", type=int, default=12)
  e.add_argument("--workers", type=int, default=4)
  a = p.parse_args()
  a.out.parent.mkdir(parents=True, exist_ok=True)
  {"train": train, "evaluate": evaluate}[a.command](a)


if __name__ == "__main__":
  main()
