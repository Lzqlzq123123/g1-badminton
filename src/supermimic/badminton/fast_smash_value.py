"""Fit a small contextual action-value model from native G1 jump-smash episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class MotorValue(nn.Module):
  def __init__(self, size):
    super().__init__()
    self.register_buffer("mean", torch.zeros(size))
    self.register_buffer("std", torch.ones(size))
    self.net = nn.Sequential(
      nn.Linear(size, 96),
      nn.LayerNorm(96),
      nn.SiLU(),
      nn.Linear(96, 96),
      nn.SiLU(),
      nn.Linear(96, 48),
      nn.SiLU(),
      nn.Linear(48, 1),
    )

  def forward(self, inputs):
    return self.net(((inputs - self.mean) / self.std).clamp(-6, 6)).squeeze(-1)

  @classmethod
  def load(cls, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = cls(saved["width"])
    model.load_state_dict(saved["weights"])
    return model.eval()


def features(planner, data, actions, base, scale):
  # Include the actor's current IK branch. Several joint configurations put
  # the racket at the same point but have very different attainable speeds.
  state = np.r_[planner.features(data).numpy(), planner.impact, planner.velocity / 10.0]
  return np.column_stack(
    (np.broadcast_to(state, (len(actions), len(state))), (actions - base) / scale)
  ).astype(np.float32)


def train(args):
  from .cooperative import CooperativeCourt
  from .fast_smash import MODEL_DIR, RANGES, SEARCH_SCALE, FastSmash
  from .smash_rl import PRIOR, SCALE, SPREAD, StrikeActor, attack_position, feed

  torch.manual_seed(args.seed)
  torch.set_num_threads(2)
  rng = np.random.default_rng(args.seed)
  saved = torch.load(MODEL_DIR / "smash.pt", weights_only=True, map_location="cpu")
  actor = StrikeActor().eval()
  actor.load_state_dict(saved["actor"])
  biases = np.load(MODEL_DIR / "robust_actions.npy")
  court = CooperativeCourt(hands=("left", "right"))
  shift = attack_position(court, saved["net_distance"])
  planners = [
    FastSmash(court, i, actor, biases, args.workers, checkpoint=args.bank)
    for i in (0, 1)
  ]
  xs, ys, groups = [], [], []
  try:
    for group in range(args.groups):
      p = planners[group % 2]
      d = feed(p, args.start_seed + group // 2, shift)
      p.aim(d)
      with torch.no_grad():
        base = np.r_[
          PRIOR + SCALE * (actor(p.features(d)).numpy() + p.bias), 0.0, 0.0, 0.0
        ]
      obs = p.situation(d)
      bank = sorted(p.bank, key=lambda r: np.linalg.norm((obs - r["context"]) / SPREAD))
      nominal = np.vstack([base, *[base + r["residual"] for r in bank[:4]]])
      draws = nominal[rng.integers(len(nominal), size=args.samples)] + rng.normal(
        size=(args.samples, len(base))
      ) * SEARCH_SCALE * rng.uniform(0.18, 0.95, (args.samples, 1))
      acts = np.clip(np.vstack([nominal, draws]), *RANGES)
      split = round(0.38 / p.dt)
      start, _ = p.pool.rollout(p.model, p.work, p.initial, p.base[:split])
      branch = start[0, -1].copy()
      drives = p.commands(acts)
      # Each score includes the actual floor landing and the robot's late upright stance.
      # Chunk the native-rollout batch to bound workspace memory.
      labels = []
      for cmd in np.array_split(drives, max(1, (len(drives) + 11) // 12)):
        times = np.arange(len(p.time), round(2.7 / p.dt)) * p.dt
        tail = p.jump.controls(p.court.ready, times)
        ctrl = np.concatenate(
          (cmd[:, split:], np.broadcast_to(tail, (len(cmd), *tail.shape))), axis=1
        )
        st, sig = p.pool.rollout(p.model, p.work, branch, ctrl)
        labels.extend(p.score(st, sig, check_landing=True))
      xs.append(features(p, d, acts, base, SEARCH_SCALE))
      ys.extend(labels)
      groups.extend([group] * len(acts))
      if (group + 1) % 12 == 0:
        print("simulated situations", group + 1, "episodes", len(ys), flush=True)
  finally:
    for p in planners:
      p.close()
  x = torch.as_tensor(np.concatenate(xs))
  y = torch.tensor(np.asarray(ys) / 100, dtype=torch.float32)
  # Hold out entire shuttle feeds including their two handed variants.
  train_mask = torch.tensor((np.asarray(groups) // 2) % 8 != 0)
  train_x, train_y = x[train_mask], y[train_mask]
  val_x, val_y = x[~train_mask], y[~train_mask]
  model = MotorValue(x.shape[1])
  model.mean.copy_(train_x.mean(0))
  model.std.copy_(train_x.std(0).clamp_min(0.025))
  opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
  best = np.inf
  best_epoch = 0
  for epoch in range(100):
    for batch in torch.randperm(len(train_x)).split(128):
      pred = model(train_x[batch])
      loss = nn.functional.smooth_l1_loss(pred, train_y[batch])
      opt.zero_grad()
      loss.backward()
      opt.step()
    with torch.no_grad():
      error = nn.functional.smooth_l1_loss(model(val_x), val_y).item()
    if error < best:
      best = error
      best_epoch = epoch
      state = {k: v.clone() for k, v in model.state_dict().items()}
    elif epoch - best_epoch >= 12:
      break
  args.out.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    dict(
      width=x.shape[1],
      weights=state,
      train_episodes=len(train_y),
      validation_episodes=len(val_y),
      train_seed=args.seed,
      first_feed_seed=args.start_seed,
      groups=args.groups,
      samples=args.samples,
    ),
    args.out,
  )
  print(
    json.dumps(
      dict(
        situations=args.groups,
        episodes=len(y),
        successful=int((y > 1.5).sum()),
        validation_episodes=len(val_y),
        best_epoch=best_epoch,
        validation_smooth_l1=best,
      )
    ),
    flush=True,
  )


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--bank", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--seed", type=int, default=45181)
  ap.add_argument("--start-seed", type=int, default=239300)
  ap.add_argument("--groups", type=int, default=72)
  ap.add_argument("--samples", type=int, default=24)
  ap.add_argument("--workers", type=int, default=8)
  args = ap.parse_args()
  if args.groups < 4 or args.samples < 1 or args.workers < 1:
    ap.error(
      "Use at least four shot situations and positive population and worker counts."
    )
  train(args)
