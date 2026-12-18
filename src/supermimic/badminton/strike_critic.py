"""Train a terminal-action critic using physical returns, including the landing."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from .cooperative import CooperativeCourt
from .scene import HALF_LENGTH, HALF_WIDTH, NET_HEIGHT, SIDES
from .smash_rl import PRIOR, SCALE, LearnedSmash, StrikeActor, feed


def context(p, data):
  # The IK solution matters when the elbow reaches the same point from another branch.
  return np.r_[p.features(data).numpy(), p.impact, p.velocity / 10.0, p.frame[0]]


def labels(p, params):
  c = p.candidates(params)
  late = np.arange(len(p.time), round(2.45 / p.dt)) * p.dt
  tail = p.jump.controls(p.court.ready, late)
  c = np.concatenate([c, np.broadcast_to(tail, (len(c), *tail.shape))], 1)
  split = round(0.38 / p.dt)
  base, _ = p.pool.rollout(p.model, p.work, p.initial, c[0, :split])
  st, sens = p.pool.rollout(p.model, p.work, base[0, -1], c[:, split:])
  iv = 1 + p.model.nq + p.bv
  root = 1 + p.model.joint(SIDES[p.side] + "/floating_base_joint").qposadr[0]
  floor = p.model.sensor("floor_contact").adr[0]
  net = p.model.sensor("net_contact").adr[0]
  out = []
  for s, sig in zip(st, sens, strict=True):
    idx = np.flatnonzero(sig[:, p.touch] > 0)
    feet = np.flatnonzero(sig[:, floor] > 0)
    late_root = s[round((1.4 - 0.38) / p.dt) :: 30, root : root + 7]
    upright = (1 - 2 * (late_root[:, 4:6] ** 2).sum(1)).min() > np.cos(
      np.deg2rad(11)
    ) and late_root[:, 2].min() > 0.66
    xyz = s[:, 1 + p.bq : 4 + p.bq] * p.frame
    in_court = bool(
      feet.size
      and 0 < xyz[feet[0], 0] < HALF_LENGTH
      and abs(xyz[feet[0], 1]) < HALF_WIDTH
    )
    y = np.zeros(7)
    y[5] = upright
    if idx.size:
      mjd = p.work[0]
      mujoco.mj_setState(p.model, mjd, s[idx[0]], mujoco.mjtState.mjSTATE_FULLPHYSICS)
      mujoco.mj_forward(p.model, mjd)
      y[0] = (
        not p.jump.feet_on_floor(mjd).any() and p.jump.sole_clearance(mjd).min() > 0.01
      )
      end = min(idx[-1] + 2, len(s) - 1)
      vel = s[end, iv : iv + 3] * p.frame
      y[1:4] = vel / [18, 5, 3]
      cross = np.flatnonzero(xyz[end:, 0] >= 0)
      if cross.size:
        k = end + cross[0]
        a = np.clip(-xyz[k - 1, 0] / max(xyz[k, 0] - xyz[k - 1, 0], 1e-9), 0, 1)
        q = xyz[k - 1] + a * (xyz[k] - xyz[k - 1])
        y[4] = (
          q[2] > NET_HEIGHT + 0.013
          and abs(q[1]) < HALF_WIDTH
          and not sig[idx[0] :, net].any()
        )
      y[6] = in_court
    out.append(y)
  return np.asarray(out, dtype=np.float32)


class StrikeQ(nn.Module):
  def __init__(self, n=29):
    super().__init__()
    self.register_buffer("mean", torch.zeros(n))
    self.register_buffer("scale", torch.ones(n))
    self.body = nn.Sequential(
      nn.Linear(n, 192),
      nn.LayerNorm(192),
      nn.SiLU(),
      nn.Linear(192, 192),
      nn.SiLU(),
      nn.Linear(192, 128),
      nn.SiLU(),
      nn.Linear(128, 7),
    )

  def forward(self, x):
    return self.body(((x - self.mean) / self.scale).clamp(-6, 6))

  def value(self, x):
    y = self(x)
    h, legal, upright, land = y[:, [0, 4, 5, 6]].sigmoid().unbind(1)
    vx, vy, vz = (y[:, 1:4] * x.new_tensor([18, 5, 3])).unbind(1)
    fast = ((vx - 15) / 1.2).sigmoid()
    down = ((-vz - 1.5) / 0.32).sigmoid()
    return h * legal * land * upright * (
      (-vz / 0.55).sigmoid() + 4 * fast * down + 0.2 * fast
    ) - 0.06 * (vy.abs() - 2).clamp_min(0)


class ValueSmash(LearnedSmash):
  def __init__(self, court, side, actor, critics, workers=1):
    super().__init__(court, side, actor, workers)
    self.critics = critics

  def plan(self, data, rng=None, iterations=None, *, verify_stance_recovery=True):
    point = self.aim(data)
    with torch.no_grad():
      mu = self.actor(self.features(data)).numpy()
      # Search in the learned action-value function. No candidate dynamics rollouts.
      rng = np.random.default_rng(1771)
      samples = np.vstack((mu, mu + rng.normal(size=(512, 7)) * 0.60))
      best = mu
      c = context(self, data)
      for _ in range(2):
        x = torch.tensor(
          np.column_stack((np.broadcast_to(c, (len(samples), len(c))), samples)),
          dtype=torch.float32,
        )
        scores = torch.stack([q.value(x) for q in self.critics])
        utility = (scores.mean(0) - 0.43 * scores.std(0)).numpy()
        top = samples[np.argsort(-utility)[:12]]
        best = top[0].copy()
        samples = np.vstack(
          [best, top.mean(0) + rng.normal(size=(320, 7)) * (top.std(0) + 0.06)]
        )
      params = PRIOR + SCALE * best
    return self.candidates(params[None])[0], dict(
      controller="ensemble_terminal_Q",
      predicted_contact_position=point.tolist(),
      params=params.tolist(),
      physics_candidates=0,
    )


def main():
  from supermimic.scripts.check_badminton_jump import trial

  from .recording import write_video

  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("mode", choices=("collect", "train", "eval"))
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--groups", type=int, default=320)
  ap.add_argument("--samples", type=int, default=24)
  ap.add_argument("--workers", type=int, default=10)
  ap.add_argument("--seeds", type=int, nargs="+", default=list(range(71130, 71146)))
  ap.add_argument("--video", type=Path)
  args = ap.parse_args()
  torch.manual_seed(413)
  torch.set_num_threads(2)
  rng = np.random.default_rng(21904)
  path = args.out / "strike_critic_samples.npz"
  if args.mode == "train":
    d = np.load(path)
    x = torch.from_numpy(d["x"])
    y = torch.from_numpy(d["y"])
    for idx in range(3):
      q = StrikeQ(x.shape[1])
      kept = rng.choice(len(x), len(x), replace=True)
      q.mean.copy_(x[kept].mean(0))
      q.scale.copy_(x[kept].std(0).clamp_min(0.04))
      opt = torch.optim.AdamW(q.parameters(), lr=0.001)
      for _ in range(95):
        for batch in np.array_split(rng.permutation(kept), max(len(kept) // 384, 1)):
          pred = q(x[batch])
          target = y[batch]
          logits = [0, 4, 5, 6]
          cls = nn.functional.binary_cross_entropy_with_logits(
            pred[:, logits], target[:, logits]
          )
          impact = target[:, 0:1]
          reg = (
            nn.functional.smooth_l1_loss(pred[:, 1:4], target[:, 1:4], reduction="none")
            * impact
          ).sum() / impact.sum().clamp_min(1)
          loss = cls + reg * 0.95
          opt.zero_grad()
          loss.backward()
          opt.step()
      torch.save(
        {"q": q.state_dict(), "n": x.shape[1]}, args.out / f"strike_q_{idx}.pt"
      )
    return
  actor = StrikeActor()
  actor.load_state_dict(torch.load(args.out / "smash.pt", weights_only=True)["actor"])
  court = CooperativeCourt(hands=("left", "right"))
  if args.mode == "collect":
    engines = [LearnedSmash(court, i, actor, args.workers) for i in (0, 1)]
    xx = []
    yy = []
    for i in range(args.groups):
      p = engines[i % 2]
      d = feed(p, rng.integers(2**30))
      p.aim(d)
      obs = context(p, d)
      mu = actor(p.features(d)).detach().numpy()
      u = mu + rng.normal(size=(args.samples, 7)) * rng.uniform(
        0.26, 0.8, size=(args.samples, 1)
      )
      u[0] = mu
      xx.append(
        np.column_stack((np.broadcast_to(obs, (len(u), len(obs))), u)).astype(
          np.float32
        )
      )
      yy.append(labels(p, PRIOR + SCALE * u))
      if (i + 1) % 32 == 0 or i + 1 == args.groups:
        np.savez_compressed(path, x=np.concatenate(xx), y=np.concatenate(yy))
        print(i + 1, len(np.concatenate(yy)), flush=True)
    for p in engines:
      p.close()
  else:
    qs = []
    for i in range(3):
      f = torch.load(args.out / f"strike_q_{i}.pt", weights_only=True)
      q = StrikeQ(f["n"])
      q.load_state_dict(f["q"])
      qs.append(q.eval())
    records = []
    saved = False
    for i in (0, 1):
      p = ValueSmash(court, i, actor, qs)
      for seed in args.seeds:
        rec, frames = trial(court, p, seed, 0, bool(args.video and not saved))
        v = rec.get("outgoing", [0, 0, 0])
        rec["power_return"] = bool(
          rec["valid_airborne_downward_return"]
          and np.linalg.norm(v) >= 15
          and v[2] <= -1.5
        )
        if args.video and rec["power_return"] and not saved:
          write_video(court, frames, args.video)
          saved = True
        records.append(rec)
      p.close()
    (args.out / f"strike_q_eval_{args.seeds[0]}.json").write_text(
      json.dumps(records, indent=2) + "\n"
    )
    print(
      len(records),
      sum(r["valid_airborne_downward_return"] for r in records),
      sum(r["power_return"] for r in records),
    )


if __name__ == "__main__":
  main()
