"""A one-decision policy gradient for the airborne stroke option in native MuJoCo."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .cooperative import CooperativeCourt
from .jump_smash import JumpSmashPlanner
from .scene import HALF_WIDTH, NET_HEIGHT, SIDES

# Coordinates are mirrored to the incoming player's forehand frame.
PRIOR = np.array([0.126, -0.121, -0.070, 0.052, 0.032, 0.95, 0.004])
SCALE = np.array([0.055, 0.06, 0.052, 0.30, 0.30, 0.30, 0.018])
FEED = np.array([0.65, 0.34, 2.18, -6.2, 0.07, 3.0])
SPREAD = np.array([0.045, 0.05, 0.04, 0.12, 0.08, 0.10])


class StrikeActor(nn.Module):
  def __init__(self):
    super().__init__()
    self.body = nn.Sequential(
      nn.Linear(7, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 7)
    )
    nn.init.zeros_(self.body[-1].weight)
    nn.init.zeros_(self.body[-1].bias)

  def forward(self, x):
    return 2.5 * self.body(x).tanh()


class LearnedSmash(JumpSmashPlanner):
  """One policy evaluation and geometric IK, with no candidate search at inference."""

  def __init__(self, court, side, actor, workers=1):
    super().__init__(court, side, workers)
    self.actor = actor
    self.proposals = 0

  def features(self, data):
    p = data.qpos[self.bq : self.bq + 3].copy()
    # Retain the player's displacement from the starting base for mobile play.
    p[:2] -= data.xpos[self.jump.pelvis, :2] - np.array(
      [(-1, 1)[self.side] * 2.45, 0.0]
    )
    x = np.r_[p * self.frame, data.qvel[self.bv : self.bv + 3] * self.frame]
    return torch.tensor(
      np.r_[np.clip((x - FEED) / SPREAD, -5, 5), 2 * self.side - 1], dtype=torch.float32
    )

  def plan(self, data, rng=None, iterations=None, *, verify_stance_recovery=True):
    point = self.aim(data)
    with torch.no_grad():
      parameter = PRIOR + SCALE * self.actor(self.features(data)).numpy()
    if self.proposals:
      # The trained distribution proposes strokes. Score their actual flight and
      # reject an unstable landing using a separate continuation of each finalist.
      candidates = [parameter]
      best = parameter
      for std in (0.65, 0.32):
        trial = best + rng.normal(size=(self.proposals, 7)) * SCALE * std
        trial = np.vstack((trial, parameter, best))
        rewards = self.rewards(trial)
        ranked = trial[np.argsort(-rewards)[:6]]
        candidates.extend(ranked)
        best = ranked[0]
      finalists = np.asarray(candidates)
      scores = self.rewards(finalists)
      drives = self.candidates(finalists)
      tail_time = np.arange(len(self.time), round(2.7 / self.dt)) * self.dt
      tail = self.jump.controls(self.court.ready, tail_time)
      commands = np.concatenate(
        (drives, np.broadcast_to(tail, (len(drives), *tail.shape))), axis=1
      )
      states, sensors = self.pool.rollout(self.model, self.work, self.initial, commands)
      root = (
        int(self.model.joint(SIDES[self.side] + "/floating_base_joint").qposadr[0]) + 1
      )
      for j, (st, signal) in enumerate(zip(states, sensors, strict=True)):
        posture = st[round(1.4 / self.dt) :: 20, root : root + 7]
        up = 1 - 2 * (posture[:, 4] ** 2 + posture[:, 5] ** 2)
        scores[j] -= 15 * (
          up.min() < np.cos(np.deg2rad(11)) or posture[:, 2].min() < 0.65
        )
        ground = np.flatnonzero(
          signal[:, self.model.sensor("floor_contact").adr[0]] > 0
        )
        if ground.size:
          landing = st[ground[0], 1 + self.bq : 3 + self.bq] * self.frame[:2]
          scores[j] -= 10 * int(
            not (0 < landing[0] <= 6.70 and abs(landing[1]) <= HALF_WIDTH)
          )
        else:
          scores[j] -= 10
      parameter = finalists[scores.argmax()]
    return self.candidates(parameter[None])[0], dict(
      controller="native_policy_gradient",
      predicted_contact_position=point.tolist(),
      params=parameter.tolist(),
      candidates=0
      if not self.proposals
      else 2 * (self.proposals + 2) + len(candidates),
    )

  def rewards(self, parameters):
    drives = self.candidates(parameters)
    # All samples have identical drives through wind-up. Branch only when the
    # sampled joint command first differs. Including the prefix retains its contact history.
    start = int(0.38 / self.dt)
    base, _ = self.pool.rollout(self.model, self.work, self.initial, drives[0, :start])
    states, sensors = self.pool.rollout(
      self.model, self.work, base[0, -1], drives[:, start:]
    )
    scores = np.empty(len(drives))
    check = self.work[0]
    for i, (state, signal) in enumerate(zip(states, sensors, strict=True)):
      pos = state[:, 1 + self.bq : 4 + self.bq] * self.frame
      hit = np.flatnonzero(signal[:, self.touch] > 0)
      sweet = signal[:, self.sweet : self.sweet + 3] * self.frame
      if hit.size == 0:
        scores[i] = -1 - 7 * np.linalg.norm(pos - sweet, axis=1).min()
        continue
      first = hit[0]
      end = min(len(pos) - 1, hit[-1] + 2)
      mujoco.mj_setState(
        self.model, check, state[first], mujoco.mjtState.mjSTATE_FULLPHYSICS
      )
      mujoco.mj_forward(self.model, check)
      air = (
        not self.jump.feet_on_floor(check).any()
        and self.jump.sole_clearance(check).min() > 0.01
      )
      v = (
        state[end, 1 + self.model.nq + self.bv : 4 + self.model.nq + self.bv]
        * self.frame
      )
      crossings = np.flatnonzero(pos[end:, 0] > 0)
      net_touch = signal[first:, self.model.sensor("net_contact").adr[0]].max() > 0
      clear = False
      height = 0.0
      if len(crossings):
        k = end + crossings[0]
        frac = -pos[k - 1, 0] / max(pos[k, 0] - pos[k - 1, 0], 1e-9)
        net = pos[k - 1] + frac * (pos[k] - pos[k - 1])
        height = net[2]
        clear = (
          height > NET_HEIGHT + 0.013 and abs(net[1]) < HALF_WIDTH and not net_touch
        )
      speed = np.linalg.norm(v)
      # A steep hit into the tape gets no smash bonus. Aim inside the far court.
      scores[i] = (
        0.5 + air + np.clip(v[0] / 14, -1, 1.3) + np.clip(height - NET_HEIGHT, -1, 0)
      )
      if clear:
        scores[i] += (
          2
          + (v[2] < 0)
          + air * np.clip(-v[2] / 1.4, -0.8, 2)
          + np.clip((speed - 12) / 7, -0.6, 1)
        )
        scores[i] -= 0.18 * max(abs(v[1]) - 2, 0)
        if air and speed >= 15 and v[2] <= -1.5:
          scores[i] += 4.0
    return scores


def attack_position(court, distance):
  from .scene import READY_X

  for i, side in enumerate(SIDES):
    address = court.model.joint(side + "/floating_base_joint").qposadr[0]
    court.model.key_qpos[0, address] = (-1, 1)[i] * distance
  return READY_X - distance


def feed(planner, seed, shift=0.0, *, offset=(0.0, 0.0, 0.0)):
  d = planner.court.new_data()
  mujoco.mj_step(planner.model, d, nstep=1000)
  x = FEED + SPREAD * np.random.default_rng(seed).uniform(-1, 1, 6)
  p = (x[:3] + [shift, 0.0, 0.0] + offset) * planner.frame
  v = x[3:] * planner.frame
  d.qpos[planner.bq : planner.bq + 3] = p
  mujoco.mju_quatZ2Vec(d.qpos[planner.bq + 3 : planner.bq + 7], -v / np.linalg.norm(v))
  d.qvel[planner.bv : planner.bv + 6] = np.r_[v, [0] * 3]
  mujoco.mj_forward(planner.model, d)
  return d


def train(args):
  torch.set_num_threads(1)
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  actor = StrikeActor()
  optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
  court = CooperativeCourt(hands=("left", "right"))
  shift = attack_position(court, args.net_distance)
  planners = [LearnedSmash(court, i, actor, args.workers) for i in (0, 1)]
  for planner in planners:
    planner.adapt_face_to_incoming = args.attack
    if args.attack:
      planner.desired_outgoing = np.array([19.0, 0.0, -2.0])
  replay = []
  args.out.mkdir(parents=True, exist_ok=True)
  for step in range(args.groups):
    p = planners[step % 2]
    data = feed(p, int(rng.integers(50000, 2000000000)), shift)
    p.aim(data)
    x = p.features(data)
    sigma = max(0.27, 0.70 - 0.45 * step / args.groups)
    dist = Normal(actor(x), sigma)
    samples = dist.sample((args.samples,))
    scores = p.rewards(PRIOR + SCALE * samples.numpy())
    scores_t = torch.tensor(scores, dtype=torch.float32)
    advantage = (scores_t - scores_t.mean()) / (scores_t.std() + 1e-5)
    loss = -(dist.log_prob(samples).mean(-1) * advantage).mean()
    optimum = int(scores.argmax())
    if scores[optimum] > 4.5:
      replay.append((x, samples[optimum], scores[optimum]))
    if replay:
      batch = [replay[i] for i in rng.integers(len(replay), size=min(64, len(replay)))]
      ref = torch.stack([b[1] for b in batch])
      loss = (
        loss + 0.40 * (actor(torch.stack([b[0] for b in batch])) - ref).square().mean()
      )
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    optimizer.step()
    if (step + 1) % 10 == 0 or step + 1 == args.groups:
      path = args.out / "smash.pt"
      torch.save(
        dict(
          actor=actor.state_dict(),
          groups=step + 1,
          trajectories=(step + 1) * args.samples,
          seed=args.seed,
          net_distance=args.net_distance,
          attack=args.attack,
        ),
        path.with_suffix(".tmp"),
      )
      path.with_suffix(".tmp").replace(path)
      print(
        json.dumps(
          dict(
            groups=step + 1,
            reward=float(scores.mean()),
            elite=len(replay),
            trajectories=(step + 1) * args.samples,
          )
        ),
        flush=True,
      )
  for p in planners:
    p.close()


def evaluate(args):
  from supermimic.scripts.check_badminton_jump import trial

  from .recording import write_video

  actor = StrikeActor()
  ck = torch.load(args.out / "smash.pt", map_location="cpu")
  actor.load_state_dict(ck["actor"])
  court = CooperativeCourt(hands=("left", "right"))
  shift = attack_position(court, ck.get("net_distance", args.net_distance))
  results = []
  saved = False
  for i in (0, 1):
    p = LearnedSmash(court, i, actor, workers=args.workers)
    p.proposals = args.proposals
    p.adapt_face_to_incoming = ck.get("attack", False)
    if p.adapt_face_to_incoming:
      p.desired_outgoing = np.array([19.0, 0.0, -2.0])
    for seed in args.eval_seeds:
      result, frames = trial(
        court,
        p,
        seed,
        0,
        bool(args.video and not saved),
        feed_translation=shift * p.frame * np.array([1, 0, 0]),
      )
      v = np.array(result.get("outgoing", [0, 0, 0]))
      result["power_return"] = bool(
        result["valid_airborne_downward_return"]
        and v[2] <= -1.5
        and np.linalg.norm(v) >= 15
      )
      if args.video and result["power_return"] and not saved:
        write_video(court, frames, args.video)
        saved = True
      results.append(result)
    p.close()
  path = args.out / f"strike_eval_{args.proposals}_{args.eval_seeds[0]}.json"
  path.write_text(json.dumps(results, indent=2))
  print(
    "verified",
    sum(r["valid_airborne_downward_return"] for r in results),
    "power",
    sum(r["power_return"] for r in results),
    "trials",
    len(results),
    flush=True,
  )


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("mode", choices=("train", "eval"))
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--seed", type=int, default=91030)
  ap.add_argument("--net-distance", type=float, default=2.45)
  ap.add_argument("--attack", action="store_true")
  ap.add_argument("--groups", type=int, default=140)
  ap.add_argument("--samples", type=int, default=16)
  ap.add_argument("--proposals", type=int, default=0)
  ap.add_argument("--workers", type=int, default=8)
  ap.add_argument(
    "--eval-seeds", type=int, nargs="+", default=list(range(41101, 41109))
  )
  ap.add_argument("--video", type=Path)
  args = ap.parse_args()
  (train if args.mode == "train" else evaluate)(args)
