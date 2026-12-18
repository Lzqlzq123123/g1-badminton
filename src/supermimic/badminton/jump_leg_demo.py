"""Seek a verified physical high-ball demonstration with a fixed trained leg policy."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.scripts.check_badminton_jump import trial

from .cooperative import CooperativeCourt
from .jump_leg_rl import LearnedLegJump
from .recording import write_video
from .scene import HALF_LENGTH, HALF_WIDTH, NET_HEIGHT
from .smash_rl import PRIOR, SCALE, LearnedSmash, StrikeActor, attack_position


class LandingCheckedSmash(LearnedSmash):
  """Select arm residuals against full contact, flight, and landing trajectories."""

  def scores_to_landing(self, data, actions):
    drives = self.candidates(actions)
    tail_time = np.arange(len(self.time), round(2.7 / self.dt)) * self.dt
    tail = self.jump.controls(self.court.ready, tail_time)
    command = np.concatenate(
      (drives, np.broadcast_to(tail, (len(drives), *tail.shape))), axis=1
    )
    states, signals = self.pool.rollout(
      self.model,
      self.work,
      self.initial,
      command,
      initial_warmstart=data.qacc_warmstart.copy(),
    )
    root = int(self.model.joint(self.jump.side + "/floating_base_joint").qposadr[0]) + 1
    iv = 1 + self.model.nq + self.bv
    sensor = [self.model.sensor(t + "_contact").adr[0] for t in ("any", "net", "floor")]
    scores = []
    for st, s in zip(states, signals, strict=True):
      pos = st[:, 1 + self.bq : 4 + self.bq] * self.frame
      hits = np.flatnonzero(s[:, self.touch] > 0)
      if not hits.size:
        delta = pos - s[:, self.sweet : self.sweet + 3] * self.frame
        scores.append(-5.0 - 8 * np.linalg.norm(delta, axis=1).min())
        continue
      hit = hits[0]
      release = min(hits[-1] + 2, len(st) - 1)
      v = st[release, iv : iv + 3] * self.frame
      q = st[:, root : root + 7]
      up = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)
      late = round(1.4 / self.dt)
      lean = np.rad2deg(np.arccos(np.clip(up[late:].min(), -1, 1)))
      stable = q[:, 2].min() > 0.46 and up.min() > 0.454 and lean < 12
      mujoco.mj_setState(
        self.model, self.work[0], st[hit], mujoco.mjtState.mjSTATE_FULLPHYSICS
      )
      mujoco.mj_forward(self.model, self.work[0])
      air = (
        not self.jump.feet_on_floor(self.work[0]).any()
        and min(self.jump.sole_clearance(self.work[0])) > 0.01
      )
      any_contact, net, floor = s[:, sensor].T > 0
      charge = (any_contact & ~(net | floor | (s[:, self.touch] > 0))).any()
      lands = np.flatnonzero(floor)
      good_ground = bool(
        lands.size
        and 0 < pos[lands[0], 0] <= HALF_LENGTH
        and abs(pos[lands[0], 1]) <= HALF_WIDTH
      )
      crossings = np.flatnonzero(pos[release:, 0] > 0)
      height = 0.0
      legal = False
      if crossings.size:
        k = release + crossings[0]
        a, b = pos[k - 1 : k + 1]
        cross = a + (-a[0] / (b[0] - a[0])) * (b - a)
        height = cross[2]
        legal = (
          height > NET_HEIGHT + 0.013 and abs(cross[1]) <= HALF_WIDTH and not net.any()
        )
      speed = np.linalg.norm(v)
      valid = stable and air and good_ground and legal and not charge and v[2] < 0
      score = (
        3.0 * air
        + 3.0 * stable
        + 3.0 * good_ground
        + 4.0 * legal
        - 3.0 * charge
        + 2.0 * (v[2] < 0)
        - 0.04 * min(50, lean)
        + np.clip(3 * (height - NET_HEIGHT - 0.013), -2, 0)
        + 0.1 * min(speed, 22)
        - 0.3 * abs(v[2] + 1.5)
        + 15.0 * valid
        + 5.0 * (valid and speed >= 15 and v[2] <= -1.5)
      )
      scores.append(float(score))
    return np.array(scores)

  def plan(self, data, rng, iterations, *, verify_stance_recovery=True):
    point = self.aim(data)
    with torch.inference_mode():
      actor = PRIOR + SCALE * self.actor(self.features(data)).numpy()
    best = actor.copy()
    center = actor.copy()
    sigma = SCALE.copy()
    highest = -np.inf
    seen = 0
    for _ in range(self.rounds):
      batch = np.vstack(
        (
          best,
          actor,
          PRIOR,
          center,
          center + rng.normal(size=(self.proposals, 7)) * sigma,
        )
      )
      score = self.scores_to_landing(data, batch)
      seen += len(batch)
      elite = batch[np.argsort(-score)[:4]]
      if score.max() > highest:
        highest = float(score.max())
        best = batch[score.argmax()].copy()
      center = 0.15 * center + 0.85 * elite.mean(axis=0)
      sigma = np.maximum(0.25 * SCALE, 0.62 * sigma + 0.38 * elite.std(axis=0))
    return self.candidates(best[None])[0], dict(
      controller="trained_arm_actor_and_full_contact_search",
      candidates=seen,
      score=highest,
      predicted_contact_position=point.tolist(),
      params=best.tolist(),
    )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--policy", type=Path, required=True)
  p.add_argument("--actor", type=Path, default=Path("../checkpoints/power_rl/smash.pt"))
  p.add_argument("--seeds", nargs="+", type=int, default=list(range(77951, 77957)))
  p.add_argument("--workers", type=int, default=6)
  p.add_argument("--rounds", type=int, default=5)
  p.add_argument("--population", type=int, default=22)
  p.add_argument(
    "--attack",
    action="store_true",
    help="Start both G1s at depth 2.15m and plan an earlier, higher contact on the same live high feed.",
  )
  p.add_argument("--video", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  a = p.parse_args()
  torch.set_num_threads(1)
  actor = StrikeActor().eval()
  actor.load_state_dict(
    torch.load(a.actor, map_location="cpu", weights_only=True)["actor"]
  )
  court = CooperativeCourt(hands=("left", "right"))
  if a.attack:
    attack_position(court, 2.15)
  runs = []
  best = None
  for i, seed in enumerate(a.seeds):
    planner = LandingCheckedSmash(court, i % 2, actor, a.workers)
    planner.jump = LearnedLegJump.load(court, i % 2, a.policy)
    if a.attack:
      planner.horizon = 0.595
      planner.adapt_face_to_incoming = True
      planner.desired_outgoing = np.array([17.5, 0.0, -2.1])
    planner.proposals = a.population
    planner.rounds = a.rounds
    try:
      r, frames = trial(court, planner, seed, 1, record=True)
    finally:
      planner.close()
    v = np.asarray(r.get("outgoing", [0, 0, 0]))
    speed = float(np.linalg.norm(v))
    valid = (
      r["valid_airborne_downward_return"]
      and abs(r["crossing"]["position"][1]) <= HALF_WIDTH
    )
    r.update(
      verified_return=valid,
      power_return=bool(valid and speed >= 15 and v[2] <= -1.5),
      speed_mps=speed,
    )
    runs.append(r)
    key = (
      r["power_return"],
      valid,
      min(-v[2] / 1.5, 1.0) * min(speed / 15.0, 1.0),
      speed,
    )
    if best is None or key > best[0]:
      best = (key, seed)
      write_video(court, frames, a.video)
    a.out.write_text(
      json.dumps(
        dict(
          method="Additional demonstration feeds. Fixed learned legs and arm actor; search arm drives through full ball flight and landing before choosing. Not part of the paired held-out comparison.",
          attack_forecourt=bool(a.attack),
          initial_receiver_depth_m=2.15 if a.attack else 2.45,
          video_seed=best[1],
          trials=runs,
        ),
        indent=2,
      )
      + "\n"
    )
    print(seed, valid, r["power_return"], speed, v.tolist(), flush=True)
    if r["power_return"]:
      break


if __name__ == "__main__":
  main()
