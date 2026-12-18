"""Fit handedness-specific stroke corrections on physical, varying frontcourt feeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cooperative import CooperativeCourt
from .smash_rl import PRIOR, SCALE, LearnedSmash, StrikeActor, attack_position, feed
from .strike_critic import labels


class FrontStrike(LearnedSmash):
  def __init__(self, court, side, actor, bias, workers=1):
    super().__init__(court, side, actor, workers)
    self.bias = bias[side]
    self.desired_outgoing = np.array([19.0, 0.0, -2.0])
    self.adapt_face_to_incoming = True

  def plan(self, data, rng, iterations=None, *, verify_stance_recovery=True):
    point = self.aim(data)
    with torch.no_grad():
      params = PRIOR + SCALE * (self.actor(self.features(data)).numpy() + self.bias)
    return self.candidates(params[None])[0], dict(
      controller="robust_policy_search",
      predicted_contact_position=point.tolist(),
      physics_candidates=0,
    )


def main():
  from supermimic.scripts.check_badminton_jump import trial

  from .recording import write_video

  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("mode", choices=("train", "eval"))
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--epochs", type=int, default=16)
  ap.add_argument("--samples", type=int, default=16)
  ap.add_argument("--contexts", type=int, default=4)
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument("--seeds", type=int, nargs="+", default=list(range(78851, 78863)))
  ap.add_argument("--video", type=Path)
  args = ap.parse_args()
  torch.set_num_threads(1)
  actor = StrikeActor()
  data = torch.load(args.out / "smash.pt", weights_only=True)
  actor.load_state_dict(data["actor"])
  court = CooperativeCourt(hands=("left", "right"))
  shift = attack_position(court, data["net_distance"])
  mu = np.zeros((2, 7))
  rng = np.random.default_rng(412933)
  if args.mode == "eval":
    mu = np.load(args.out / "robust_actions.npy")
  planners = [FrontStrike(court, i, actor, mu, args.workers) for i in (0, 1)]
  if args.mode == "train":
    sigma = np.full((2, 7), 0.65)
    with (args.out / "robust_search.jsonl").open("w") as log:
      for epoch in range(args.epochs):
        for side, p in enumerate(planners):
          actions = mu[side] + rng.normal(size=(args.samples, 7)) * sigma[side]
          actions = np.vstack([mu[side], actions])
          scores = np.zeros(len(actions))
          for _ in range(args.contexts):
            d = feed(p, rng.integers(2**30), shift)
            p.aim(d)
            base = actor(p.features(d)).detach().numpy()
            y = labels(p, PRIOR + SCALE * (base + actions))
            air = y[:, 0]
            clear = y[:, 4]
            stable = y[:, 5]
            inside = y[:, 6]
            v = y[:, 1:4] * [18, 5, 3]
            speed = np.linalg.norm(v, axis=1)
            successful = air * clear * stable * inside
            closed = successful * (v[:, 2] < 0)
            hard = successful * (v[:, 2] <= -1.5) * (speed >= 15.0)
            scores += (
              0.25 * air
              + successful
              + 0.7 * closed
              + 4.0 * hard
              + successful
              * (np.clip((speed - 12) / 3, 0, 1.4) + np.clip(-v[:, 2] / 2, -0.7, 1.6))
              - 0.45 * (1 - stable)
            )
          top = actions[np.argsort(-scores)[:4]]
          mu[side] = 0.55 * mu[side] + 0.45 * top.mean(0)
          sigma[side] = (0.76 * sigma[side] + 0.24 * top.std(0)).clip(0.17, 0.9)
          print(
            json.dumps(
              dict(
                epoch=epoch + 1,
                side=side,
                best=float(scores.max() / args.contexts),
                mean=mu[side].tolist(),
              )
            ),
            file=log,
            flush=True,
          )
        np.save(args.out / "robust_actions.npy", mu)
  else:
    records = []
    saved = False
    for p in planners:
      for seed in args.seeds:
        rec, frames = trial(
          court,
          p,
          seed,
          0,
          bool(args.video and not saved),
          feed_translation=shift * p.frame * np.array([1, 0, 0]),
        )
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
    (args.out / f"robust_eval_{args.seeds[0]}.json").write_text(
      json.dumps(records, indent=2) + "\n"
    )
    print(
      "valid",
      sum(r["valid_airborne_downward_return"] for r in records),
      "strong",
      sum(r["power_return"] for r in records),
      "of",
      len(records),
    )
  for p in planners:
    p.close()


if __name__ == "__main__":
  main()
