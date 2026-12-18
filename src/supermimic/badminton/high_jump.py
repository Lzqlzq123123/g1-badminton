"""Fit the takeoff, tuck and landing to the airtime of a reference badminton smash."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cooperative import CooperativeCourt
from .jump import JumpPrimitive
from .jump_leg_rl import JumpRollouts, start

# Knee flexion and hip/ankle coupling during squat, extension and tuck,
# followed by the durations of extension, hold, tuck, and the landing onset.
INITIAL = np.array(
  [
    0.71,
    -0.655,
    -0.263,
    -0.45,
    -0.655,
    -0.263,
    0.572,
    -0.655,
    -0.263,
    0.0724,
    0.0168,
    0.0819,
    0.9067,
    0.0,
    0.0,
  ]
)
LOW = np.array(
  [
    0.55,
    -0.90,
    -0.60,
    -1.15,
    -1.05,
    -0.85,
    0.40,
    -0.95,
    -0.75,
    0.045,
    0.008,
    0.040,
    0.82,
    -0.32,
    -0.32,
  ]
)
HIGH = np.array(
  [
    1.65,
    -0.42,
    -0.12,
    -0.22,
    -0.25,
    0.22,
    1.65,
    -0.36,
    0.13,
    0.135,
    0.095,
    0.17,
    1.10,
    0.32,
    0.32,
  ]
)
SIGMA = np.array(
  [
    0.18,
    0.035,
    0.035,
    0.10,
    0.1,
    0.12,
    0.18,
    0.045,
    0.075,
    0.012,
    0.009,
    0.016,
    0.025,
    0.045,
    0.045,
  ]
)


class HighJump(JumpPrimitive):
  def __init__(self, court, side, params):
    super().__init__(court, side)
    p = np.asarray(params, dtype=float)
    if p.shape == (13,):
      p = np.r_[p, 0.0, 0.0]
    if p.shape != INITIAL.shape or not np.all((LOW <= p) & (p <= HIGH)):
      raise ValueError("Invalid high-jump controls")
    squat, push, tuck = [p[i] * np.array([p[i + 1], 1.0, p[i + 2]]) for i in (0, 3, 6)]
    thrust = 0.4 + p[9]
    hold = thrust + p[10]
    fold = hold + p[11]
    self.duration = p[12] + 0.34
    brace = tuck + np.array([p[13], 0, p[14]])
    self.times = np.array(
      [
        0.0,
        0.34,
        0.4,
        thrust,
        hold,
        fold,
        max(0.77, fold + 0.015),
        p[12],
        self.duration,
      ]
    )
    self.offsets = np.stack(
      [np.zeros(3), squat, squat, push, push, tuck, brace, brace, np.zeros(3)]
    )
    self.ctrl_range = court.model.actuator_ctrlrange[self.legs]

  def controls(self, base_ctrl, elapsed):
    t = np.asarray(elapsed)
    ctrl = np.broadcast_to(base_ctrl, (*t.shape, self.model.nu)).copy()
    ticks = np.floor(t / 0.005 + 1e-8) * 0.005
    delta = np.stack(
      [np.interp(ticks, self.times, curve) for curve in self.offsets.T], axis=-1
    )
    targets = np.clip(
      self.ready + delta[..., None, :], self.ctrl_range[..., 0], self.ctrl_range[..., 1]
    )
    ctrl[..., self.legs] = np.where(
      ((t >= 0) & (t <= self.duration))[..., None, None], targets, ctrl[..., self.legs]
    )
    return ctrl

  @classmethod
  def load(cls, court, side, path):
    return cls(court, side, json.loads(Path(path).read_text())["parameters"])


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--generations", type=int, default=14)
  ap.add_argument("--population", type=int, default=30)
  ap.add_argument("--workers", type=int, default=6)
  args = ap.parse_args()
  rng = np.random.default_rng(9312)
  court = CooperativeCourt(hands=("left", "right"))
  runner = JumpRollouts(court, args.workers)

  def evaluate(params, side, seed):
    initial = start(court, side, seed)
    options = [HighJump(court, side, p) for p in params]
    rows = []
    for i in range(0, len(options), 8):
      batch = options[i : i + 8]
      ctrl = np.stack([o.controls(court.ready, runner.times) for o in batch])
      states, _ = runner.pool.rollout(court.model, runner.work, initial, ctrl)
      for jump, st in zip(batch, states, strict=True):
        metrics = runner.inspect(jump, st, initial)
        root_z = 3 + int(
          court.model.joint(jump.side + "/floating_base_joint").qposadr[0]
        )
        playable = metrics["stable_landing"] and float(st[:, root_z].min()) > 0.46
        metrics["score"] = (
          5 * metrics["air_s"]
          + 4 * metrics["pelvis_rise_m"]
          + 2 * metrics["contact_window_clearance_m"]
          + 0.7 * metrics["sole_clearance_m"]
          + 6 * playable
          - 0.025 * max(0, metrics["max_lean_after_1_35s_deg"] - 6)
        )
        rows.append(metrics)
    return rows

  try:
    center, best, sigma = INITIAL.copy(), INITIAL.copy(), SIGMA.copy()
    archive = [INITIAL.copy()]
    evaluated = 0
    for k in range(args.generations):
      draws = center + rng.normal(size=(args.population, len(center))) * sigma
      draws[: len(draws) // 3, [0, 6]] += 0.17
      draws[-len(draws) // 3 :] = (
        best + rng.normal(size=draws[-len(draws) // 3 :].shape) * sigma * 0.45
      )
      params = np.clip(np.vstack([draws, best, center]), LOW, HIGH)
      rows = evaluate(params, k % 2, 97300 + k)
      evaluated += len(rows)
      rank = np.argsort([-r["score"] for r in rows])
      finalists = rank[: max(5, len(params) // 4)]
      paired = evaluate(params[finalists], 1 - k % 2, 98100 + k)
      evaluated += len(paired)
      both = np.array(
        [
          [rows[j]["score"], other["score"]]
          for j, other in zip(finalists, paired, strict=True)
        ]
      )
      rank = finalists[np.argsort(-(0.7 * both.min(1) + 0.3 * both.mean(1)))]
      elite = params[rank[:4]]
      best = elite[0].copy()
      archive.append(best)
      center = 0.15 * center + 0.45 * best + 0.40 * elite.mean(0)
      sigma = np.maximum(0.28 * SIGMA, 0.65 * sigma + 0.35 * elite.std(0))
      print(k + 1, rows[rank[0]], flush=True)
    candidates = np.unique(archive, axis=0)
    selection = [evaluate(candidates, i % 2, 98410 + i) for i in range(4)]
    scores = np.array([[r["score"] for r in run] for run in selection])
    winner = candidates[(0.5 * scores.mean(0) + 0.5 * scores.min(0)).argmax()]
    tests = []
    for i in range(6):
      old, new = evaluate([INITIAL, winner], i % 2, 99510 + i)
      tests.append(dict(seed=99510 + i, side=i % 2, previous=old, high=new))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
      json.dumps(
        dict(
          parameters=winner.tolist(),
          fitting_trials=evaluated,
          selection_trials=scores.size,
          heldout=tests,
        ),
        indent=2,
      )
      + "\n"
    )
  finally:
    runner.pool.close()


if __name__ == "__main__":
  main()
