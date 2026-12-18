"""Train two reception policies from physical services against fixed attacking tactics."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np
import torch

from .native_duel import distribution, episode
from .scene import SIDES

# The actor controls WBC stride frequency/length through its velocity input,
# pelvis setpoint, and the point along the predicted real flight it will chase.
# Entries are velocity multiplier increment, pelvis lowering (m), interception
# time shift (s). Only the measured body and aerodynamical shuttle set the shot.
GAITS = np.array(
  [
    [0, 0, 0],
    [0.3, 0.02, 0],
    [0.65, 0.035, 0],
    [0.45, 0.025, 0.055],
    [0.65, 0.04, 0.10],
    [0.30, 0.015, -0.060],
  ]
)
SHAPE = (2, 6, len(GAITS))


class Reception:
  def __init__(
    self,
    weights,
    seed,
    *,
    preview_only=False,
    active_side=None,
    keep_service_return=False,
  ):
    self.weights = weights
    self.rng = [np.random.default_rng([seed, s, 4498]) for s in range(2)]
    self.decisions = []
    self.preview_only = preview_only
    self.active_side = active_side
    self.keep_service_return = keep_service_return

  def choose(self, planner, data, side):
    court = planner.court
    other = 1 - side
    court.walkers[other].stride_input = None
    if (
      self.keep_service_return and "incoming_service_contact_xyz" in planner.observation
    ):
      court.walkers[side].stride_input = None
      court.predict_intercept_pose = False
      return
    court.predict_intercept_pose = self.active_side in (None, side)
    if not court.predict_intercept_pose:
      court.walkers[side].stride_input = None
      return
    point = planner.interception
    delta = court.goals[side] - data.xpos[court.pelves[side], :2]
    t = max(0.05, court.arrival_time - data.time)
    sign = 1 - 2 * side
    obs = np.clip(
      [
        1,
        sign * delta[0],
        sign * delta[1],
        abs(delta[1]) / t,
        np.linalg.norm(delta) / t,
        t - 0.7,
      ],
      -3,
      3,
    )
    action = (
      0
      if self.preview_only
      else int(
        self.rng[side].choice(len(GAITS), p=distribution(self.weights[side], obs))
      )
    )
    boost, lower, shift = GAITS[action]
    court.walkers[side].stride_input = (1, lower, boost)
    if shift and t + shift > 0.14:
      flight = planner.free
      flight.qpos[:] = data.qpos[planner.bq : planner.bq + 7]
      flight.qvel[:] = data.qvel[planner.bv : planner.bv + 6]
      ticks = round((t + shift) / planner.shuttle.opt.timestep)
      mujoco.mj_step(planner.shuttle, flight, nstep=ticks)
      predicted = flight.qpos[:3].copy()
      if -sign * predicted[0] > 0.45 and 0.62 < predicted[2] < 1.95:
        planner.interception = predicted
        court.goals[side] += predicted[:2] - point[:2]
        court.goals[side] = np.clip(court.goals[side], [-6.5, -2.48], [6.5, 2.48])
        court.arrival_time = data.time + ticks * planner.shuttle.opt.timestep
    self.decisions.append(
      dict(
        side=side,
        obs=obs.tolist(),
        action=action,
        time_s=float(
          data.time - getattr(court, "point_start_time", planner.time_origin)
        ),
        delta_m=delta.tolist(),
        incoming_eta_s=t,
      )
    )


def point(task):
  seed, mode, offense, weights, seconds = task
  # Cross all four server/diagonal combinations in every block of four.
  server = seed % 2
  diagonal = seed // 2 % 2
  if mode == "untrained_reception":
    weights = np.zeros_like(weights)
  policy = (
    None
    if mode == "v192"
    else Reception(
      weights,
      seed,
      preview_only=mode == "predicted_torso",
      active_side=server if mode == "server_only" else None,
      keep_service_return=mode == "rally_reception",
    )
  )
  result = episode(
    (seed, "selfplay" if mode == "train" else mode, offense, seconds, 1, None),
    server_and_score=(server, [diagonal, diagonal]),
    reception=policy,
  )
  result["receive_run"] = mode
  result["server_side"] = server
  return result


def credits(row):
  turns = row["reception_decisions"]
  for idx, d in enumerate(turns):
    end = turns[idx + 1]["time_s"] if idx + 1 < len(turns) else np.inf
    side = d["side"]
    hit = next(
      (
        s
        for s in row["strokes"][1:]
        if s["side"] == SIDES[side]
        and d["time_s"] - 0.0006 <= s["time"] <= end + 0.0006
      ),
      None,
    )
    cross = bool(
      hit
      and any(
        hit["time"] < c["time"]
        and c["within_singles"]
        and c["cork_clearance_m"] > 0
        and not any(hit["time"] < s["time"] < c["time"] for s in row["strokes"])
        for c in row["crossings"]
      )
    )
    win = 0 if row["winner"] is None else (1 if row["winner"] == side else -1)
    # Dense credit for a successful return and a physically close failed
    # approach; the terminal win/loss remains the largest individual term.
    miss = next(
      (
        m
        for m in row["miss_diagnostics"]
        if m["side"] == SIDES[side] and d["time_s"] <= m["time_s"] <= end
      ),
      None,
    )
    proximity = (
      0.25 * (1 - min(miss["racket_distance_m"], 1.5) / 1.5) if miss and not hit else 0
    )
    reward = win + 0.6 * cross + 0.25 * bool(hit) + proximity
    yield side, np.asarray(d["obs"]), d["action"], reward


def learn(rows, g, weights, baseline, m, v):
  grad = np.zeros_like(weights)
  rewards = [[], []]
  for r in rows:
    for side, obs, action, reward in credits(r):
      score = -distribution(weights[side], obs)
      score[action] += 1
      grad[side] += np.outer(obs, score) * (reward - baseline[side])
      rewards[side].append(reward)
  for side in (0, 1):
    if rewards[side]:
      grad[side] /= len(rewards[side])
      baseline[side] = 0.82 * baseline[side] + 0.18 * np.mean(rewards[side])
  m[:] = 0.9 * m + 0.1 * grad
  v[:] = 0.999 * v + 0.001 * grad**2
  weights += (
    0.085 * (m / (1 - 0.9 ** (g + 1))) / (np.sqrt(v / (1 - 0.999 ** (g + 1))) + 1e-8)
  )


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--base", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--generations", type=int, default=6)
  ap.add_argument("--batch", type=int, default=12)
  ap.add_argument("--parallel", type=int, default=12)
  ap.add_argument("--points", type=int, default=16)
  ap.add_argument("--seed", type=int, default=617500)
  ap.add_argument("--eval-seed", type=int, default=671700)
  ap.add_argument(
    "--resume",
    action="store_true",
    help="Append generations to the existing reception checkpoint",
  )
  ap.add_argument("--eval-only", action="store_true")
  ap.add_argument(
    "--rally-test",
    action="store_true",
    help="Compare the trained step policy from the third stroke against the original controller",
  )
  ap.add_argument(
    "--control-tests",
    "--server-only",
    dest="control_tests",
    action="store_true",
    help="Compare the unretrained reception actions and the trained server facing identical opening shots.",
  )
  a = ap.parse_args()
  if a.rally_test and a.control_tests:
    ap.error("Choose one comparison group")
  torch.set_num_threads(1)
  a.out.mkdir(exist_ok=True, parents=True)
  with np.load(a.base) as f:
    offense = f["actors"]
  weights = np.zeros(SHAPE)
  baseline = np.zeros(2)
  m = np.zeros_like(weights)
  v = np.zeros_like(weights)
  with mp.get_context("fork").Pool(a.parallel) as pool:
    if not a.eval_only and not a.control_tests:
      start = 0
      log_path = a.out / "training.jsonl"
      if a.resume:
        with np.load(a.out / "reception.npz") as checkpoint:
          start = int(checkpoint["generation"])
          saved = checkpoint["actors"]
        # Recover the optimiser from committed on-policy experience. Discard
        # only the uncommitted suffix if interrupted between log and checkpoint.
        with log_path.open("r+b") as prior:
          for g in range(start):
            batch = [json.loads(prior.readline()) for _ in range(a.batch)]
            if [r["seed"] for r in batch] != list(
              range(a.seed + g * a.batch, a.seed + (g + 1) * a.batch)
            ):
              raise ValueError("Resume requires the original seed and batch")
            learn(batch, g, weights, baseline, m, v)
          if not np.array_equal(weights, saved):
            raise ValueError("Training log and reception checkpoint disagree")
          prior.truncate(prior.tell())
      with log_path.open("a" if a.resume else "x") as log:
        for g in range(start, start + a.generations):
          tasks = [
            (a.seed + g * a.batch + i, "train", offense, weights, 8)
            for i in range(a.batch)
          ]
          rows = list(pool.imap(point, tasks))
          learn(rows, g, weights, baseline, m, v)
          for r in rows:
            print(json.dumps(r), file=log)
          log.flush()
          temporary = a.out / "reception.tmp.npz"
          np.savez(temporary, actors=weights, baseline=baseline, generation=g + 1)
          temporary.replace(a.out / "reception.npz")
          print(
            "generation",
            g + 1,
            "returns",
            sum(r["returns"] for r in rows),
            "third strokes",
            sum(r["hits"] >= 3 for r in rows),
            flush=True,
          )
    with np.load(a.out / "reception.npz") as f:
      weights = f["actors"]
    modes = ("v192", "predicted_torso", "trained_reception")
    filename = "holdout.jsonl"
    if a.control_tests:
      modes = ("server_only", "untrained_reception")
      filename = "reception_controls.jsonl"
    if a.rally_test:
      modes = ("v192", "rally_reception")
      filename = "rally_from_third.jsonl"
    tasks = [
      (a.eval_seed + i, mode, offense, weights, 30 if a.rally_test else 8)
      for i in range(a.points)
      for mode in modes
    ]
    pending = a.out / (filename + ".partial")
    with pending.open("w") as log:
      for r in pool.imap(point, tasks):
        print(json.dumps(r), file=log, flush=True)
    pending.replace(a.out / filename)


if __name__ == "__main__":
  main()
