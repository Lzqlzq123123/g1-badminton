"""Test court coverage from a central ready stance on identical free-flight corner feeds."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .court_turn import CourtTurnPolicy
from .native_duel import episode
from .native_duel_receive import Reception
from .running_gait import RunningGait


def play(task):
  seed, corner, flight, mode, tactics, reception, turn, gait = task
  return episode(
    (seed, mode, tactics, 15.0, 1, None),
    reception=Reception(reception, seed),
    turning=turn,
    running_gait=gait,
    opening_feed=corner,
    opening_flight_s=flight,
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--turning", type=Path, required=True)
  p.add_argument("--running-gait", type=Path)
  p.add_argument(
    "--state", type=Path, default=Path("../rally_results/native_duel/state.npz")
  )
  p.add_argument(
    "--reception",
    type=Path,
    default=Path("../rally_results/native_duel_reception/reception.npz"),
  )
  p.add_argument("--seed", type=int, default=712640)
  p.add_argument("--points", type=int, default=16)
  p.add_argument("--workers", type=int, default=8)
  a = p.parse_args()
  if min(a.workers, a.points) < 1:
    p.error("points and workers must be positive")
  with np.load(a.state) as f:
    tactics = f["actors"]
  with np.load(a.reception) as f:
    receiver = f["actors"]
  turning = CourtTurnPolicy.load(a.turning)
  cases = [("fixed", None, None), ("turn", turning, None)]
  if a.running_gait:
    cases.append(("turn_and_run", turning, RunningGait.load(a.running_gait)))
  tasks = []
  for i in range(a.points):
    seed = a.seed + i
    corner = ("rear-left", "rear-right", "front-left", "front-right")[i % 4]
    flight = np.random.default_rng([seed, 741]).uniform(1.50, 1.85)
    for case, turn, gait in cases:
      tasks.append((seed, corner, flight, case, tactics, receiver, turn, gait))
  a.out.mkdir(parents=True, exist_ok=True)
  pending = a.out / "points.partial.jsonl"
  with mp.get_context("fork").Pool(a.workers) as pool, pending.open("w") as f:
    for result in pool.imap(play, tasks):
      f.write(json.dumps(result, allow_nan=False) + "\n")
      f.flush()
  pending.replace(a.out / "points.jsonl")


if __name__ == "__main__":
  main()
