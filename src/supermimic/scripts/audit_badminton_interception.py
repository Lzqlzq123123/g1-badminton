"""Reproduce fresh, paired native point experiments without changing either policy."""

import argparse
import json
import multiprocessing
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from supermimic.badminton.native_duel import DuelCourt, DuelPlanner, episode
from supermimic.badminton.scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT


def flight_options(planner, data, side, earliest):
  sign = 2 * side - 1
  aim = data.xpos[planner.court.pelves[side], :2] + planner._pelvis_offset(side)
  sim = mujoco.MjData(planner.shuttle)
  sim.qpos[:] = data.qpos[planner.bq : planner.bq + 7]
  sim.qvel[:] = data.qvel[planner.bv : planner.bv + 6]
  options = []
  # These are the ground controller's existing candidate cadence, score and
  # speed estimates. Log differences in initial/retry admission explicitly.
  for i in range(160):
    t = 0.01 * i
    point = sim.qpos[:3].copy()
    if point[2] < 0.4:
      break
    if t >= earliest and sign * point[0] > 0.25 and 0.65 < point[2] < 2.0:
      gap = point[:2] - aim
      excess = np.maximum(np.abs(gap) - np.array([1.20, 0.94]) * max(t - 0.20, 0), 0)
      residual = np.linalg.norm(excess)
      options.append(
        dict(
          t=t,
          xyz=point.tolist(),
          xy_gap=gap.tolist(),
          residual_m=float(residual),
          previous_gate=bool(t < 0.34 and residual < 0.53),
          cost=float(
            3 * excess[0] ** 2
            + 2 * excess[1] ** 2
            + 2.4 * (point[2] - 1.26) ** 2
            + 0.05 * (gap @ gap)
          ),
        )
      )
    mujoco.mj_step(planner.shuttle, sim, nstep=round(0.01 / PHYSICS_DT))
  return options


def run(task):
  seed, variant, state, diagnostic = task
  probes = []
  original_select = DuelPlanner.select_interception
  original_drive = DuelCourt.drive

  def select(planner, data, side, earliest=0.0, retry=False):
    found = original_select(planner, data, side, earliest, retry)
    if not diagnostic and (not retry or found):
      return found
    options = flight_options(planner, data, side, earliest)
    best = min(options, key=lambda x: x["cost"], default=None)
    court = planner.court
    linear = court.walkers[side].angular - 3
    probe = dict(
      side=side,
      start=float(data.time - court.point_start_time),
      retry=retry,
      approved=bool(found),
      proposed=planner.interception.tolist() if found else None,
      pelvis_xy=data.xpos[court.pelves[side], :2].tolist(),
      observed_pelvis_world_vxy_mps=data.qvel[linear : linear + 2].tolist(),
      supplied=best,
      closest_available=min(options, key=lambda x: x["residual_m"], default=None),
      at_strike_height=min(
        options, key=lambda x: abs(x["xyz"][2] - 1.26), default=None
      ),
    )
    probes.append(probe)
    if not (retry and not found and variant == "allow_late_retry" and best):
      return found
    # Reuse the ordinary candidate window after a failed swing. Only the
    # retry cutoff (0.34 s and 0.53 m) differs from the existing controller.
    sign = 2 * side - 1
    planner.interception = np.asarray(best["xyz"])
    court.active_receiver = side
    court.arrival_time = data.time + best["t"]
    goal = planner.interception[:2] - planner._pelvis_offset(side)
    goal[0] = sign * np.clip(sign * goal[0], 0.5, HALF_LENGTH - 0.2)
    goal[1] = np.clip(goal[1], -HALF_WIDTH + 0.12, HALF_WIDTH - 0.12)
    court.goals[side] = goal
    probe["retry_override"] = True
    return True

  def brake(court, data, ctrl):
    side = court.active_receiver
    if side is None or not (0 <= court.arrival_time - data.time <= 0.3):
      return original_drive(court, data, ctrl)
    defender = 1 - side
    lateral = court.goals[defender, 1]
    try:
      court.goals[defender, 1] = data.xpos[court.pelves[defender], 1]
      return original_drive(court, data, ctrl)
    finally:
      court.goals[defender, 1] = lateral

  with np.load(state) as ck:
    actors = ck["actors"]
  opening = (0, [0, 0]) if diagnostic else (seed % 2, [seed % 2, (seed // 2) % 2])
  # Patches are confined to an isolated worker and restored after this run.
  with ExitStack() as stack:
    stack.enter_context(patch.object(DuelPlanner, "select_interception", select))
    if variant == "brake_defender":
      stack.enter_context(patch.object(DuelCourt, "drive", brake))
    row = episode((seed, "trained", actors, 8.0, 1, None), server_and_score=opening)
  return dict(
    seed=seed,
    variant=variant,
    opening=opening,
    initial_serve=row["initial_serve"],
    hits=row["hits"],
    returns=row["returns"],
    seconds=row["seconds"],
    winner=row["winner"],
    terminal_reason=row["reason"],
    missed_distances_m=[m["racket_distance_m"] for m in row["miss_diagnostics"]],
    probes=probes,
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--state", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--first-seed", type=int, default=947170)
  p.add_argument("--points", type=int, default=8)
  p.add_argument("--diagnostic", type=int, default=986341)
  p.add_argument("--workers", type=int, default=4)
  variants = ("baseline", "allow_late_retry", "brake_defender")
  p.add_argument("--variants", choices=variants, nargs="+", default=variants)
  p.add_argument("--skip-diagnostic", action="store_true")
  a = p.parse_args()
  if a.points < 0 or a.workers < 1:
    p.error("points must be nonnegative and workers positive")
  seeds = list(range(a.first_seed, a.first_seed + a.points))
  if not a.skip_diagnostic:
    seeds.insert(0, a.diagnostic)
  tasks = [(s, v, a.state, s == a.diagnostic) for s in seeds for v in a.variants]
  with multiprocessing.get_context("spawn").Pool(a.workers) as pool:
    rows = list(pool.imap(run, tasks))
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
