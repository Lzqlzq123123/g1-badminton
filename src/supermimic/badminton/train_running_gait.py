"""Fit a velocity-conditioned sprint over the frozen G1 leg network in native MuJoCo."""

import argparse
import json
import multiprocessing as mp
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from .leg_training import ProbeCourt
from .running_gait import RunningGait


@lru_cache(maxsize=1)
def court_model():
  return ProbeCourt()


def angle_error(target, current):
  return np.arctan2(np.sin(target - current), np.cos(target - current))


def flight_transfers(support, clearance, speed):
  # Score a switch of the loaded foot through a real aerial interval. Each
  # row spans 5 ms. Same-foot hops and isolated, brief contact chatter do not count.
  airborne = ~support.any(axis=1)
  edges = np.diff(np.r_[0, airborne, 0].astype(int))
  events = []
  for start, end in zip(
    np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
  ):
    if start == 0 or end == len(support) or end - start < 3:
      continue
    before, after = support[start - 1], support[end]
    if before.sum() == after.sum() == 1 and not np.array_equal(before, after):
      if (
        np.mean(speed[start:end]) >= 1.0
        and np.max(clearance[start:end].min(1)) >= 0.004
      ):
        events.append((int(np.argmax(before)), start, end))
  consecutive = sum(
    a[0] != b[0] and b[1] - a[2] <= 85 for a, b in zip(events, events[1:], strict=False)
  )
  return len(events), int(consecutive)


def trial(task):
  seed, parameters, audit, *options = task
  slip_aware = bool(options and options[0])
  rear_chase = len(options) > 1 and options[1]
  court = court_model()
  policy = None if parameters is None else RunningGait(*map(float, parameters))
  for w in court.walkers:
    w.reset()
    w.running_gait = policy
  d = court.new_data()
  rng = np.random.default_rng(seed)
  facing = np.array([0.0, np.pi])
  side = rng.choice([-1.0, 1.0])
  turn = rng.uniform(np.deg2rad(38), np.deg2rad(76))
  travel_heading = facing + side * turn
  direction = np.stack([np.cos(travel_heading), np.sin(travel_heading)], axis=1)
  start_xy = d.xpos[court.pelves, :2].copy()
  travel = rng.uniform(1.75, 2.40)
  goals = start_xy + travel * direction
  speed_limit = rng.uniform(1.7, 2.2)
  if rear_chase:
    # Start on the forecourt and chase the diagonal back corner. Change only
    # the initial translations. The turn and every following step use servos.
    depth = rng.uniform(5.00, 5.55)
    lane = rng.uniform(1.20, 1.78)
    goals = np.array([[-depth, side * lane], [depth, -side * lane]])
    for s, name in enumerate(("near", "far")):
      root = court.model.joint(name + "/floating_base_joint").qposadr[0]
      d.qpos[root : root + 2] = np.array([-1.45, -side * 1.35]) * (1 - 2 * s)
    mujoco.mj_forward(court.model, d)
    delta = goals - d.xpos[court.pelves, :2]
    direction = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    travel_heading = np.arctan2(delta[:, 1], delta[:, 0])
    speed_limit = rng.uniform(1.5, 2.05)
  contact, clearance, velocity, yaws, xy, up = [], [], [], [], [], []
  if audit or slip_aware:
    from .leg_measurement import LegRecorder

    recorder = LegRecorder(court.model)
  ticks = 1400 if rear_chase else 680
  for k in range(ticks):
    elapsed = k * 0.005
    if k % 4 == 0:
      for s, w in enumerate(court.walkers):
        yaw = np.arctan2(d.xmat[w.pelvis, 3], d.xmat[w.pelvis, 0])
        delta = goals[s] - d.xpos[w.pelvis, :2]
        distance = np.linalg.norm(delta)
        c, sn = np.cos(yaw), np.sin(yaw)
        # All compared policies get the same footwork order: chase the
        # waypoint, brake on arrival, then face the net. Closed loop in XY.
        chase = elapsed > 0.4 and elapsed < (5.4 if rear_chase else 2.65)
        mix = np.clip((distance - 0.21) / 0.50, 0, 1) if chase else 0
        heading = facing[s] + mix * angle_error(travel_heading[s], facing[s])
        yaw_rate = np.clip(4.8 * angle_error(heading, yaw), -2.9, 2.9)
        world = (
          delta * min(2.35, speed_limit / max(distance, 0.001))
          if elapsed > 0.4
          else np.zeros(2)
        )
        if rear_chase and chase:
          world *= 0.12 + 0.88 * np.clip(np.cos(angle_error(heading, yaw)), 0, 1)
        command = np.array(
          [c * world[0] + sn * world[1], -sn * world[0] + c * world[1], yaw_rate]
        )
        w.apply(d, command, d.ctrl)
    mujoco.mj_step(court.model, d, nstep=round(0.005 / court.model.opt.timestep))
    if audit or slip_aware:
      recorder.observe(d, elapsed + 0.005)
    contact.append(court.contacts(d))
    clearance.append([w.sole_clearance(d) for w in court.walkers])
    velocity.append(
      [d.qvel[w.angular - 3 : w.angular - 1].copy() for w in court.walkers]
    )
    yaws.append(np.arctan2(d.xmat[court.pelves, 3], d.xmat[court.pelves, 0]))
    xy.append(d.xpos[court.pelves, :2].copy())
    up.append(d.xmat[court.pelves, 8].copy())
    if np.any(d.xpos[court.pelves, 2] < 0.46) or np.any(d.xmat[court.pelves, 8] < 0.62):
      break
  pos = np.array(xy)
  vel = np.array(velocity)
  heading = np.array(yaws)
  sp = np.linalg.norm(vel, axis=-1)
  support = np.asarray(contact)
  clear = np.asarray(clearance)
  observed_up = np.array(up)
  players = []
  for s in (0, 1):
    err = np.linalg.norm(pos[:, s] - goals[s], axis=-1)
    n, chain = flight_transfers(support[:, s], clear[:, s], sp[:, s])
    remaining = np.mean(err[-40:])
    upright = bool(
      observed_up[:, s].min() > 0.62 and d.xpos[court.pelves[s], 2] >= 0.46
    )
    finished = len(pos) == ticks
    direction_speed = vel[:, s] @ direction[s]
    moving = direction_speed[80:]
    peak = float(np.quantile(moving, 0.95)) if len(moving) else 0.0
    reward = (
      1.8 * min(n, 5) + 2.5 * min(chain, 3) + 1.7 * min(2.0, peak) - 3 * remaining
    )
    reward -= 1.6 * np.mean(sp[-40:, s]) + abs(angle_error(facing[s], heading[-1, s]))
    if not finished:
      reward -= 14 + (ticks - len(pos)) / 50
    players.append(
      dict(
        reward=float(reward),
        completed=finished,
        upright=upright,
        target_error_m=float(remaining),
        final_net_yaw_error_deg=float(
          np.rad2deg(abs(angle_error(facing[s], heading[-1, s])))
        ),
        turn_from_net_deg=float(
          np.rad2deg(np.max(np.abs(angle_error(facing[s], heading[:, s]))))
        ),
        speed_p95_toward_target_mps=peak,
        peak_speed_mps=float(sp[:, s].max()),
        flight_transfers=n,
        consecutive_running_pairs=chain,
        stopped_speed_mps=float(sp[-40:, s].mean()),
      )
    )
  result = dict(seed=seed, control_steps_per_robot=(len(pos) + 3) // 4, players=players)
  if audit or slip_aware:
    from .gait_measurement import gait_report

    arrays = recorder.arrays()
    reports = [gait_report(arrays, s) for s in (0, 1)]
    if audit:
      result["legs"] = reports
    if slip_aware:
      for p, g in zip(players, reports, strict=True):
        phases = g["flight_transfers"]
        quality = sum(
          np.exp(-max(0, f["stance_slip_mps"] - 0.15) * 3.0)
          for f in phases
          if f["speed_mps"] > 0.75
        )
        p["reward"] = float(
          quality
          + 4
          * (
            sum(f["qualifies"] for f in phases)
            if rear_chase
            else g["alternating_flight_transfers"]
          )
          + 9 * g["observed_running_bouts"]
          + p["speed_p95_toward_target_mps"]
          - 4 * p["target_error_m"]
          - 2 * p["stopped_speed_mps"]
          - 4 * (g["stance_slip_mps"] or 0)
          - 0.04 * p["final_net_yaw_error_deg"]
          - 30 * (not p["completed"])
        )
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--workers", type=int, default=10)
  parser.add_argument("--generations", type=int, default=5)
  parser.add_argument("--population", type=int, default=16)
  parser.add_argument("--eval-only", action="store_true")
  parser.add_argument("--slip-aware", action="store_true")
  parser.add_argument(
    "--rear-chase",
    action="store_true",
    help="Train on diagonal forecourt-to-backcourt runs",
  )
  parser.add_argument("--test-seed", type=int)
  args = parser.parse_args()
  if args.workers < 1 or (
    not args.eval_only and (args.population < 3 or args.generations < 1)
  ):
    parser.error(
      "Use positive workers and generations with at least three candidate policies"
    )
  previous = (
    json.loads((args.out / "policy.json").read_text()) if args.eval_only else {}
  )
  args.rear_chase = args.rear_chase or previous.get("rear_chase", False)
  if args.test_seed is None:
    args.test_seed = previous.get("test_seed", 361501)
  args.out.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(143800)
  low = np.array([-0.25, -0.07, -0.12, -0.06, -0.06, -0.10])
  high = np.array([0.55, 0.04, 0.20, 0.43, 0.31, 0.34])
  mean = np.array([0.08, -0.025, 0.04, 0.14, 0.07, 0.08])
  if args.slip_aware:
    low = np.append(low, 0.0)
    high = np.append(high, 0.32)
    mean = np.array([-0.02, -0.015, 0.03, 0.03, 0.03, 0.015, 0.08])
  sigma = (high - low) * 0.29
  iterations = []
  best = np.zeros(len(mean))
  training_steps = 0
  with mp.get_context("fork").Pool(args.workers) as pool:
    for iteration in range(0 if args.eval_only else args.generations):
      seeds = (143820 + 2 * iteration, 143821 + 2 * iteration)
      candidates = np.clip(
        rng.normal(mean, sigma, size=(args.population, len(mean))), low, high
      )
      candidates[:2] = [best, mean]
      rows = pool.map(
        trial,
        [
          (s, c, False, args.slip_aware, args.rear_chase)
          for c in candidates
          for s in seeds
        ],
      )
      scores = np.array(
        [
          np.mean([p["reward"] for r in rows[i : i + 2] for p in r["players"]])
          for i in range(0, len(rows), 2)
        ]
      )
      elite = candidates[np.argsort(scores)[-max(3, args.population // 4) :]]
      mean, sigma = elite.mean(0), np.maximum(elite.std(0), 0.055 * (high - low))
      best = elite[-1]
      training_steps += sum(2 * r["control_steps_per_robot"] for r in rows)
      iterations.append(
        dict(
          generation=iteration + 1,
          seeds=seeds,
          mean=float(scores.mean()),
          best=float(scores.max()),
          candidate=best.tolist(),
          robot_steps=training_steps,
        )
      )
      print(iterations[-1], flush=True)
    train = dict(
      method="cross-entropy method on two feedback-controlled MuJoCo runners",
      weights=asdict(RunningGait(*best)),
      rear_chase=args.rear_chase,
      slip_aware=args.slip_aware,
      test_seed=args.test_seed,
      training=iterations,
    )
    if args.eval_only:
      best = tuple(asdict(RunningGait.load(args.out / "policy.json")).values())
    else:
      (args.out / "policy.json").write_text(json.dumps(train, indent=2))
    heldout = list(range(args.test_seed, args.test_seed + 12))
    baseline = pool.map(
      trial, [(s, None, True, False, args.rear_chase) for s in heldout]
    )
    learned = pool.map(
      trial, [(s, best, True, False, args.rear_chase) for s in heldout]
    )
  (args.out / "heldout.json").write_text(
    json.dumps(dict(baseline=baseline, trained=learned), allow_nan=False)
  )


if __name__ == "__main__":
  main()
