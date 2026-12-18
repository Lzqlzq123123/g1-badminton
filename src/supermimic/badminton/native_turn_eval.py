"""Evaluate active pursuit and strike headings on matched native racket services."""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .court_turn import CourtTurnActor, CourtTurnPolicy
from .native_duel import episode
from .native_duel_receive import Reception

CASES = {
  "fixed": None,
  "staged": CourtTurnPolicy(
    travel_angle=1.80,
    strike_angle=0.58,
    max_yaw_rate=2.1,
    settle_time=0.28,
    threshold=0.30,
    onset_distance=0.65,
    recovery_angle=0.50,
    brake_before_turn=0.67,
  ),
  "short": CourtTurnPolicy(
    travel_angle=1.12,
    strike_angle=0.36,
    max_yaw_rate=1.90,
    settle_time=0.33,
    threshold=0.30,
    onset_distance=0.68,
    recovery_angle=0.35,
  ),
  "turn": CourtTurnPolicy(),
  "pivot": CourtTurnPolicy(
    travel_angle=2.5,
    strike_angle=1.04,
    max_yaw_rate=3.0,
    settle_time=0.19,
    threshold=0.16,
    onset_distance=0.48,
    recovery_angle=1.1,
  ),
}


def play(task):
  seed, case, turn, actors, rx, video = task
  server = seed % 2
  diagonal = seed // 2 % 2
  policy = Reception(rx, seed, keep_service_return=True)
  result = episode(
    (seed, case, actors, 8.0, 1, video),
    server_and_score=(server, [diagonal, diagonal]),
    reception=policy,
    turning=turn,
  )
  config = (
    dict(actor="contextual_turn_v1")
    if isinstance(turn, CourtTurnActor)
    else (asdict(turn) if turn else None)
  )
  result.update(turning=config, server=server)
  return result


def net3(r):
  if r["hits"] < 3:
    return False
  shot = r["strokes"][2]
  end = r["strokes"][3]["time"] if r["hits"] >= 4 else np.inf
  return any(
    shot["time"] < c["time"] <= end
    and c["within_singles"]
    and c["cork_clearance_m"] > 0
    for c in r["crossings"]
  )


def pursuit_measurements(row):
  """Measure the active receiver between the opponent's strike and next impact.

  Scoring and service contacts never substitute for lower-body measurements.
  A forward pursuit interval requires motion measured by the pelvis to agree
  with its measured heading for at least two adjacent 100 ms samples.
  """
  yaw = np.asarray(row["turn_motion"]["path_50hz"])
  xy = np.asarray(row["pelvis_xy_10hz"])
  if len(row["strokes"]) < 2 or len(yaw) < 2 or len(xy) < 3:
    return []
  pos = xy[:, 1:].reshape(-1, 2, 2)
  dt = np.diff(xy[:, 0])
  v = np.diff(pos, axis=0) / dt[:, None, None]
  mid = (xy[1:, 0] + xy[:-1, 0]) * 0.5
  result = []
  for k, hit in enumerate(row["strokes"][1:], start=1):
    side = 1 if hit["side"] == "near" else 0
    start = hit["time"]
    end = row["strokes"][k + 1]["time"] if k + 1 < row["hits"] else row["seconds"]
    keep = (mid >= start) & (mid <= end)
    if not keep.any():
      continue
    local_yaw = np.interp(mid[keep], yaw[:, 0], np.unwrap(np.deg2rad(yaw[:, 1 + side])))
    relative_net = np.arctan2(np.sin(local_yaw), np.cos(local_yaw))
    head = local_yaw + side * np.pi
    velocity = v[keep, side]
    speed = np.linalg.norm(velocity, axis=1)
    along = velocity[:, 0] * np.cos(head) + velocity[:, 1] * np.sin(head)
    aligned = along >= np.cos(np.deg2rad(45)) * speed
    running_direction = (
      (speed >= 0.75) & (abs(relative_net) >= np.deg2rad(35)) & aligned
    )
    streak = 0.0
    longest = 0.0
    for value, span in zip(running_direction, dt[keep], strict=True):
      streak = streak + span if value else 0.0
      longest = max(streak, longest)
    server = row.get("server", int(row["strokes"][0]["side"] == "far"))
    result.append(
      dict(
        side=side,
        third=k == 1,
        server=server == side,
        max_facing_away_deg=float(np.rad2deg(abs(relative_net)).max()),
        peak_change_from_return_deg=float(
          np.rad2deg(
            abs(
              local_yaw
              - np.interp(start, yaw[:, 0], np.unwrap(np.deg2rad(yaw[:, 1 + side])))
            )
          ).max()
        ),
        longest_forward_pursuit_s=round(longest, 3),
        forward_pursuit_s=round(float(dt[keep][running_direction].sum()), 3),
        returned=bool(k + 1 < row["hits"]),
      )
    )
  return result


def metrics(rows):
  yaw = []
  speeds = []
  turn_back = []
  body_speed = []
  for r in rows:
    a = np.asarray(r["turn_motion"]["path_50hz"])
    angle = a[:, 1:3]
    yaw.append(np.abs(angle).max(axis=0))
    speeds.append(
      np.abs(
        np.diff(np.unwrap(np.deg2rad(angle), axis=0), axis=0)
        / np.diff(a[:, 0])[:, None]
      ).max(axis=0)
    )
    turn_back.append(
      [
        any(
          abs(angle[i, s]) > 25 and np.min(abs(angle[i:, s])) < 0.6 * abs(angle[i, s])
          for i in range(len(angle))
        )
        for s in (0, 1)
      ]
    )
    position = np.asarray(r["pelvis_xy_10hz"])
    body_speed.append(
      np.linalg.norm(
        np.diff(position[:, 1:].reshape(-1, 2, 2), axis=0)
        / np.diff(position[:, 0])[:, None, None],
        axis=2,
      ).max(axis=0)
    )
  y = np.asarray(yaw)
  turns = [pursuit_measurements(r) for r in rows]
  active = [p for ps in turns for p in ps]
  appreciable = sum(
    any(p["longest_forward_pursuit_s"] >= 0.199 for p in ps) for ps in turns
  )
  controlled = [
    ps for r, ps in zip(rows, turns, strict=True) if r["outcome"]["reason"] != "fall"
  ]
  return dict(
    points=len(rows),
    active_pursuits=len(active),
    points_with_continuous_forward_pursuit_200ms=appreciable,
    no_fall_points_with_continuous_forward_pursuit_200ms=sum(
      any(p["longest_forward_pursuit_s"] >= 0.199 for p in ps) for ps in controlled
    ),
    no_fall_points_with_active_turn_45deg=sum(
      any(p["peak_change_from_return_deg"] >= 45 for p in ps) for ps in controlled
    ),
    no_fall_points_with_legal3_and_active_turn_45deg=sum(
      net3(r)
      and r["outcome"]["reason"] != "fall"
      and any(p["peak_change_from_return_deg"] >= 45 for p in ps)
      for r, ps in zip(rows, turns, strict=True)
    ),
    active_pursuit_total_seconds=round(sum(p["forward_pursuit_s"] for p in active), 3),
    winners=Counter(str(r["winner"]) for r in rows),
    server_wins=sum(r["winner"] == r["server"] for r in rows),
    over_net_mean=float(np.mean([r["returns"] for r in rows])),
    max_net=max(r["returns"] for r in rows),
    hit3=sum(r["hits"] >= 3 for r in rows),
    legal3=sum(net3(r) for r in rows),
    peak_yaw_per_point_mean_deg=y.mean(axis=0).round(1).tolist(),
    peak_yaw_per_point_median_deg=np.median(y, axis=0).round(1).tolist(),
    max_yaw_deg=y.max(axis=0).round(1).tolist(),
    points_with_any_yaw_gt_30=int(np.sum(y.max(axis=1) > 30)),
    points_with_any_yaw_gt_45=int(np.sum(y.max(axis=1) > 45)),
    points_turn_back_from_25=int(np.any(turn_back, axis=1).sum()),
    peak_yaw_rate_mean_rad_s=np.mean(speeds, axis=0).round(2).tolist(),
    peak_speed_mean_mps=np.mean(body_speed, axis=0).round(2).tolist(),
    mean_path=np.mean([r["pelvis_path_length_m"] for r in rows], axis=0)
    .round(3)
    .tolist(),
    terminal=Counter(r["outcome"]["reason"] for r in rows),
  )


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument(
    "--tactics", type=Path, default=Path("../rally_results/native_duel/state.npz")
  )
  ap.add_argument(
    "--reception",
    type=Path,
    default=Path("../rally_results/native_duel_reception/reception.npz"),
  )
  ap.add_argument("--seed", type=int, default=794800)
  ap.add_argument("--points", type=int, default=24)
  ap.add_argument("--parallel", type=int, default=12)
  ap.add_argument("--cases", nargs="*", choices=CASES, default=["fixed", "turn"])
  ap.add_argument("--policy", type=Path)
  ap.add_argument("--policy-name", default="loaded")
  ap.add_argument("--video", action="store_true")
  a = ap.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  with np.load(a.tactics) as f:
    actors = f["actors"]
  with np.load(a.reception) as f:
    rx = f["actors"]
  cases = {k: CASES[k] for k in a.cases}
  if a.policy:
    cases[a.policy_name] = CourtTurnPolicy.load(a.policy)
  if not cases:
    ap.error("Choose a built-in case or a policy file")
  torch.set_num_threads(1)
  tasks = [
    (s, key, t, actors, rx, None)
    for s in range(a.seed, a.seed + a.points)
    for key, t in cases.items()
  ]
  logs = []
  partial = a.out / "points.partial.jsonl"
  with mp.get_context("fork").Pool(a.parallel) as pool, partial.open("w") as file:
    for row in pool.imap(play, tasks):
      logs.append(row)
      print(json.dumps(row), file=file, flush=True)
  partial.replace(a.out / "points.jsonl")
  summary = {key: metrics([r for r in logs if r["run"] == key]) for key in cases}
  (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary), flush=True)
  if a.video:
    for key, t in cases.items():
      if t is None:
        continue
      subset = [r for r in logs if r["run"] == key]

      def film_rank(row):
        achieved = max(
          (
            p["peak_change_from_return_deg"]
            for p in pursuit_measurements(row)
            if p["returned"]
          ),
          default=0,
        )
        return (
          net3(row) and row["outcome"]["reason"] == "landed_in" and achieved >= 35,
          net3(row) and row["outcome"]["reason"] == "landed_in",
          net3(row),
          row["returns"],
          achieved,
        )

      r = max(subset, key=film_rank)
      path = a.out / (key + "_match.mp4")
      reproduced = play((r["seed"], key, t, actors, rx, path))
      assert (
        reproduced["winner"] == r["winner"]
        and reproduced["returns"] == r["returns"]
        and np.allclose(
          [s["position"] for s in r["strokes"]],
          [s["position"] for s in reproduced["strokes"]],
          rtol=0,
          atol=1e-8,
        )
      )
      t.save(a.out / (key + "_policy.json"))
      (a.out / (key + "_movie.json")).write_text(
        json.dumps(
          {
            k: r[k] for k in ("seed", "returns", "hits", "winner", "seconds", "outcome")
          },
          indent=2,
        )
        + "\n"
      )


if __name__ == "__main__":
  main()
