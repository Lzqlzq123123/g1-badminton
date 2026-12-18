"""Paired native evaluation of racket-face and net-clearance repair after service."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .native_duel import episode
from .native_duel_receive import Reception


class WristReception(Reception):
  """Change the serving player's swing search only after the opponent's return."""

  def choose(self, planner, data, side):
    super().choose(planner, data, side)
    planner.court.duel_repair_face = self.active_side == side


def run(task):
  seed, repair, offense, gait, seconds, movie = task
  server = seed % 2
  score = (seed // 2 % 2,) * 2
  cls = WristReception if repair else Reception
  policy = cls(gait, seed, active_side=server)
  label = "wrist_repair" if repair else "reception_only"
  row = episode(
    (seed, label, offense, seconds, 1, movie),
    server_and_score=(server, score),
    reception=policy,
  )
  row["server_side"] = server
  row["receive_run"] = label
  return row


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--base", required=True, type=Path)
  ap.add_argument("--reception", required=True, type=Path)
  ap.add_argument("--out", required=True, type=Path)
  ap.add_argument("--seed", type=int, default=698700)
  ap.add_argument("--points", type=int, default=16)
  ap.add_argument("--parallel", type=int, default=12)
  args = ap.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  with np.load(args.base) as f:
    offense = f["actors"]
  with np.load(args.reception) as f:
    gait = f["actors"]
  tasks = [
    (seed, face, offense, gait, 8, None)
    for seed in range(args.seed, args.seed + args.points)
    for face in (False, True)
  ]
  torch.set_num_threads(1)
  rows = []
  pending = args.out / "holdout.partial.jsonl"
  with mp.get_context("fork").Pool(args.parallel) as pool, pending.open("w") as log:
    for row in pool.imap(run, tasks):
      rows.append(row)
      print(json.dumps(row), file=log, flush=True)
  pending.replace(args.out / "holdout.jsonl")
  best = max(
    (r for r in rows if r["receive_run"] == "wrist_repair"),
    key=lambda r: (r["outcome"]["scored"], r["returns"], r["hits"]),
  )
  movie = args.out / "heldout_wrist_repair.part.mp4"
  replay = run((best["seed"], True, offense, gait, 8, str(movie)))
  if (
    replay["outcome"] != best["outcome"]
    or replay["returns"] != best["returns"]
    or not np.allclose(
      [s["position"] for s in replay["strokes"]],
      [s["position"] for s in best["strokes"]],
      atol=1e-8,
      rtol=0,
    )
  ):
    raise RuntimeError("Video does not reproduce the measured held-out point")
  movie.replace(args.out / "heldout_wrist_repair.mp4")
  descriptor = {k: best[k] for k in ("seed", "hits", "returns", "seconds", "outcome")}
  descriptor["selection"] = (
    "longest by net crossings among scored wrist-repair holdout points"
  )
  (args.out / "demonstration.json").write_text(json.dumps(descriptor, indent=2) + "\n")


if __name__ == "__main__":
  main()
