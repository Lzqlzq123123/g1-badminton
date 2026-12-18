"""Fit each player's pursuit-heading decision on scored native G1 badminton points."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .court_turn import CourtTurnActor
from .native_duel_receive import learn
from .native_turn_eval import play


def export_observed_points(directory, points, output):
  """Reconstruct the committed actor after the requested number of observations."""
  with np.load(directory / "trainer.npz") as f:
    batch = int(f["batch"])
    final_generation = int(f["gen"])
    seed = int(f["seed"])
    final_actor = f["weights"]
    final_m = f["m"]
    final_v = f["v"]
    final_baseline = f["baseline"]
  if not 0 <= points <= batch * final_generation:
    raise ValueError("Checkpoint does not contain that many observed points")
  weights = np.zeros_like(final_actor)
  m = np.zeros_like(weights)
  v = np.zeros_like(weights)
  baseline = np.zeros(2)
  updates = points // batch
  with (directory / "training.jsonl").open() as log:
    for g in range(updates):
      rows = [json.loads(log.readline()) for _ in range(batch)]
      if [r["seed"] for r in rows] != list(
        range(seed + g * batch, seed + (g + 1) * batch)
      ):
        raise ValueError("Training data and checkpoint configuration do not match")
      learn(
        [dict(r, reception_decisions=r["turn_decisions"]) for r in rows],
        g,
        weights,
        baseline,
        m,
        v,
      )
  if updates == final_generation and any(
    not np.array_equal(a, b)
    for a, b in (
      (weights, final_actor),
      (m, final_m),
      (v, final_v),
      (baseline, final_baseline),
    )
  ):
    raise ValueError("Reconstructed optimiser does not reproduce its saved final state")
  CourtTurnActor(weights).save(output)
  return updates * batch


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
  ap.add_argument("--seed", type=int, default=792600)
  ap.add_argument("--batch", type=int, default=12)
  ap.add_argument("--parallel", type=int, default=12)
  ap.add_argument("--generations", type=int, default=8)
  ap.add_argument("--resume", action="store_true")
  ap.add_argument(
    "--export-at",
    type=int,
    help="Reconstruct the committed actor after N point observations",
  )
  ap.add_argument("--export-path", type=Path)
  a = ap.parse_args()
  if a.export_at is not None:
    if a.export_path is None:
      ap.error("--export-at requires --export-path")
    trained_on = export_observed_points(a.out, a.export_at, a.export_path)
    print("exported policy updated on", trained_on, "points")
    return
  a.out.mkdir(parents=True, exist_ok=True)
  with np.load(a.tactics) as f:
    actors = f["actors"]
  with np.load(a.reception) as f:
    rx = f["actors"]
  weights = np.zeros((2, CourtTurnActor.nfeatures, len(CourtTurnActor.policies)))
  m = np.zeros_like(weights)
  v = np.zeros_like(weights)
  baseline = np.zeros(2)
  start = 0
  snapshot = a.out / "trainer.npz"
  logfile = a.out / "training.jsonl"
  if a.resume:
    with np.load(snapshot) as f:
      weights, m, v, baseline, start = (
        f["weights"],
        f["m"],
        f["v"],
        f["baseline"],
        int(f["gen"]),
      )
      if a.seed != f["seed"] or a.batch != f["batch"]:
        raise ValueError("Resume with the same seed and batch size")
    with logfile.open("r+b") as file:
      for _ in range(start * a.batch):
        if not file.readline():
          raise ValueError("Missing committed training points")
      file.truncate(file.tell())
  else:
    CourtTurnActor(weights).save(a.out / "initial.json")
  torch.set_num_threads(1)
  with (
    mp.get_context("fork").Pool(a.parallel) as pool,
    logfile.open("a" if a.resume else "x") as out,
  ):
    for g in range(start, start + a.generations):
      policy = CourtTurnActor(weights)
      tasks = [
        (a.seed + g * a.batch + i, "selfplay", policy, actors, rx, None)
        for i in range(a.batch)
      ]
      batch = list(pool.imap(play, tasks))
      for row in batch:
        print(json.dumps(row), file=out)
      out.flush()
      # Each discrete gait choice is credited only for its actual player's
      # next contact/net crossing, capped miss proximity, and final point score.
      learn(
        [dict(row, reception_decisions=row["turn_decisions"]) for row in batch],
        g,
        weights,
        baseline,
        m,
        v,
      )
      tmp = a.out / "pending.npz"
      np.savez(
        tmp,
        weights=weights,
        m=m,
        v=v,
        baseline=baseline,
        gen=g + 1,
        seed=a.seed,
        batch=a.batch,
      )
      tmp.replace(snapshot)
      CourtTurnActor(weights).save(a.out / "trained.json")
      print(
        g + 1,
        "hits3",
        sum(r["hits"] >= 3 for r in batch),
        "crossings",
        sum(r["returns"] for r in batch),
        "decisions",
        sum(len(r["turn_decisions"]) for r in batch),
        flush=True,
      )


if __name__ == "__main__":
  main()
