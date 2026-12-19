"""Collect real rally states and label corrections without changing either player's motion.

The estimator, response clock, command and simulated rival are the same as in
deployment. A private dynamics probe supplies the label *before* the contact.
One trial can supply several strokes. All strokes from that trial stay together.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from .g1_cycle_rescue import Projection, available, features, search


def identify(moves, side, tick, name):
  ids = [
    i
    for i, m in enumerate(moves)
    if m.get("shot") == name
    and m["side"] == side
    and abs(m["impact"] * 100 - tick) < 1e-6
  ]
  if len(ids) != 1:
    raise ValueError("Unmatched pre-contact observation")
  return ids[0]


class Annotate:
  def __init__(self, base, side, loops, targets):
    self.window = base.window
    self.base = base
    self.side = side
    self.loops = loops
    self.targets = targets

  def observe(self, p, response, j, state):
    if state is None or j != response.end - self.window:
      raise ValueError("Stale pre-contact state")
    # Evaluate in a scratch MjData. Forward the original unmodified inputs.
    probe = Projection(p, response, j, state, braking=True)
    start = probe.run(np.zeros((1, 14)))[0]
    if available(start, 0.63):
      self.targets.append(
        dict(
          side=self.side,
          tick=response.end,
          start=start,
          goal=probe.goal,
          features=features(probe, start),
          name=response.name,
          **search(probe, start, self.loops),
        )
      )
    self.base.observe(p, response, j, state)


def sample(job):
  from . import g1_cycle_match as match

  key, seed, loops, check = job
  point = (key, seed, False)
  original = match.run(point) if check else None
  base = [p.adapter.rescue for p in match._players]
  targets = []
  try:
    for side, p in enumerate(match._players):
      p.adapter.rescue = Annotate(base[side], side, loops, targets)
    result = match.run(point)
  finally:
    for p, old in zip(match._players, base, strict=True):
      p.adapter.rescue = old
  if check:

    def fingerprint(row):
      fields = [
        "decisions",
        "cycles",
        "velocities",
        "fault",
        "duration",
        "winner",
        "nets",
        "stable",
      ]
      return json.dumps([row[k] for k in fields], default=match.encode, allow_nan=False)

    if fingerprint(original) != fingerprint(result):
      raise ValueError(f"Label collection changed the game for launch {seed}")
  for item in targets:
    turn = identify(result["decisions"], item["side"], item["tick"], item["name"])
    item.update(seed=seed, turn=turn, zone="duel")
  if len({t["turn"] for t in targets}) != len(targets):
    raise ValueError("Repeated correction tick")
  return targets


def collect(args):
  from . import g1_cycle_match as match
  from .g1_cycle_bundle import FILES, REPEATED

  cfg = json.loads((args.preset / "summary.json").read_text())["config"]
  if (
    cfg["play"] != "duel"
    or not cfg["position_sensor"]
    or not cfg.get("rescue")
    or not cfg.get("policy")
    or not 1 <= args.loops <= 10
    or min(args.workers, args.chunk, args.trials) < 1
    or args.seed < 0
    or not 0 <= args.check <= args.trials
  ):
    raise ValueError(
      "Require measured duel, active wrist policy and valid sampling settings"
    )
  for k in FILES | REPEATED:
    if cfg.get(k):
      cfg[k] = list(map(Path, cfg[k])) if k in REPEATED else Path(cfg[k])
  torch.set_num_threads(1)
  cfg.update(lazy_motions=True)
  match._args = SimpleNamespace(**cfg)
  match._goals = json.loads(cfg["test_goals"].read_text())
  match._players, match._docs = match.make(match._args)
  windows = {p.adapter.rescue.window for p in match._players}
  if len(windows) != 1:
    raise ValueError("Inconsistent correction clocks")
  window = windows.pop()
  args.out.mkdir(exist_ok=args.resume, parents=True)
  settings = json.dumps(
    dict(
      source=cfg,
      seed=args.seed,
      trials=args.trials,
      chunk=args.chunk,
      loops=args.loops,
      window=window,
      check=args.check,
    ),
    default=str,
    indent=2,
  )
  file = args.out / "config.json"
  if args.resume:
    if json.loads(file.read_text()) != json.loads(settings):
      raise ValueError("Mismatched sampling settings")
  else:
    file.write_text(settings)
  keys = cfg["keys"]
  start = monotonic()
  total = later = 0
  with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
    for a in range(0, args.trials, args.chunk):
      b = min(a + args.chunk, args.trials)
      out = args.out / f"samples_{a:06}.npz"
      if not out.exists():
        jobs = [
          (keys[i % len(keys)], args.seed + i, args.loops, i < args.check)
          for i in range(a, b)
        ]
        rows = [r for targets in pool.map(sample, jobs) for r in targets]
        fields = (
          {k: np.stack([r[k] for r in rows]) for k in rows[0]}
          if rows
          else dict(seed=np.empty(0, int), turn=np.empty(0, int))
        )
        temp = out.with_suffix(".part")
        with temp.open("wb") as stream:
          np.savez_compressed(stream, **fields)
        temp.replace(out)
      with np.load(out, allow_pickle=False) as data:
        total += len(data["seed"])
        later += int((data["turn"] >= 2).sum())
      print(
        b,
        total,
        later,
        "checked",
        min(args.check, b),
        round(monotonic() - start, 2),
        flush=True,
      )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--preset", type=Path, required=True)
  p.add_argument("--trials", type=int, default=4096)
  p.add_argument("--seed", type=int, default=15936157)
  p.add_argument("--chunk", type=int, default=64)
  p.add_argument("--loops", type=int, default=7)
  p.add_argument("--workers", type=int, default=7)
  p.add_argument(
    "--check",
    type=int,
    default=12,
    help="Compare both controllers with/without labels on first N starts",
  )
  p.add_argument("--resume", action="store_true")
  collect(p.parse_args())
