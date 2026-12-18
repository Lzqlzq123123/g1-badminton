"""Learn the time between a named hit and the opponent's next real contact."""

import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .additional_tactics import ARCHIVE, ATHLETES, MATCHES, SHOT_TYPES
from .athletes import FAMILIES


def stroke_intervals(folder, player, heldout=False):
  roster = {1: ("LIN D.", "LEE C.W.")} if heldout else MATCHES
  intervals = {name: [] for name in FAMILIES}
  with ZipFile(Path(folder) / "source" / ARCHIVE) as archive:
    for match, players in roster.items():
      if ATHLETES[player] not in players:
        continue
      for file in sorted(archive.namelist()):
        if not (file.startswith(f"stroke{match}/") and file.endswith(".csv")):
          continue
        with archive.open(file) as f:
          events = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
        for a, b in zip(events[:-1], events[1:], strict=True):
          family = SHOT_TYPES.get(a["Stroke Type"])
          if family is None or a["Player name"] != ATHLETES[player]:
            continue
          if (
            int(b["Instance number"]) != int(a["Instance number"]) + 1
            or a["Player name"] == b["Player name"]
            or a["Player"] == b["Player"]
          ):
            raise ValueError(f"Invalid consecutive hits in {file}")
          seconds = float(b["Start time"]) - float(a["Start time"])
          if seconds <= 0:
            raise ValueError(f"Nonmonotone hit clock in {file}")
          intervals[family].append(seconds)
  return intervals


def fit_rhythm(folder, player):
  rows = stroke_intervals(folder, player)
  heldout = stroke_intervals(folder, player, heldout=True)
  usual = float(np.median([x for durations in rows.values() for x in durations]))
  families = {}
  errors, blind_errors = [], []
  for f, times in rows.items():
    n = len(times)
    # Sparse stroke types shrink towards the athlete's overall median time.
    estimate = (n * np.median(times) + 5 * usual) / (n + 5) if n else usual
    families[f] = dict(
      n=n,
      seconds=float(estimate),
      observed_quartiles_s=np.quantile(times, [0.25, 0.50, 0.75]).tolist() if n else [],
    )
    errors.extend(abs(t - estimate) for t in heldout[f])
    blind_errors.extend(abs(t - usual) for t in heldout[f])
  return dict(
    families=families,
    median_all=usual,
    unit="seconds from racket hit to next opponent hit",
  ), dict(
    training_pairs=sum(len(x) for x in rows.values()),
    s1_test_pairs=len(errors),
    family_conditioned_mae_s=float(np.mean(errors)),
    pooled_mae_s=float(np.mean(blind_errors)),
  )
