"""Read named, rally-level annotations released by Ding, Takeda and Fujii."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from supermimic.badminton.athletes import FAMILIES

PAPER = "https://doi.org/10.1109/ACCESS.2022.3175314"
REPOSITORY = "https://github.com/Ning-D/Evaluate_Badminton_Stroke"
DOWNLOAD = "https://www.dropbox.com/sh/vxxgnnsn8ze0usl/AAD7ew6tQsgymsacemU0y6uSa?dl=1"
ARCHIVE = "ding2022_strokes.zip"
# Dataset IDs and athlete names are also paired in the original authors' plot.py.
# S1 is the already-used 2018 All England quarter-final and is excluded.
MATCHES = {
  3: ("LIN D.", "SHI Y.Q."),
  7: ("HUANG Y.X.", "LIN D."),
  8: ("LEE D.K.", "LEE C.W."),
  9: ("VITTINGHUS", "LIN D."),
}
ATHLETES = {"lin_dan": "LIN D.", "lee_chong_wei": "LEE C.W."}
SHOT_TYPES = {f.title(): f for f in FAMILIES if f != "net"} | {"Net Shot": "net"}


def load_additional_tactics(data_dir, player):
  """Return observed family marginals, opposing-shot/response pairs and provenance.

  Each rally file is independent. Noncanonical labels (serve, push and net kill)
  break adjacency and do not contribute a guessed action, side or shot direction.
  """
  name = ATHLETES[player]
  counts = np.zeros(len(FAMILIES), dtype=np.int64)
  transitions = np.zeros((len(FAMILIES), len(FAMILIES)), dtype=np.int64)
  audit = {}
  with ZipFile(Path(data_dir) / "source" / ARCHIVE) as archive:
    for match, players in MATCHES.items():
      if name not in players:
        continue
      prefix = f"stroke{match}/"
      files = sorted(
        path
        for path in archive.namelist()
        if path.startswith(prefix) and path.endswith(".csv")
      )
      if not files:
        raise ValueError(f"Missing annotated rallies for {prefix}")
      source_rows = used = pairs = both_rows = 0
      excluded = {}
      for path in files:
        with archive.open(path) as raw:
          rows = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))
        previous = None
        for n, row in enumerate(rows, start=1):
          hitter, raw_type = row["Player name"], row["Stroke Type"]
          if (
            row["Row"] != "Hit"
            or hitter not in players
            or int(row["Instance number"]) != n
            or row["Player"] not in {"F", "B"}
          ):
            raise ValueError(f"Inconsistent stroke identity in {path}, row {n}")
          family = SHOT_TYPES.get(raw_type)
          time = float(row["Start time"])
          if previous and (
            time <= previous[0] or hitter == previous[1] or row["Player"] == previous[3]
          ):
            raise ValueError(f"Nonalternating or unordered strokes in {path}, row {n}")
          both_rows += 1
          if hitter == name:
            source_rows += 1
            if family:
              used += 1
              j = FAMILIES.index(family)
              counts[j] += 1
              if previous and previous[2]:
                transitions[FAMILIES.index(previous[2]), j] += 1
                pairs += 1
            else:
              excluded[raw_type] = excluded.get(raw_type, 0) + 1
          previous = time, hitter, family, row["Player"]
      audit[f"Ding2022-S{match}"] = dict(
        players=list(players),
        annotated_rallies=len(files),
        both_players_rows=both_rows,
        athlete_rows=source_rows,
        family_labels=used,
        adjacent_response_pairs=pairs,
        excluded_labels=excluded,
      )
  return (
    counts,
    transitions,
    dict(
      source=REPOSITORY,
      paper=PAPER,
      download=DOWNLOAD,
      archive=ARCHIVE,
      archive_sha256="35e76017fdc55362664e985c0e94019c78022347194d93a3506fab4d03c090d3",
      matches=audit,
      known_label_dimensions=["shot_family", "previous_shot_family"],
      heldout_overlap=0,
    ),
  )


def load_rear_family_counts(data_dir, player):
  """Load rear-court counts by (forehand, backhand, around-head) × (clear, smash, drop)."""
  path = Path(data_dir) / "source" / "li2012_all_england_rearcourt.json"
  source = json.loads(path.read_text())
  data = source[player]
  raw = np.asarray(data["table1"], dtype=np.int64)
  if (
    raw.shape != (3, 4)
    or np.any(raw < 0)
    or not np.array_equal(raw.sum(axis=1), data["table1_hand_totals"])
    or not np.array_equal(raw.sum(axis=0), data["table3_family_totals"])
  ):
    raise ValueError(f"Inconsistent published rearcourt counts for {player}")
  counts = np.stack([raw[:, 0] + raw[:, 1], raw[:, 3], raw[:, 2]], axis=1)
  metadata = {key: val for key, val in source.items() if key not in ATHLETES}
  metadata.update(
    file=path.name,
    families=["clear", "smash", "drop"],
    counted_strokes=int(counts.sum()),
  )
  return counts, metadata
