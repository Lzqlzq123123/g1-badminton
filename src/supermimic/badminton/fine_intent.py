"""Train athlete policies on the Fine-Badminton temporally annotated rallies."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .athletes import FAMILIES
from .intent_rl import IntentPolicy, features, scores, train

RELEASE = "https://doi.org/10.5281/zenodo.20292976"
SCORE_RECORDS = "https://github.com/SahilMotyar/bwf-match-data/blob/main/matches.csv"
RULE = "https://system.bwfbadminton.com/documents/folder_1_81/Regulations/Simplified-Rules/Simplified%20Rules%20of%20Badminton%20-%20Dec%202015.pdf"
LIN, LEE = "lin_dan", "lee_chong_wei"
# Source row ranges are zero-based and upper/lower are the authors' annotation
# frame. Match names come only from the authors' named filenames. Marked rows
# start at the first annotated stroke of the recorded game/interval. Sources
# do not supply per-row names. Calibration and ambiguity are recorded below.
FIXTURES = {
  1: (
    "2011_superseries_finals_group_a",
    [LEE, "peter_gade"],
    [[24, 22], [21, 14]],
    [(0, 364, LEE), (364, 549, "peter_gade")],
    "train",
    SCORE_RECORDS,
    "Second-game opening serve lower after Lee won game 1; upper in game 1 served after at least 23 won rallies (Gade scored 22), lower in game 2 after at least 16 (Gade scored 14).",
  ),
  2: (
    "2011_superseries_finals_group_b",
    [LIN, "kenichi_tago"],
    [[21, 11], [21, 13]],
    [(0, 405, "kenichi_tago"), (405, 795, LIN)],
    "train",
    SCORE_RECORDS,
    "Second-game opening serve upper after Lin won game 1. Known subsequent servers are lower 19 times in game 1 (Tago scored 11), upper 18 in game 2 (Tago scored 13). Occasional inconsistent serve labels do occur.",
  ),
  3: (
    "2014_australian_open_final",
    [LIN, "simon_santoso"],
    [[22, 24], [21, 16], [21, 7]],
    [
      (0, 537, "simon_santoso"),
      (537, 925, LIN),
      (925, 1158, "simon_santoso"),
      (1158, 1333, LIN),
    ],
    "train",
    SCORE_RECORDS,
    "Game 2 opens with upper return-of-serve (Santoso served lower after game 1). Game 3 opens with lower serve after Lin won game 2. At game-3 interval 15/28 reconstructed bouts precede a 2919-frame pause and positions reverse. Upper served after at least 18 points in game 2 (Santoso scored 16).",
  ),
  4: (
    "2018_asian_championships_semifinal",
    [LEE, "kento_momota"],
    [[19, 21], [14, 21]],
    [(0, 586, LEE), (586, 995, "kento_momota")],
    "train",
    "https://badmintonasia.org/2018/04/29/momota-too-hot-to-handle-for-chong-wei-in-wuhan/",
    "Reviewed the complete archive video. White jersey 'LEE C W MALAYSIA' "
    "at frame 42025 is upper at 41880, 42542 and 52373 (19-20). Last "
    "game-one stroke ends at 52439. At 53598 white is lower and the upper "
    "side serves. Score at 55060 shows 19-21 and 0-2. Second game "
    "begins at 53584, zero-based annotation 586. Rate is 30000/1001.",
  ),
  5: (
    "2011_world_championships_final",
    [LIN, LEE],
    [[20, 22], [21, 14], [23, 21]],
    [],
    "excluded_duplicate_ggab",
    "https://www.getgoodatbadminton.com/matches/lee-chong-wei-vs-lin-dan-2011-08-14",
    "The same match contributes separately labelled direction totals from GGAB. Exclude this entire Fine-Badminton file.",
  ),
  6: (
    "2010_asian_games_final",
    [LIN, LEE],
    [[21, 13], [15, 21], [21, 10]],
    [(0, 517, LIN), (517, 866, LEE)],
    "holdout",
    "https://www.antaranews.com/berita/234384/lin-dan-akhirnya-juara-asian-games",
    "Lower serves first after Lin won game 1; upper served after at least 19 wins in game 1 (Lee scored 13). Keep game 1 and early game 2 only. Stop at first ambiguous late pause. This competition-year is held out from all weights.",
  ),
  7: (
    "2014_asian_games_semifinal",
    [LIN, LEE],
    [[22, 20], [12, 21], [21, 9]],
    [(0, 617, LIN), (617, 904, LEE), (904, 1111, LIN), (1111, 1217, LEE)],
    "train",
    "https://www.thestar.com.my/Sport/Badminton/2014/09/28/Chong-wei-falls-to-Lin-Dan-in-semifinals/",
    "First game won by Lin, who serves lower to start game 2. Lee wins game 2 and serves lower to open game 3. Game-3 interval at 16/30 bouts is a 2747-frame break; server switches ends and first 11 reached by upper Lin. Game 2 upper served after at least 18 wins, Lin scored 12.",
  ),
  8: (
    "2014_china_open_semifinal",
    [LIN, "chou_tien_chen"],
    [[21, 17], [21, 17]],
    [(490, 921, "chou_tien_chen")],
    "train",
    SCORE_RECORDS,
    "Game 2 begins after 38 bouts and a 3480-frame interval. Lower serves first after Lin won game 1. Lower serves after at least 20 wins in game 2, exceeding Chou’s 17. Game 1 end assignment disagrees with the inferred serve counts and is excluded.",
  ),
  9: (
    "2017_world_championships_final",
    [LIN, "viktor_axelsen"],
    [[20, 22], [16, 21]],
    [(0, 368, "viktor_axelsen"), (368, 763, LIN)],
    "train",
    "https://www.yonex.com/news/viktor-axelsen-beats-lin-dan-in-the-total-bwf-world-championships/",
    "Game 2 lower serves first after Axelsen won game 1. Independent existing annotated first-game excerpt records Lin near in the same final (glasgow2017_final_12m_18m).",
  ),
  10: (
    "unidentified_video",
    [],
    [],
    [],
    "excluded_unnamed",
    "",
    "No named fixture in original archive member.",
  ),
}
TYPES = {
  "lift": (
    "Lift",
    "Lift Return of Smash",
    "Lift Return of Serve",
    "Defensive Lift",
    "挑高球",
    "接杀挑高球",
    "接发球挑球",
    "防守回挑",
  ),
  "smash": (
    "Jump Smash",
    "Short Smash",
    "Smash(Full-length)",
    "Smash Return of Serve",
    "中场腾空抽杀球",
    "短杀",
    "长杀",
    "接发球击杀球",
  ),
  "net": (
    "Net Shot",
    "Soft Net Shot",
    "Net Shot Return of Serve",
    "Soft Net Shot Return of Serve",
    "Overhead Cross-court Net Shot",
    "Underhead Cross-court Net Shot",
    "Cross-court Net Return of Serve",
    "搓球",
    "放小球",
    "接发球搓小球",
    "接发球放小球",
    "高手位勾球",
    "低手位勾球",
    "接发球勾球",
  ),
  "clear": (
    "Flat Clear",
    "High Clear",
    "Clear Return of Serve",
    "高远球",
    "平高球",
    "接发球击高远球",
  ),
  "drop": ("Drop Shot", "Drop Shot Return of Serve", "吊球", "接发球击吊球"),
  "drive": ("Drive", "Drive Return of Smash", "抽球", "防守回抽"),
  "service": (
    "Short Serve",
    "Flat Serve",
    "High Serve",
    "发小球",
    "发平高球",
    "发高远球",
  ),
}
LABELS = {v: k for k, vs in TYPES.items() for v in vs}


def is_smash(label):
  """Recognize the player's attack, excluding defensive returns of a smash."""
  return label == 'Smash' or LABELS.get(label) == 'smash'
FINE_FAMILIES = [k for k in FAMILIES if k in TYPES]


def check_wuhan(rows):
  """This side assignment is specific to the released 995-label edit."""
  if (len(rows) != 995 or int(rows[0]['start']) != 849
      or int(rows[585]['end']) != 52439 or int(rows[586]['start']) != 53584
      or rows[586]['label'] != 'Short Serve' or rows[586]['location'] != 'Upper Half'
      or int(rows[-1]['end']) != 92925):
    raise ValueError('The reviewed game boundary does not match these annotations')


def parse_fine(data_dir, *, include_wuhan=True):
  src = data_dir / "source" / "fine_badminton"
  index = json.loads((src / "archive_index.json").read_text())
  events = []
  audit = {}
  for i, (
    slug,
    roster,
    game_scores,
    sections,
    split,
    result_url,
    reason,
  ) in FIXTURES.items():
    member = index["members"][i - 1]
    path = src / member["local"]
    assert (
      path.name == f"match{i:02d}.csv"
      and hashlib.sha256(path.read_bytes()).hexdigest() == member["sha256"]
    )
    rows = list(csv.DictReader(path.open()))
    if i == 4:
      if include_wuhan:
        check_wuhan(rows)
      else:
        sections, split, reason = [], "excluded_uncertain_game_boundary", "Legacy split"
    counts = Counter()
    seen = set()
    region_stats = []
    for a, b, upper in sections:
      assert upper in roster and 0 <= a < b <= len(rows)
      lower = next(p for p in roster if p != upper)
      start = int(rows[a]["start"])
      stop = int(rows[b - 1]["end"])
      servers = Counter()
      bouts = 0
      for j in range(a, b):
        e = rows[j]
        label = e["label"]
        side = e["location"]
        family = LABELS.get(label)
        if side not in ("Upper Half", "Lower Half", "上半区", "下半区"):
          raise ValueError(f"Unexpected court end in {slug} source row {j + 1}")
        key = (e["start"], e["end"], side)
        if (
          key in seen
          or int(e["start"]) >= int(e["end"])
          or (j and int(e["start"]) < int(rows[j - 1]["start"]))
        ):
          counts["invalid_or_duplicate_timestamps"] += 1
          continue
        seen.add(key)
        player = upper if side in ("Upper Half", "上半区") else lower
        prev = rows[j - 1] if j > a else None
        gap = int(e["start"]) - int(prev["end"]) if prev else 1000000
        if gap > 85:
          bouts += 1
          if j > a and (
            family == "service"
            or "Return of Serve" in label
            or label.startswith("接发球")
          ):
            server = (
              player if family == "service" else (upper if player == lower else lower)
            )
            servers[server] += 1
        if player not in (LIN, LEE):
          continue
        if family not in FINE_FAMILIES:
          counts[f"{player}/unmapped_or_serve"] += 1
          continue
        # Exclude mislabeled double serves etc from incoming context. Opposing
        # contiguous previous stroke is needed unless current label names it.
        previous = None
        if prev and prev["location"] != side and -4 <= gap <= 48:
          previous = LABELS.get(prev["label"])
        explicit = (
          "service"
          if "Return of Serve" in label or label.startswith("接发球")
          else "smash"
          if "Return of Smash" in label or label.startswith("接杀")
          else None
        )
        if explicit:
          previous = explicit if previous in (None, explicit) else None
        counts[player] += 1
        events.append(
          dict(
            player=player,
            family=family,
            previous=previous,
            match=slug,
            split=split,
            row=j + 1,
            source_member=member["local"],
            start_frame=int(e["start"]),
            end_frame=int(e["end"]),
          )
        )
      region_stats.append(
        dict(
          first_row_1_based=a + 1,
          last_row_1_based=b,
          first_frame=start,
          last_frame=stop,
          upper=upper,
          lower=lower,
          bouts_by_85_frame_gap=bouts,
          known_subsequent_servers=dict(servers),
        )
      )
    audit[slug] = dict(
      split=split,
      roster=roster,
      scores_in_roster_order=game_scores,
      source_result_url=result_url,
      raw_member=member["member"],
      raw_rows=len(rows),
      calibration=reason,
      sections=region_stats,
      counts=dict(counts),
    )
  return events, audit


def tensors(rows):
  return torch.tensor(
    np.stack([features(previous=r["previous"]) for r in rows])
  ), torch.tensor([FINE_FAMILIES.index(r["family"]) for r in rows])


def expand(data_dir, out, *, include_wuhan=True):
  events, audit = parse_fine(data_dir, include_wuhan=include_wuhan)
  train_rows = [r for r in events if r["split"] == "train"]
  data = {p: tensors([r for r in train_rows if r["player"] == p]) for p in (LIN, LEE)}
  family_indices = [FAMILIES.index(f) for f in FINE_FAMILIES]
  report = train(data_dir, out, fine=(data, family_indices))
  for p in (LIN, LEE):
    policy = IntentPolicy.load(out / f"{p}.pt")
    held = [r for r in events if r["player"] == p and r["split"] == "holdout"]
    x, y = tensors(held)
    label = F.one_hot(y, len(FINE_FAMILIES))
    with torch.no_grad():
      predictions = policy(x)[0][:, family_indices]
      counts = torch.bincount(data[p][1], minlength=len(FINE_FAMILIES)).float() + 1
      result = {
        "conditioned_family": scores(predictions, label),
        "training_frequency": scores(counts.log().expand_as(predictions), label),
      }
    train_r = [r for r in train_rows if r["player"] == p]
    report["athletes"][p].update(
      fine_train_events=len(train_r),
      fine_train_by_match=dict(Counter(r["match"] for r in train_r)),
      fine_prev_known=sum(r["previous"] is not None for r in train_r),
      fine_class_counts=dict(Counter(r["family"] for r in train_r)),
      fine_heldout_2010_asian_games=result,
      unique_training_stroke_events=len(train_r)
      + report["athletes"][p]["train_ding"]["shot_events"],
    )
  membership = {}
  for event in events:
    source = event["source_member"]
    group = membership.setdefault(
      source,
      {"fixture": event["match"], "split": event["split"], "source_rows_1_based": {}},
    )
    group["source_rows_1_based"].setdefault(event["player"], []).append(event["row"])
  (out / "sample_index.json").write_text(
    json.dumps(membership, separators=(",", ":")) + "\n"
  )
  report["sample_index"] = "sample_index.json"
  report["fine_source"] = dict(
    doi=RELEASE,
    authors="Tianyu Wang, Junjie Wu, Jingquan Gao, Shishuo Li (2026)",
    license="CC BY-NC 4.0; README also requests no redistribution of dataset or substantial portions without written permission and allows research training. Raw files are local. Named fixtures from the released filenames, calibration uses anonymous court-end statistics with competition scores. No face or athlete recognition.",
    rule=RULE,
    mapped_families=FINE_FAMILIES,
    classification="Fine-Badminton lacks an unambiguous general block category; partial cross entropy normalises only six covered classes. Other athletes, serves and ambiguous labels are excluded. Ding supplies the independently labelled seven-way supervised objective. The new rows do not have metric court XY, so they do not participate in positioning loss.",
    fixtures=audit,
  )
  report["public_source_rosters"] = json.loads(
    (data_dir / "source" / "shuttleset_player_audit.json").read_text()
  )
  report["coachai_env"] = dict(
    source="https://github.com/wywyWang/CoachAI-Projects/tree/main/CoachAI%20Badminton%20Environment",
    data="Authors specify ShuttleSet (same checked roster), and shipped First2Ball/demo.csv names Kento MOMOTA and CHOU Tien Chen only.",
    target_athlete_hits=0,
  )
  (out / "evaluation.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  return report


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("../athlete_data"))
  parser.add_argument(
    "--out", type=Path, default=Path("../checkpoints/athletes_intent_expanded")
  )
  parser.add_argument("--legacy-split", action="store_true",
                      help="Reproduce checkpoints predating the Wuhan game review")
  args = parser.parse_args()
  res = expand(args.data, args.out, include_wuhan=not args.legacy_split)
  for athlete, d in res["athletes"].items():
    print(
      athlete,
      d["unique_training_stroke_events"],
      d["fine_heldout_2010_asian_games"],
      d["metrics"]["family"],
    )
