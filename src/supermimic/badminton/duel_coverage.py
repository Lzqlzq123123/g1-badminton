"""Measure racket contacts and footwork in held-out G1 points."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .scene import HALF_LENGTH, HALF_WIDTH, SIDES


def contact_list(row):
  if "contacts" in row:
    return [(int(s), np.asarray([x, y])) for s, x, y, _ in row["contacts"]]
  return [
    (SIDES.index(hit["side"]), np.asarray(hit["position"][:2]))
    for hit in row["strokes"]
  ]


def distribution(values):
  if not values:
    return dict(count=0, median=None, p90=None, max=None)
  m, p, top = np.quantile(values, [0.5, 0.9, 1.0])
  return dict(count=len(values), median=float(m), p90=float(p), max=float(top))


def service_exchange(rows):
  serves = [
    r for r in rows if r.get("initial_serve", {}).get("type") == "native_racket_service"
  ]
  if not serves:
    return None
  returned = thirds = legal_thirds = fourths = 0
  for r in serves:
    hits = r["strokes"]
    if (
      not hits
      or hits[0].get("kind") != "service"
      or r.get("outcome", {}).get("reason") == "service_fault"
    ):
      continue
    server = r["initial_serve"]["server"]
    if len(hits) < 2 or hits[1]["side"] == server:
      continue
    returned += 1
    if len(hits) < 3 or hits[2]["side"] != server:
      continue
    thirds += 1
    until = hits[3]["time"] if len(hits) >= 4 else np.inf
    legal_thirds += any(
      hits[2]["time"] < c["time"] <= until
      and c["within_singles"]
      and c["cork_clearance_m"] > 0
      for c in r["crossings"]
    )
    fourths += len(hits) >= 4 and hits[3]["side"] != server
  return dict(
    physical_service_points=len(serves),
    points_with_receiver_contact=returned,
    points_with_server_third_contact=thirds,
    points_with_legal_third_crossing=legal_thirds,
    points_with_receiver_fourth_contact=fourths,
  )


def summarize(rows):
  returns = [[], []]
  travel = [[], []]
  successive = [[], []]
  forced_move = [[], []]
  steps = [[], []]
  knees = [[], []]
  landings = [[], []]
  floor_observed = False
  seconds = 0.0
  openings = []
  wins = [0, 0]
  samples_with_reply = 0
  for row in rows:
    seconds += row["seconds"]
    paths = row.get("pelvis_path_length_m", row.get("path_m"))
    for side in range(2):
      travel[side].append(paths[side])
      legs = row.get("duel_legs", {}).get(SIDES[side], {})
      steps[side].extend(legs.get("step_m", []))
      knees[side].extend(legs.get("knee_excursion_deg", []))
    won = row["winner"]
    if won in (0, 1):
      wins[won] += 1
    contacts = contact_list(row)
    if "strokes" in row:
      floor_observed = True
      for stroke in row["strokes"]:
        landed = stroke.get("floor_contact_xyz")
        if landed is not None and stroke.get("landed_in_opposing_singles_court"):
          landings[SIDES.index(stroke["side"])].append(landed[:2])
    elif "floor_xyz" in row:
      floor_observed = True
      if (
        row.get("reason") == "landed_in"
        and won in (0, 1)
        and row["floor_xyz"] is not None
      ):
        landings[won].append(row["floor_xyz"][:2])
    if not contacts:
      continue
    openings.append(contacts[0][1])
    before = None
    previous = [None, None]
    had_reply = False
    for i, (side, xy) in enumerate(contacts):
      if before is not None and before != side:
        returns[side].append(xy)
        had_reply = True
        if previous[side] is not None:
          successive[side].append(float(np.linalg.norm(xy - previous[side])))
        if "strokes" in row:
          here = row["strokes"][i].get("pelvis_xy")
          there = row["strokes"][i - 1].get("pelvis_xy")
          if here is not None and there is not None:
            forced_move[side].append(
              float(np.linalg.norm(np.asarray(here)[side] - np.asarray(there)[side]))
            )
      before = side
      previous[side] = xy
    samples_with_reply += had_reply
  report = dict(
    points=len(rows),
    wins=wins,
    undecided=len(rows) - sum(wins),
    points_with_opponent_reply=samples_with_reply,
    observed_seconds=seconds,
    physical_service_exchange=service_exchange(rows),
    sides={},
  )
  for s, name in enumerate(SIDES):
    points = np.asarray(returns[s]).reshape(-1, 2)
    span = np.ptp(points, axis=0).tolist() if len(points) else None
    central_span = (
      (np.quantile(points, 0.9, axis=0) - np.quantile(points, 0.1, axis=0)).tolist()
      if len(points) >= 2
      else None
    )
    in_bounds = points[
      (np.abs(points[:, 0]) <= HALF_LENGTH) & (np.abs(points[:, 1]) <= HALF_WIDTH)
    ]
    zones = np.histogram2d(
      np.abs(in_bounds[:, 0]),
      in_bounds[:, 1],
      bins=(3, 3),
      range=[[0, HALF_LENGTH], [-HALF_WIDTH, HALF_WIDTH]],
    )[0].astype(int)
    report["sides"][name] = dict(
      real_reply_contacts=len(points),
      span_depth_width_m=span,
      central_80_percent_span_depth_width_m=central_span,
      reply_counts_3_depth_by_3_lanes=zones.tolist(),
      reply_zones_occupied=int((zones > 0).sum()),
      actual_winning_floor_xy_m=landings[s] if floor_observed else None,
      same_player_successive_contact_distance_m=distribution(successive[s]),
      receiver_pelvis_displacement_since_opponent_contact_m=distribution(
        forced_move[s]
      ),
      pelvis_path_per_point_m=distribution(travel[s]),
      pelvis_path_per_live_second_m=sum(travel[s]) / seconds if seconds > 0 else None,
      steps=distribution(steps[s]),
      knee_excursion_during_step_deg=distribution(knees[s]),
    )
  return report, openings, returns


def plot(groups, destination):
  import matplotlib

  matplotlib.use("Agg")
  from matplotlib import pyplot as plt
  from matplotlib.font_manager import FontProperties
  from matplotlib.patches import Rectangle

  font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
  fig, axes = plt.subplots(
    len(groups), 1, figsize=(10, 3.85 * len(groups) + 0.65), squeeze=False
  )
  titles = {
    "cooperative": "旧合作控制",
    "initial": "竞技策略 · 更新前",
    "trained": "竞技策略 · 更新后",
    "v192": "原生对抗 · 原接球控制",
    "predicted_torso": "原生对抗 · 预测移动中的上身位置",
    "trained_reception": "原生对抗 · 学习接球步法",
    "rally_reception": "原生对抗 · 第三拍起启用学习步法",
    "baseline_vs_baseline": "全身 PPO · 对抗训练前",
    "current_vs_current": "全身 PPO · 对抗训练后",
  }
  for axis, (name, (statistics, openings, contacts)) in zip(
    axes[:, 0], groups.items(), strict=True
  ):
    axis.add_patch(
      Rectangle(
        (-HALF_LENGTH, -HALF_WIDTH),
        2 * HALF_LENGTH,
        2 * HALF_WIDTH,
        fc="#eff6f0",
        ec="#568278",
        lw=1.4,
      )
    )
    for x in [-1.98, 0, 1.98]:
      axis.plot(
        [x, x],
        [-HALF_WIDTH, HALF_WIDTH],
        color="#79928b",
        lw=1.5 if x == 0 else 0.7,
        zorder=1,
      )
    for ends in [[-HALF_LENGTH, -1.98], [1.98, HALF_LENGTH]]:
      axis.plot(ends, [0, 0], color="#79928b", lw=0.7)
    if openings:
      first = np.asarray(openings)
      axis.scatter(
        first[:, 0],
        first[:, 1],
        s=19,
        fc="none",
        ec="#8b9895",
        alpha=0.6,
        lw=0.85,
        label="开局后的首次触拍",
      )
    for s, (shade, label) in enumerate(
      [("#0b6681", "林丹侧接对手来球"), ("#b24930", "李宗伟侧接对手来球")]
    ):
      pts = np.asarray(contacts[s]).reshape(-1, 2)
      axis.scatter(
        pts[:, 0], pts[:, 1], s=34, fc=shade, ec="white", lw=0.45, label=label
      )
    count = sum(len(a) for a in contacts)
    axis.set_title(
      f"{titles.get(name, name)}     {statistics['points']} 分，接对方来球触拍 {count} 次",
      loc="left",
      fontproperties=font,
      size=14,
    )
    axis.set(xlim=(-7.15, 7.15), ylim=(-2.95, 2.95), aspect="equal")
    axis.set_ylabel("横向位置（米）", fontproperties=font)
    axis.spines[["top", "right"]].set_visible(False)
  axes[-1, 0].set_xlabel("纵向位置（米），中线为球网", fontproperties=font)
  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(handles, labels, loc="lower center", ncol=3, prop=font, frameon=False)
  fig.tight_layout(rect=(0, 0.065, 1, 1))
  fig.savefig(destination, dpi=150, bbox_inches="tight")
  plt.close(fig)


def signed_point(winner, side):
  return 1 if winner == side else (-1 if winner == 1 - side else 0)


def paired_contests(data):
  """Compare a single updated player against the same frozen opponent and launch."""
  output = {}
  for side, origin, challenger in (
    (0, "baseline_vs_baseline", "near_vs_baseline"),
    (1, "baseline_vs_baseline", "baseline_vs_far"),
    (0, "initial", "near_vs_initial"),
    (1, "initial", "far_vs_initial"),
  ):
    if origin not in data or challenger not in data:
      continue

    def key(row):
      return (row["seed"], row.get("court"))

    base = {key(r): r for r in data[origin]}
    differences = []
    matched_scored = old_wins = new_wins = 0
    for row in data[challenger]:
      old = base.get(key(row))
      if old is None:
        continue
      if "opening_xyz" in row:
        if (
          old["first_receiver"] != row["first_receiver"]
          or old["opening_xyz"] != row["opening_xyz"]
          or old.get("opening_velocity") != row.get("opening_velocity")
        ):
          continue
      elif old["initial_serve"] != row["initial_serve"]:
        continue

      differences.append(
        signed_point(row["winner"], side) - signed_point(old["winner"], side)
      )
      if row["winner"] in (0, 1) and old["winner"] in (0, 1):
        matched_scored += 1
        old_wins += int(old["winner"] == side)
        new_wins += int(row["winner"] == side)
    item = dict(
      matched_openings=len(differences),
      requested_openings=len(data[challenger]),
      both_scored=matched_scored,
      old_wins_on_both_scored=old_wins,
      updated_wins_on_both_scored=new_wins,
    )
    if differences:
      delta = np.array(differences, dtype=float)
      rng = np.random.default_rng(5407)
      means = rng.choice(delta, (2000, len(delta))).mean(axis=1)
      item.update(
        mean_signed_point_change=float(delta.mean()),
        paired_bootstrap_95_percent_interval=np.quantile(
          means, [0.025, 0.975]
        ).tolist(),
      )
    output[challenger] = item
  return output


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--points", type=Path, nargs="+", required=True)
  ap.add_argument("--plot-groups", nargs="+", required=True)
  ap.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  data = defaultdict(list)
  for path in args.points:
    if path.suffix == ".jsonl":
      for line in path.read_text().splitlines():
        row = json.loads(line)
        data[row["run"]].append(row)
    else:
      for name, rows in json.loads(path.read_text()).items():
        data[name].extend(rows)
  results = {name: summarize(rows) for name, rows in data.items()}
  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / "coverage.json").write_text(
    json.dumps({k: v[0] for k, v in results.items()}, indent=2, allow_nan=False) + "\n"
  )
  (args.out / "paired_scores.json").write_text(
    json.dumps(paired_contests(data), indent=2, allow_nan=False) + "\n"
  )
  plot({k: results[k] for k in args.plot_groups}, args.out / "actual_contacts.png")


if __name__ == "__main__":
  main()
