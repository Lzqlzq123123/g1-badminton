"""Summarize paired physical G1 turning, support exchange and badminton scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def extract(rows):
  def locomotion(key):
    return np.asarray([r["locomotion"][key] for r in rows])

  def whole(fn):
    return np.asarray([fn(r) for r in rows])

  yaw = locomotion("yaw_range_deg")
  speed = locomotion("peak_speed_m_s")
  continuous = locomotion("longest_above_1p5_s")
  exchanges = locomotion("fast_flight_foot_exchanges")
  stable = whole(lambda r: not any(r["fallen"]))
  hit = whole(lambda r: r["hits"])
  crossing = whole(lambda r: r["crossings"])
  rec = np.asarray([r["first_receiver"] for r in rows])
  ix = np.arange(len(rows))

  def percentile(x):
    return [round(float(a), 3) for a in np.quantile(x, [0.25, 0.50, 0.75, 0.90, 0.99])]

  result = dict(
    points=len(rows),
    falls=int((~stable).sum()),
    unplayed=int((hit.sum(1) == 0).sum()),
    contacts=int(hit.sum()),
    both_hit=int((hit.min(1) > 0).sum()),
    crossings=int(crossing.sum()),
    both_crossed=int((crossing.min(1) > 0).sum()),
    longest_hits=int(hit.sum(1).max()),
    winners=dict(Counter(r["winner"] for r in rows)),
    max_point_s=max(r["seconds"] for r in rows),
    pelvis_yaw_range_deg_quartiles_p90_p99=percentile(yaw),
    pelvis_peak_speed_quartiles_p90_p99=percentile(speed),
    first_receiver_yaw_deg_quartiles_p90_p99=percentile(yaw[ix, rec]),
    first_receiver_peak_m_s_quartiles_p90_p99=percentile(speed[ix, rec]),
    fast_foot_exchanges=int(exchanges.sum()),
    upright_fast_foot_exchanges=int(exchanges[stable].sum()),
    upright_players_turned_45=int(((yaw >= 45) & stable[:, None]).sum()),
    upright_players_fast_at_least_200ms=int(
      ((continuous >= 0.199) & stable[:, None]).sum()
    ),
    upright_fast_foot_exchanges_by_hitter=int(
      (exchanges * (hit > 0) * stable[:, None]).sum()
    ),
    upright_fast_turn_and_hit_players=int(
      ((continuous >= 0.199) & (yaw >= 45) & (hit > 0) & stable[:, None]).sum()
    ),
  )
  if "consecutive_fast_flight_exchanges" in rows[0]["locomotion"]:
    streak = locomotion("consecutive_fast_flight_exchanges")
    forward = locomotion("longest_fast_forward_s")
    result["upright_players_running_forward_at_least_200ms"] = int(
      ((forward >= 0.199) & stable[:, None]).sum()
    )
    result["upright_players_with_consecutive_fast_exchanges"] = int(
      ((streak >= 2) & stable[:, None]).sum()
    )
    result["longest_consecutive_fast_exchanges_in_upright_point"] = (
      int(streak[stable].max()) if stable.any() else 0
    )
    choices = [
      c["mobility_at_impact"]
      for r in rows
      if not any(r["fallen"])
      for c in r["stroke_choices"]
    ]
    result["upright_contacts_with_fast_exchange_in_previous_650ms"] = sum(
      c["time_since_fast_flight_exchange_s"] is not None
      and c["time_since_fast_flight_exchange_s"] <= 0.65
      for c in choices
    )
    result["upright_contacts_preceded_by_turn45_and_fast200ms"] = sum(
      c["yaw_range_deg"] >= 45 and c["longest_above_1p5_s"] >= 0.199 for c in choices
    )
  if "turn_during_fast_segment_deg" in rows[0]["locomotion"]:
    moving = locomotion("turn_during_fast_segment_deg")
    result["upright_players_turning_20deg_during_fast_segment"] = int(
      ((moving >= 20) & stable[:, None]).sum()
    )
  vals = dict(
    contacts=hit.sum(1),
    legal_crossings=crossing.sum(1),
    both_contact=hit.min(1) > 0,
    falls=~stable,
    stable_exchanges=exchanges.sum(1) * stable,
    upright_45deg_turns=(yaw >= 45).sum(1) * stable,
    upright_fast_at_least_200ms=(continuous >= 0.199).sum(1) * stable,
  )
  return result, vals


def analyze(folder):
  data = json.loads((folder / "baseline.json").read_text()) | json.loads(
    (folder / "evaluation.json").read_text()
  )
  ordered = {
    k: sorted(v, key=lambda r: (r["seed"], r["court"])) for k, v in data.items()
  }
  baseline = ordered["baseline_vs_baseline"]

  def identify(r):
    return (
      r["seed"],
      r["court"],
      r["opening_xyz"],
      r["opening_velocity"],
      r["first_receiver"],
    )

  base_outcomes = extract(baseline)[1]
  output = {}
  for k, rows in ordered.items():
    if len(rows) != len(baseline) or any(
      identify(a) != identify(b) for a, b in zip(baseline, rows, strict=True)
    ):
      raise ValueError("Mismatched initial shuttles or receivers")
    result, vals = extract(rows)
    if k != "baseline_vs_baseline":
      res = {}
      for metric, x in vals.items():
        diff = np.asarray(x, dtype=float) - base_outcomes[metric]
        means = np.random.default_rng(772).choice(diff, (2000, len(diff))).mean(1)
        res[metric] = {
          "total_delta": int(diff.sum()),
          "per_point": float(diff.mean()),
          "paired_bootstrap95_per_point": np.quantile(means, [0.025, 0.975]).tolist(),
        }
      result["vs_original"] = res
    output[k] = result
  return output


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("folder", type=Path)
  folder = ap.parse_args().folder
  (folder / "movement_summary.json").write_text(
    json.dumps(analyze(folder), indent=2) + "\n"
  )
