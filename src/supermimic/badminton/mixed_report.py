"""Independent per-opening metrics for the G1 mixed-court physics evaluator."""

import math
from collections import Counter

import numpy as np

LENGTH, WIDTH = 6.70, 2.59
FIELDS = (
  "hits",
  "legal_returns",
  "hit_x",
  "hit_y",
  "hit_z",
  "last_root_x",
  "last_root_y",
  "upright",
  "fallen",
  "left_contact",
  "right_contact",
  "left_clearance",
  "right_clearance",
  "air_hits",
  "takeoffs",
  "power_smash_crossings",
  "yaw",
  "vx",
  "vy",
  "left_knee",
  "right_knee",
  "wrist_roll",
  "wrist_pitch",
  "wrist_yaw",
  "waist_yaw",
  "striking_elbow",
  "striking_shoulder_pitch",
  "left_ankle_pitch",
  "right_ankle_pitch",
)
COL = {key: index for index, key in enumerate(FIELDS)}
METRICS = FIELDS[:16]


def zone(xy, side):
  """3x3 in each player's own half, depth first and anatomical left positive."""
  depth, lateral = (2 * side - 1) * xy[0], (1 - 2 * side) * xy[1]
  if not (0 <= depth <= LENGTH and abs(lateral) <= WIDTH):
    return "outside"
  row = min(int(3 * depth / LENGTH), 2)
  col = min(int(3 * (lateral + WIDTH) / (2 * WIDTH)), 2)
  return ("front", "middle", "rear")[row] + "_" + ("right", "center", "left")[col]


def bouts(mask):
  """Inclusive start, exclusive end indices for contiguous true samples."""
  bounds = np.diff(np.r_[False, mask, False].astype(int))
  return list(
    zip(np.flatnonzero(bounds == 1), np.flatnonzero(bounds == -1), strict=True)
  )


def exchange_counts(enabled, left, right, air, dt, *, alternate_only=True):
  support = flights = consecutive = highest = 0
  last_exchange = -math.inf
  armed = False
  for i in range(len(enabled)):
    if not enabled[i] or (left[i] and right[i]):
      support, consecutive, armed = 0, 0, False
    elif air[i]:
      armed = True
    elif left[i] or right[i]:
      foot = 1 if left[i] else 2
      if (
        alternate_only
        and support
        and ((not armed and foot != support) or (armed and foot == support))
      ):
        consecutive = 0
      if armed and support and foot != support:
        consecutive = consecutive + 1 if (i - last_exchange) * dt <= 0.6 + 1e-7 else 1
        highest = max(highest, consecutive)
        last_exchange = i
        flights += 1
      support, armed = foot, False
  return flights, highest


def movement(frames, start, yaw0, goal, dt):
  def col(k):
    return frames[:, COL[k]]

  xy = frames[:, COL["last_root_x"] : COL["last_root_y"] + 1]
  vel = frames[:, COL["vx"] : COL["vy"] + 1]
  yaw = np.unwrap(np.r_[yaw0, col("yaw")])
  speed = np.linalg.norm(vel, axis=1)
  up = (col("fallen") == 0) & (col("upright") > 0.78)
  fast = up & (speed >= 1.5)
  forward = fast & (
    (np.cos(yaw[1:]) * vel[:, 0] + np.sin(yaw[1:]) * vel[:, 1]) >= np.sqrt(0.5) * speed
  )
  left, right = col("left_contact") > 0, col("right_contact") > 0
  # A transfer requires one fast single support, measurable flight, and the
  # opposite fast single support. Double support or loss of speed breaks a bout.
  air = (
    ~left & ~right & (col("left_clearance") > 0.01) & (col("right_clearance") > 0.01)
  )
  flights, highest = exchange_counts(
    fast, left, right, air, dt, alternate_only=goal is not None
  )
  forward_velocity = np.cos(yaw[1:]) * vel[:, 0] + np.sin(yaw[1:]) * vel[:, 1]
  strict_forward = up & (forward_velocity >= 1.5)
  forward_bouts = bouts(strict_forward)
  running = False
  for a, b in forward_bouts:
    if (b - a) * dt >= 0.20 - 1e-7:
      _, transfers = exchange_counts(
        strict_forward[a:b],
        left[a:b],
        right[a:b],
        air[a:b],
        dt,
        alternate_only=goal is not None,
      )
      if transfers >= 2:
        running = True
        break
  joint_ranges = np.rad2deg(np.ptp(frames[:, COL["left_knee"] :], axis=0)).tolist()
  result = dict(
    path_m=float(np.linalg.norm(np.diff(np.vstack((start, xy)), axis=0), axis=1).sum()),
    fallen=bool(np.any(col("fallen") > 0)),
    yaw_range_deg=float(np.rad2deg(np.ptp(yaw))),
    peak_upright_speed_m_s=float(np.max(speed, where=up, initial=0)),
    fast_seconds=float(np.sum(fast) * dt),
    longest_fast_forward_s=float(
      max((b - a for a, b in bouts(forward)), default=0) * dt
    ),
    sampled_forward_run=running,
    longest_forward_onep5_s=float(
      max((b - a for a, b in forward_bouts), default=0) * dt
    ),
    direct_fast_flight_exchanges=flights,
    consecutive_fast_flight_exchanges=highest,
    joint_ranges_deg=joint_ranges,
    air_hits=int(col("air_hits")[-1]),
    takeoffs=int(col("takeoffs")[-1]),
    power_smash_crossings=int(col("power_smash_crossings")[-1]),
  )
  if goal is not None:
    gap = np.linalg.norm(xy - goal, axis=1)
    stable = (
      (gap <= 0.45) & (speed <= 0.80) & (col("upright") > 0.82) & (col("fallen") == 0)
    )
    hold = None
    for a, b in bouts(stable):
      candidates = np.flatnonzero((left | right)[a + 4 : b])
      if candidates.size:
        hold = int(a + 5 + candidates[0])
        break
    result.update(
      start_error_m=float(np.linalg.norm(start - goal)),
      minimum_error_m=float(np.min(gap)),
      end_error_m=float(gap[-1]),
      entered_radius=bool(np.any(gap <= 0.45)),
      settled=hold is not None,
      settled_s=None if hold is None else float(hold * dt),
    )
  return result


def point_row(opening, trace, end_step, terminal, dt):
  """Trace may contain subsequent auto-resets. Only the first terminal prefix counts."""
  trace = trace[:end_step]
  if len(trace) != end_step or not end_step:
    raise ValueError("missing first-terminal trace")
  row = dict(
    opening,
    seconds=float(end_step * dt),
    reason=terminal["reason"],
    winner=terminal.get("winner"),
  )
  finite = np.isfinite(trace).all(axis=(1, 2))
  if not finite.all():
    if row["reason"] != "numerical":
      raise ValueError("unexpected nonfinite observation in non-numerical termination")
    trace = trace[: int(np.flatnonzero(~finite)[0])]
  row["valid_physics_samples"] = len(trace)
  is_run = row["mode"] == "run"
  goals = np.asarray(row["run_goal"]) if is_run else [None, None]
  row["movement"] = [
    (
      movement(trace[:, s], np.asarray(row["root_xy"][s]), row["yaw"][s], goals[s], dt)
      if len(trace)
      else None
    )
    for s in range(2)
  ]
  if is_run:
    row["winner"] = None
    return row
  h = trace[:, :, COL["hits"]].astype(int)
  c = trace[:, :, COL["legal_returns"]].astype(int)
  dh, dc = (np.diff(x, axis=0, prepend=np.zeros((1, 2), dtype=int)) for x in (h, c))
  if np.any((dh < 0) | (dh > 1) | (dc < 0) | (dc > 1)) or np.any(dh.sum(1) > 1):
    raise ValueError("physical counters alias or reset inside a single live point")
  shots = []
  last_by_side = [None, None]
  for i in np.flatnonzero(np.any(dh | dc, axis=1)):
    for side in np.flatnonzero(dh[i]):
      xyz = trace[i, side, COL["hit_x"] : COL["hit_z"] + 1].tolist()
      shot = dict(side=int(side), step=int(i + 1), xyz=xyz, crossed=False)
      shots.append(shot)
      last_by_side[side] = shot
    for side in np.flatnonzero(dc[i]):
      shot = last_by_side[side]
      if shot is None or shot["crossed"]:
        raise ValueError("crossing without a unique preceding physical strike")
      shot["crossed"] = True
      shot["crossing_step"] = int(i + 1)
  row["shots"] = shots
  who = row["receiver"]
  row["receive_zone"] = zone(row["receive_target"], who)
  row["first_hit"] = bool(shots and shots[0]["side"] == who)
  row["first_crossed"] = row["first_hit"] and shots[0]["crossed"]
  row["first_intercepted"] = row["first_crossed"] and len(shots) >= 2
  row["first_floor"] = False
  row["first_legal_floor"] = False
  row["first_floor_error_m"] = None
  row["legal_floor"] = None
  if terminal["reason"] in ("landed_in", "out_or_short") and shots:
    last = shots[-1]
    x, y = terminal["xy"]
    legal = (
      terminal["reason"] == "landed_in"
      and row["winner"] == last["side"]
      and last["crossed"]
      and zone((x, y), 1 - last["side"]) != "outside"
    )
    if legal:
      row["legal_floor"] = [x, y]
    if row["first_hit"] and len(shots) == 1:
      row["first_floor"] = True
      row["first_legal_floor"] = legal
      if row["mode"] == "placement":
        row["first_floor_error_m"] = float(
          np.linalg.norm(np.asarray((x, y)) - row["landing_goal"])
        )
  return row


def distribution(data):
  finite = np.asarray(
    [x for x in data if x is not None and np.isfinite(x)], dtype=float
  )
  if not len(finite):
    return dict(n=0, mean=None, median=None, p90=None)
  return dict(
    n=len(finite),
    mean=float(finite.mean()),
    median=float(np.median(finite)),
    p90=float(np.quantile(finite, 0.9)),
  )


def summarize(rows):
  if not rows:
    raise ValueError("no evaluated openings")
  sampled = [p for row in rows for p in row["movement"] if p is not None]
  whole = {
    key: distribution(p[key] for p in sampled)
    for key in (
      "path_m",
      "yaw_range_deg",
      "peak_upright_speed_m_s",
      "fast_seconds",
      "longest_fast_forward_s",
      "direct_fast_flight_exchanges",
      "consecutive_fast_flight_exchanges",
      "air_hits",
      "takeoffs",
      "power_smash_crossings",
    )
  }
  whole["athletes_with_two_consecutive_direct_transfers"] = sum(
    p["consecutive_fast_flight_exchanges"] >= 2 for p in sampled
  )
  whole["sampled_forward_running_athletes"] = sum(
    p["sampled_forward_run"] for p in sampled
  )
  whole["fallen_athletes"] = sum(p["fallen"] for p in sampled)
  whole["joint_range_deg"] = {
    name: distribution(p["joint_ranges_deg"][i] for p in sampled)
    for i, name in enumerate(FIELDS[COL["left_knee"] :])
  }
  result = dict(
    openings=len(rows),
    unique_physics_and_instruction_fingerprints=len({r["fingerprint"] for r in rows}),
    reasons=dict(Counter(r["reason"] for r in rows)),
    athletes_without_valid_samples=2 * len(rows) - len(sampled),
    whole_body=whole,
  )
  if rows[0]["mode"] == "run":

    def run_summary(players):
      return dict(
        athletes=len(players),
        sampled_forward_running_athletes=sum(p["sampled_forward_run"] for p in players),
        entered_radius=sum(p["entered_radius"] for p in players),
        settled=sum(p["settled"] for p in players),
        fallen=sum(p["fallen"] for p in players),
        minimum_error_m=distribution(p["minimum_error_m"] for p in players),
        end_error_m=distribution(p["end_error_m"] for p in players),
        settle_time_s=distribution(p["settled_s"] for p in players),
      )

    result["run"] = run_summary(sampled)
    result["both_settled"] = sum(
      all(p is not None and p["settled"] for p in r["movement"]) for r in rows
    )
    groups = {}
    for r in rows:
      for s, p in enumerate(r["movement"]):
        if p is not None:
          groups.setdefault(zone(r["run_goal"][s], s), []).append(p)
    result["by_corner"] = {k: run_summary(v) for k, v in sorted(groups.items())}
    return result
  floor_rows = [r for r in rows if r["legal_floor"] is not None]
  result.update(
    first_hit=sum(r["first_hit"] for r in rows),
    first_crossed=sum(r["first_crossed"] for r in rows),
    first_intercepted=sum(r["first_intercepted"] for r in rows),
    first_floor_observed=sum(r["first_floor"] for r in rows),
    first_legal_floor=sum(r["first_legal_floor"] for r in rows),
    contact_histogram=dict(Counter(len(r["shots"]) for r in rows)),
    contacts=sum(len(r["shots"]) for r in rows),
    legal_crossings=sum(s["crossed"] for r in rows for s in r["shots"]),
    max_contacts=max(len(r["shots"]) for r in rows),
    both_crossed=sum(
      len({s["side"] for s in r["shots"] if s["crossed"]}) == 2 for r in rows
    ),
    at_least_3=sum(len(r["shots"]) >= 3 for r in rows),
    at_least_5=sum(len(r["shots"]) >= 5 for r in rows),
    legal_terminal_landings=len(floor_rows),
    legal_terminal_landing_zones=dict(
      Counter(zone(r["legal_floor"], 1 - r["shots"][-1]["side"]) for r in floor_rows)
    ),
    actual_first_contact_zones=dict(
      Counter(zone(r["shots"][0]["xyz"], r["receiver"]) for r in rows if r["first_hit"])
    ),
    winners=dict(Counter(str(r["winner"]) for r in rows)),
  )
  groups = {}
  for r in rows:
    groups.setdefault(r["receive_zone"], []).append(r)
  result["by_assigned_reception_zone"] = {
    k: dict(
      openings=len(group),
      first_hit=sum(r["first_hit"] for r in group),
      first_crossed=sum(r["first_crossed"] for r in group),
    )
    for k, group in sorted(groups.items())
  }
  if rows[0]["mode"] == "placement":
    result["first_floor_error_m_all_observed"] = distribution(
      r["first_floor_error_m"] for r in rows
    )
    result["first_floor_error_m_legal_only"] = distribution(
      r["first_floor_error_m"] for r in rows if r["first_legal_floor"]
    )
    result["within_0p75m_of_goal_and_legal"] = sum(
      r["first_legal_floor"] and r["first_floor_error_m"] <= 0.75 for r in rows
    )
    result["legal_by_assigned_landing_zone"] = {}
    for r in rows:
      k = zone(r["landing_goal"], 1 - r["receiver"])
      g = result["legal_by_assigned_landing_zone"].setdefault(
        k, dict(assigned=0, first_hit=0, legal=0, within_0p75m=0)
      )
      g["assigned"] += 1
      g["first_hit"] += r["first_hit"]
      g["legal"] += r["first_legal_floor"]
      g["within_0p75m"] += r["first_legal_floor"] and r["first_floor_error_m"] <= 0.75
  return result


def compare(before, after):
  def key(r):
    return r["mode"], r["seed"], r["court"]

  old = {key(r): r for r in before}
  new = {key(r): r for r in after}
  if len(old) != len(before) or len(new) != len(after) or old.keys() != new.keys():
    raise ValueError("policies used different or duplicate opening keys")
  keys = sorted(old)
  for k in keys:
    if old[k]["fingerprint"] != new[k]["fingerprint"] or old[k].get(
      "input_fingerprint"
    ) != new[k].get("input_fingerprint"):
      raise ValueError(f"policies used different initial physics or goals at {k}")

  def metrics(r):
    if r["mode"] == "run":
      return dict(
        sampled_forward_run_fraction=np.mean(
          [p is not None and p["sampled_forward_run"] for p in r["movement"]]
        ),
        settled_athlete_fraction=np.mean(
          [p is not None and p["settled"] for p in r["movement"]]
        ),
        mean_end_error_m=np.mean(
          [p["end_error_m"] if p is not None else np.nan for p in r["movement"]]
        ),
      )
    outcomes = dict(
      first_hit=r["first_hit"],
      first_crossed=r["first_crossed"],
      first_legal_floor=r["first_legal_floor"],
      contacts=len(r["shots"]),
      at_least_2=len(r["shots"]) >= 2,
      at_least_3=len(r["shots"]) >= 3,
      both_crossed=len({s["side"] for s in r["shots"] if s["crossed"]}) == 2,
    )
    if r["mode"] == "placement":
      outcomes["within_0p75m_on_all_openings"] = (
        r["first_legal_floor"] and r["first_floor_error_m"] <= 0.75
      )
      outcomes["error_m_when_both_have_legal_first_floor"] = (
        r["first_floor_error_m"] if r["first_legal_floor"] else np.nan
      )
    return outcomes

  a = [metrics(old[k]) for k in keys]
  b = [metrics(new[k]) for k in keys]
  rng = np.random.default_rng(397)
  out = {}
  for k in a[0]:
    diff = np.array([float(y[k]) - float(x[k]) for x, y in zip(a, b, strict=True)])
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
      out[k] = dict(paired_n=0, mean_change=None, lower95=None, upper95=None)
      continue
    if before[0]["mode"] == "run":
      out[k] = dict(
        paired_n=len(diff), mean_change=float(np.mean(diff)), lower95=None, upper95=None
      )
    else:
      ci = np.quantile(
        np.mean(rng.choice(diff, size=(1000, len(diff))), axis=1), [0.025, 0.975]
      )
      out[k] = dict(
        paired_n=len(diff),
        mean_change=float(np.mean(diff)),
        lower95=float(ci[0]),
        upper95=float(ci[1]),
      )

  return dict(
    verified_identical_openings=len(keys),
    distinct_physics_and_instructions=len({r["fingerprint"] for r in before}),
    uncertainty=(
      "four fixed corner states; no confidence interval"
      if before[0]["mode"] == "run"
      else "paired opening bootstrap, 1000 resamples"
    ),
    after_minus_before=out,
  )
