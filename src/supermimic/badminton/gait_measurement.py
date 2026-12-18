"""Read physical yaw, speed and foot-support phases from measured G1 match traces."""

import numpy as np

from .leg_measurement import intervals, summarize
from .scene import SIDES

THRESHOLDS = dict(
  minimum_flight_s=0.015,
  minimum_simultaneous_sole_clearance_m=0.003,
  minimum_single_support_before_and_after_s=0.025,
  minimum_running_speed_mps=0.75,
  maximum_support_slip_mps=0.25,
  maximum_between_flights_s=0.75,
  minimum_direction_measurement_speed_mps=0.60,
)


def _flight_transfers(t, contact, clear, speed, slip, motion, jumps, upright):
  single = contact.sum(1) == 1
  phases = []
  for begin, end in intervals(~contact.any(1)):
    if begin == 0 or end == len(t):
      continue
    left = int(np.searchsorted(t, t[begin] - 0.025 - 1e-8))
    right = int(np.searchsorted(t, t[end] + 0.025 - 1e-8))
    if (
      left >= begin
      or right >= len(t)
      or t[begin] - t[left] < 0.024999
      or t[right] - t[end] < 0.024999
    ):
      continue
    before, after = contact[left:begin], contact[end : right + 1]
    source = int(contact[begin - 1].argmax())
    target = 1 - source
    if not (
      single[left:begin].all()
      and single[end : right + 1].all()
      and before[:, source].all()
      and after[:, target].all()
    ):
      continue
    duration = float(t[end] - t[begin])
    clearance = float(clear[begin:end].min(1).max())
    if (
      duration < THRESHOLDS["minimum_flight_s"] - 1e-8
      or clearance < THRESHOLDS["minimum_simultaneous_sole_clearance_m"]
    ):
      continue
    if any(
      j["takeoff_s"] - 0.005
      <= t[begin]
      <= j["takeoff_s"] + j["both_airborne_s"] + 0.005
      for j in jumps
    ):
      continue
    velocity = float(np.median(speed[begin:end]))
    slip_rate = max(
      float(np.median(slip[left:begin, source])),
      float(np.median(slip[end : right + 1, target])),
    )
    phases.append(
      dict(
        start_s=float(t[begin]),
        end_s=float(t[end]),
        from_foot=source,
        to_foot=target,
        both_clear_m=clearance,
        speed_mps=velocity,
        stance_slip_mps=slip_rate,
        travelling_angle_deg=float(np.median(motion[begin:end])),
        qualifies=velocity >= THRESHOLDS["minimum_running_speed_mps"]
        and slip_rate <= THRESHOLDS["maximum_support_slip_mps"]
        and bool(upright[left : right + 1].all()),
      )
    )
  return phases


def gait_report(a, side, measured=None):
  """Classify measured support transfers. Two consecutive flights establish a run."""
  if bool(a["geometric_only"]):
    raise ValueError("Running classification requires actual live MuJoCo contact loads")
  if measured is None:
    measured = summarize(a)["sides"][SIDES[side]]
  t = np.asarray(a["t"])
  dt = np.diff(t)
  yaw = a["yaw_rad"][:, side]
  v = a["pelvis_vxy"][:, side]
  speed = np.linalg.norm(v, axis=1)
  net_heading = np.pi if side else 0.0
  heading = np.abs(np.rad2deg(np.angle(np.exp(1j * (yaw - net_heading)))))
  motion = np.abs(
    np.rad2deg(np.angle(np.exp(1j * (np.arctan2(v[:, 1], v[:, 0]) - yaw))))
  )
  moving = speed >= THRESHOLDS["minimum_direction_measurement_speed_mps"]
  contact = a["contact"][:, side]
  clear = a["clearance"][:, side]
  slip = a["slip_mps"][:, side]
  jumps = measured["bilateral_jumps"]
  upright = (a["up"][:, side] >= np.cos(np.deg2rad(30.0))) & (
    a["pelvis"][:, side, 2] >= 0.55
  )
  if measured["fall_observed"]:
    upright &= t < measured["first_fall_s"] - 0.25
  phases = _flight_transfers(t, contact, clear, speed, slip, motion, jumps, upright)
  bouts = []
  previous = None
  for flight in phases:
    bridge = (
      (t >= previous["end_s"]) & (t < flight["start_s"])
      if previous
      else np.zeros_like(t, dtype=bool)
    )
    if (
      flight["qualifies"]
      and previous
      and previous["qualifies"]
      and previous["to_foot"] == flight["from_foot"]
      and upright[bridge].all()
      and np.all(contact[bridge, flight["from_foot"]])
      and not np.any(contact[bridge, 1 - flight["from_foot"]])
      and flight["start_s"] - previous["end_s"]
      <= THRESHOLDS["maximum_between_flights_s"]
      and not any(
        previous["end_s"] <= j["takeoff_s"] <= flight["start_s"] for j in jumps
      )
    ):
      if not bouts or previous["start_s"] != bouts[-1]["last_start_s"]:
        bouts.append(dict(start_s=previous["start_s"], flights=1))
      bouts[-1].update(
        end_s=flight["end_s"],
        last_start_s=flight["start_s"],
        flights=bouts[-1]["flights"] + 1,
      )
    previous = flight
  for b in bouts:
    del b["last_start_s"]
    during = (t >= b["start_s"]) & (t <= b["end_s"])
    b["median_travel_angle_deg"] = float(np.median(motion[during]))
    b["peak_yaw_from_net_deg"] = float(heading[during].max())
  supports = list(measured["support_slip"].values())
  support_s = sum(z["contact_time_s"] for z in supports)
  steps = sorted(
    (e for e in measured["complete_swings"] if e["kind"] == "step"),
    key=lambda e: e["landing_s"],
  )
  transitions = sum(
    x["foot"] != y["foot"]
    and y["landing_s"] - x["landing_s"] <= THRESHOLDS["maximum_between_flights_s"]
    and not any(x["landing_s"] <= j["takeoff_s"] <= y["landing_s"] for j in jumps)
    for x, y in zip(steps, steps[1:], strict=False)
  )
  upright_peak = int(np.argmax(np.where(upright, heading, -1.0)))
  return dict(
    upright_peak_yaw_from_net_deg=float(heading[upright_peak])
    if upright.any()
    else None,
    upright_peak_yaw_s=float(t[upright_peak]) if upright.any() else None,
    upright_over_45deg_s=float(dt[(upright & (heading >= 45))[:-1]].sum()),
    upright_peak_speed_mps=float(speed[upright].max()) if upright.any() else None,
    duration_s=float(t[-1] - t[0]),
    peak_yaw_from_net_deg=float(heading.max()),
    peak_yaw_s=float(t[heading.argmax()]),
    over_30deg_s=float(dt[heading[:-1] >= 30].sum()),
    over_45deg_s=float(dt[heading[:-1] >= 45].sum()),
    over_90deg_s=float(dt[heading[:-1] >= 90].sum()),
    peak_speed_mps=float(speed.max()),
    peak_speed_s=float(t[speed.argmax()]),
    p95_speed_mps=float(np.quantile(speed, 0.95)),
    moving_s=float(dt[moving[:-1]].sum()),
    median_travel_angle_deg=float(np.median(motion[moving])) if moving.any() else None,
    sideways_travel_s=float(dt[(moving & (motion >= 60) & (motion <= 120))[:-1]].sum()),
    forward_travel_s=float(dt[(moving & (motion <= 45))[:-1]].sum()),
    alternating_foot_landings=int(transitions),
    complete_moving_steps=len(steps),
    alternating_flight_transfers=len(phases),
    observed_running_bouts=len(bouts),
    forward_running_bouts=sum(b["median_travel_angle_deg"] <= 45 for b in bouts),
    bilateral_jump_count=len(jumps),
    stance_slip_mps=sum(z["tangential_material_slip_m"] for z in supports) / support_s
    if support_s
    else None,
    fall_observed=measured["fall_observed"],
    first_fall_s=measured["first_fall_s"],
    flight_transfers=phases,
    running_bouts=bouts,
  )
