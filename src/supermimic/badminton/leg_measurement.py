"""Observe real support, foot swings and pelvis coverage in a two-G1 MuJoCo match."""

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .scene import SIDES

FEET = ("left", "right")
LOAD_N = 1.0
MIN_SWING_S = 0.05
MIN_CLEARANCE_M = 0.01
MIN_STEP_M = 0.02
FIELDS = (
  "t",
  "contact",
  "load_n",
  "slip_mps",
  "foot_xy",
  "clearance",
  "flex_deg",
  "pelvis",
  "up",
)


class LegRecorder:
  """All input MjData is read-only. Dynamics and commands are never modified."""

  def __init__(self, model, *, geometric=False):
    self.m = model
    self.geometric = geometric
    self.floor = model.geom("floor").id
    self.foot_geoms = np.array(
      [
        [
          [model.geom(f"{side}/{foot}_foot{i}_collision").id for i in range(1, 8)]
          for foot in FEET
        ]
        for side in SIDES
      ]
    )
    self.ankles = np.array(
      [
        [model.body(f"{side}/{foot}_ankle_roll_link").id for foot in FEET]
        for side in SIDES
      ]
    )
    self.pelves = np.array([model.body(f"{side}/pelvis").id for side in SIDES])
    self.root_v = np.array(
      [model.joint(f"{side}/floating_base_joint").dofadr[0] for side in SIDES]
    )
    self.qidx = np.array(
      [
        [
          [
            model.joint(f"{side}/{foot}_{joint}_joint").qposadr[0]
            for joint in ("hip_pitch", "knee")
          ]
          for foot in FEET
        ]
        for side in SIDES
      ]
    )
    self.geom_indices = {
      int(g): (s, f) for s in range(2) for f in range(2) for g in self.foot_geoms[s, f]
    }
    self.jac = np.empty((3, model.nv))
    self.wrench = np.empty(6)
    self.store = {k: [] for k in (*FIELDS, "yaw_rad", "pelvis_vxy")}
    self.qpos = []
    self.qtime = []
    self.last_time = None

  def observe(self, data, elapsed, save_pose=False):
    if self.last_time is not None and elapsed <= self.last_time + 1e-9:
      return
    self.last_time = elapsed
    loaded = np.zeros((2, 2))
    weighted_speeds = np.zeros((2, 2))
    for ix in range(data.ncon):
      c = data.contact[ix]
      g0, g1 = c.geom
      if g0 == self.floor:
        sole = g1
      elif g1 == self.floor:
        sole = g0
      else:
        continue
      ids = self.geom_indices.get(sole)
      if ids is None or c.efc_address < 0:
        continue
      if self.geometric:
        # An offline pose sequence has no measured forces or velocities.
        if c.dist <= 0.0005:
          loaded[ids] = 1.0
        continue
      mujoco.mj_contactForce(self.m, data, ix, self.wrench)
      normal = max(0.0, self.wrench[0])
      if normal <= 0:
        continue
      loaded[ids] += normal
      mujoco.mj_jac(self.m, data, self.jac, None, c.pos, self.m.geom_bodyid[sole])
      material_velocity = self.jac[:2] @ data.qvel
      weighted_speeds[ids] += normal * np.linalg.norm(material_velocity)
    foot = self.foot_geoms
    clear = (
      data.geom_xpos[foot, 2]
      - self.m.geom_size[foot, 0]
      - self.m.geom_size[foot, 1] * np.abs(data.geom_xmat[foot, 8])
    ).min(axis=-1) - data.geom_xpos[self.floor, 2]
    # The G1 leg points down in neutral. Negative hip pitch flexes the thigh
    # forward; positive knee pitch flexes the knee. Retain extension as negative.
    flex = np.rad2deg(data.qpos[self.qidx]) * np.array([-1.0, 1.0])
    supported = loaded >= LOAD_N
    speed = np.divide(weighted_speeds, loaded, out=np.zeros((2, 2)), where=supported)
    row = (
      elapsed,
      supported,
      loaded if not self.geometric else np.full((2, 2), np.nan),
      speed if not self.geometric else np.full((2, 2), np.nan),
      data.xpos[self.ankles, :2].copy(),
      clear,
      flex,
      data.xpos[self.pelves].copy(),
      data.xmat[self.pelves, 8].copy(),
      np.arctan2(data.xmat[self.pelves, 3], data.xmat[self.pelves, 0]),
      data.qvel[self.root_v[:, None] + np.arange(2)].copy(),
    )
    for key, val in zip(self.store, row, strict=True):
      self.store[key].append(val)
    if save_pose:
      self.qpos.append(data.qpos.copy())
      self.qtime.append(elapsed)

  def arrays(self):
    return {
      **{k: np.asarray(v) for k, v in self.store.items()},
      "qpos_50hz": np.asarray(self.qpos),
      "qpos_times_s": np.asarray(self.qtime),
      "geometric_only": np.asarray(self.geometric),
    }

  def save(self, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **self.arrays())


def intervals(mask):
  edges = np.diff(np.r_[False, mask, False].astype(np.int8))
  return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def quant(a):
  a = np.asarray(a, dtype=float)
  if not len(a):
    return None
  return dict(
    min=float(a.min()),
    p25=float(np.quantile(a, 0.25)),
    median=float(np.median(a)),
    p75=float(np.quantile(a, 0.75)),
    p95=float(np.quantile(a, 0.95)),
    max=float(a.max()),
  )


def coverage(xy):
  span = np.ptp(xy, axis=0)
  try:
    area = float(ConvexHull(xy).volume) if len(xy) >= 3 else 0.0
  except QhullError:
    area = 0.0
  return dict(
    depth_range_m=float(span[0]),
    lateral_range_m=float(span[1]),
    convex_hull_m2=area,
    min_xy_m=xy.min(0).tolist(),
    max_xy_m=xy.max(0).tolist(),
    net_displacement_m=float(np.linalg.norm(xy[-1] - xy[0])),
    half_metre_cells_visited=int(
      len(np.unique(np.floor(xy / 0.5).astype(int), axis=0))
    ),
  )


def summarize(a, *, until=None, terminal_reason=None):
  ts = np.asarray(a["t"])
  if not len(ts):
    raise ValueError("Empty leg trace")
  keep = ts <= until + 1e-8 if until is not None else np.ones(len(ts), bool)
  if not np.any(keep):
    raise ValueError("Empty comparison interval")
  t = ts[keep]
  contact = a["contact"][keep]
  ankle = a["foot_xy"][keep]
  clear = a["clearance"][keep]
  pelvis = a["pelvis"][keep]
  up = a["up"][keep]
  flex = a["flex_deg"][keep]
  slip = a["slip_mps"][keep]
  dt = np.diff(t)
  geometric = bool(a["geometric_only"])
  result = dict(
    mode="50Hz reconstructed geometry; force and slip unavailable"
    if geometric
    else "native reaction-force and kinematics sampled at 200Hz",
    duration_s=float(t[-1] - t[0]),
    thresholds=dict(
      min_support_normal_N=None if geometric else LOAD_N,
      min_continuous_no_support_s=MIN_SWING_S,
      min_peak_sole_clearance_m=MIN_CLEARANCE_M,
      min_horizontal_step_m=MIN_STEP_M,
    ),
    definitions="A step measures same-foot ankle-centre displacement from the last supported sample before lift-off to the first supported sample at landing, only for complete swings. Travel during stance is excluded. Bilateral takeoff/landing events are counted apart. Support slip integrates the tangential velocity of the sole material at actual loaded contacts, weighted by normal load. A pelvis convex hull describes the observed centre path, not the surface physically stepped on.",
    sides={},
  )
  for s, side in enumerate(SIDES):
    events = []
    rejected = {}
    supported_slip = {}
    for f, foot in enumerate(FEET):
      rejected[foot] = {"incomplete": 0, "short_or_low": 0, "in_place": 0}
      c = contact[:, s, f]
      for begin, end in intervals(~c):
        if begin == 0 or end == len(t):
          rejected[foot]["incomplete"] += 1
          continue
        height = float(clear[begin:end, s, f].max())
        duration = float(t[end] - t[begin])
        if duration + 1e-9 < MIN_SWING_S or height < MIN_CLEARANCE_M:
          rejected[foot]["short_or_low"] += 1
          continue
        initial = ankle[begin - 1, s, f]
        final = ankle[end, s, f]
        delta = final - initial
        horiz = float(np.linalg.norm(delta))
        events.append(
          dict(
            foot=foot,
            toeoff_s=float(t[begin]),
            landing_s=float(t[end]),
            airborne_s=duration,
            step_m=horiz,
            depth_delta_m=float(delta[0]),
            lateral_delta_m=float(delta[1]),
            peak_clearance_m=height,
            hip_flex_peak_deg=float(flex[begin:end, s, f, 0].max()),
            knee_flex_peak_deg=float(flex[begin:end, s, f, 1].max()),
            hip_excursion_deg=float(np.ptp(flex[begin - 1 : end + 1, s, f, 0])),
            knee_excursion_deg=float(np.ptp(flex[begin - 1 : end + 1, s, f, 1])),
            from_xy_m=initial.tolist(),
            to_xy_m=final.tolist(),
            kind="step" if horiz >= MIN_STEP_M else "in_place_swing",
          )
        )
        if horiz < MIN_STEP_M:
          rejected[foot]["in_place"] += 1
      support = c[:-1] & c[1:]
      supported_slip[foot] = dict(
        contact_time_s=float(dt[support].sum()),
        tangential_material_slip_m=None
        if geometric
        else float(np.sum(0.5 * (slip[1:, s, f] + slip[:-1, s, f]) * dt * support)),
      )
    jumps = []
    # Separate nearly synchronous bilateral jumps from alternating gait,
    # including fast gaits with momentary double flight.
    for left in [e for e in events if e["foot"] == "left"]:
      for right in [
        e for e in events if e["foot"] == "right" and e["kind"] != "bilateral_jump"
      ]:
        overlap = min(left["landing_s"], right["landing_s"]) - max(
          left["toeoff_s"], right["toeoff_s"]
        )
        if (
          abs(left["toeoff_s"] - right["toeoff_s"]) <= 0.07
          and abs(left["landing_s"] - right["landing_s"]) <= 0.09
          and overlap >= 0.05
        ):
          left["kind"] = right["kind"] = "bilateral_jump"
          jumps.append(
            dict(
              takeoff_s=max(left["toeoff_s"], right["toeoff_s"]),
              both_airborne_s=overlap,
            )
          )
          break
    events.sort(key=lambda e: e["toeoff_s"])
    steps = [e for e in events if e["kind"] == "step"]
    distance = float(np.linalg.norm(np.diff(pelvis[:, s, :2], axis=0), axis=1).sum())
    angle = np.rad2deg(np.arccos(np.clip(up[:, s], -1, 1)))
    bad = (up[:, s] < 0.45) | (pelvis[:, s, 2] < 0.46)
    ss = dict(
      footsteps=len(steps),
      footsteps_per_second=len(steps) / max(t[-1] - t[0], 0.001),
      same_foot_step_m=quant([e["step_m"] for e in steps]),
      swing_sole_clearance_m=quant([e["peak_clearance_m"] for e in steps]),
      feet={},
      bilateral_jumps=jumps,
      excluded=rejected,
      support_slip=supported_slip,
      complete_swings=events,
      pelvis_path_m=distance,
      court_coverage=coverage(pelvis[:, s, :2]),
      min_pelvis_height_m=float(pelvis[:, s, 2].min()),
      max_pelvis_tilt_deg=float(angle.max()),
      fall_observed=bool(bad.any()),
      first_fall_s=float(t[np.flatnonzero(bad)[0]]) if bad.any() else None,
    )
    for f, foot in enumerate(FEET):
      ee = [e for e in steps if e["foot"] == foot]
      ss["feet"][foot] = dict(
        steps=len(ee),
        same_foot_step_m=quant([e["step_m"] for e in ee]),
        peak_swing_clearance_m=quant([e["peak_clearance_m"] for e in ee]),
        hip_flexion_deg=quant(flex[:, s, f, 0]),
        knee_flexion_deg=quant(flex[:, s, f, 1]),
        swing_hip_peak_deg=quant([e["hip_flex_peak_deg"] for e in ee]),
        swing_knee_peak_deg=quant([e["knee_flex_peak_deg"] for e in ee]),
        swing_hip_excursion_deg=quant([e["hip_excursion_deg"] for e in ee]),
        swing_knee_excursion_deg=quant([e["knee_excursion_deg"] for e in ee]),
      )
    result["sides"][side] = ss
  result["rally_terminal_reason"] = terminal_reason
  return result


def contact_stances(a, strokes, *, hands=("left", "right")):
  """Match real racket touches to their nearest support/kinematic sample."""
  rows = []
  t = a["t"]
  for number, hit in enumerate(strokes, 1):
    stamp = float(hit["time"])
    # An externally initialized physical service can precede the trace.
    if stamp < t[0] - 0.001 or stamp > t[-1] + 0.001:
      continue
    side = SIDES.index(hit["side"])
    i = int(np.argmin(np.abs(t - stamp)))
    f = FEET.index(hands[side])
    other = 1 - f
    delta = a["foot_xy"][i, side, f] - a["foot_xy"][i, side, other]
    angles = a["flex_deg"][i, side]
    rows.append(
      dict(
        stroke=number,
        side=SIDES[side],
        racket_hand=hands[side],
        contact_s=stamp,
        sample_s=float(t[i]),
        sample_minus_contact_ms=float((t[i] - stamp) * 1000),
        ankle_separation_xy_m=float(np.linalg.norm(delta)),
        racket_side_ankle_ahead_toward_net_m=float((1 if side == 0 else -1) * delta[0]),
        lateral_separation_m=float(abs(delta[1])),
        racket_side_knee_flexion_deg=float(angles[f, 1]),
        opposite_knee_flexion_deg=float(angles[other, 1]),
        racket_side_hip_flexion_deg=float(angles[f, 0]),
        opposite_hip_flexion_deg=float(angles[other, 0]),
        racket_side_support=bool(a["contact"][i, side, f]),
        opposite_support=bool(a["contact"][i, side, other]),
      )
    )
  return rows


class LegMeasuredMatch:
  """Place first in the match MRO, wrapping MeasuredMatch or its descendants."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.leg_recorder = LegRecorder(self.model)
    self.leg_recorder.observe(self.data, self.data.time - self.start, save_pose=True)

  def step(self, ctrl):
    before = self.steps
    super().step(ctrl)
    if self.steps > before and (self.steps % 10 == 0 or self.reason):
      self.leg_recorder.observe(
        self.data,
        self.data.time - self.start,
        save_pose=self.steps % 40 == 0 or bool(self.reason),
      )

  def motion_report(self):
    report = super().motion_report()
    self.leg_recorder.observe(self.data, self.data.time - self.start, save_pose=True)
    a = self.leg_recorder.arrays()
    report["leg_measurement"] = summarize(a, terminal_reason=self.reason)
    report["leg_measurement"]["racket_contact_stances"] = contact_stances(
      a, self.strokes, hands=self.court.hands
    )
    path = getattr(self.court, "leg_trace_path", None)
    if path is not None:
      self.leg_recorder.save(path)
      report["leg_trace_file"] = str(path)
    return report


def from_qpos(source, out):
  from .cooperative import CooperativeCourt

  court = CooperativeCourt(hands=("left", "right"))
  m = court.model
  d = mujoco.MjData(m)
  reading = LegRecorder(m, geometric=True)
  with np.load(source, allow_pickle=False) as z:
    q = z["qpos_50hz"]
    ts = z["qpos_times_s"] if "qpos_times_s" in z else np.arange(len(q)) * 0.02
    if q.shape[1] != m.nq:
      raise ValueError("G1 state width mismatch")
    for xyz, stamp in zip(q, ts, strict=True):
      d.qpos[:] = xyz
      mujoco.mj_forward(m, d)
      reading.observe(d, float(stamp), save_pose=True)
  reading.save(out)
  return summarize(reading.arrays())


def run_placement(argv):
  from . import placement_match

  placement_match.main([*argv, "--record-legs"])


def matched_courts(reference, candidate, seeds):
  """Pool native, completed steps and racket contacts over paired live time."""
  rows = []
  for seed in seeds:
    paths = [folder / f"{seed}.json" for folder in (reference, candidate)]
    reports = [json.loads(p.read_text()) for p in paths]
    if (
      any(r["seed"] != seed for r in reports)
      or reports[0]["initial_serve"] != reports[1]["initial_serve"]
    ):
      raise ValueError(f"Different starting feeds for {seed}")
    profile = reports[0].get("net_profile", "flat")
    if profile != reports[1].get("net_profile", "flat"):
      raise ValueError(f"Different net profiles for {seed}")
    arrays = []
    for p in paths:
      with np.load(p.with_suffix(".legs.npz"), allow_pickle=False) as z:
        if bool(z["geometric_only"]):
          raise ValueError("Matched evaluation requires native measured support")
        arrays.append({k: z[k] for k in (*FIELDS, "geometric_only")})
    common = float(min(a["t"][-1] for a in arrays))
    case = dict(
      seed=seed,
      net_profile=profile,
      common_duration_s=float(common),
      initial_serve=reports[0]["initial_serve"],
    )
    for label, a, r, path in zip(
      ("reference", "candidate"), arrays, reports, paths, strict=True
    ):
      m = summarize(a, until=common)
      contacts = contact_stances(a, r["strokes"])
      recorded = {}
      for side in SIDES:
        ss = m["sides"][side]
        recorded[side] = dict(
          steps=[e for e in ss["complete_swings"] if e["kind"] == "step"],
          contact_stances=[
            h for h in contacts if h["side"] == side and h["contact_s"] <= common + 1e-8
          ],
          court_coverage=ss["court_coverage"],
          support_slip=ss["support_slip"],
          fall_in_common=ss["fall_observed"],
          fall_in_full_rally=r["leg_measurement"]["sides"][side]["fall_observed"],
        )
      case[label] = dict(
        path=str(path.resolve()),
        seconds=r["seconds"],
        hits=r["hits"],
        returns=r["returns"],
        terminal=r["reason"],
        common_hits=sum(h["time"] <= common + 1e-8 for h in r["strokes"]),
        common_crossings=sum(h["time"] <= common + 1e-8 for h in r["crossings"]),
        roles=recorded,
      )
    rows.append(case)
  metrics = {}
  for label in ("reference", "candidate"):
    metrics[label] = {}
    for side in SIDES:
      rr = [case[label]["roles"][side] for case in rows]
      steps = [e for r in rr for e in r["steps"]]
      contacts = [h for r in rr for h in r["contact_stances"]]
      support = [v for r in rr for v in r["support_slip"].values()]
      duration = sum(v["contact_time_s"] for v in support)
      total_slip = sum(v["tangential_material_slip_m"] for v in support)
      metrics[label][side] = dict(
        n_steps=len(steps),
        n_hits=len(contacts),
        steps={
          k: quant([e[k] for e in steps])
          for k in (
            "step_m",
            "peak_clearance_m",
            "hip_excursion_deg",
            "knee_excursion_deg",
          )
        },
        at_hits={
          k: quant([h[k] for h in contacts])
          for k in (
            "ankle_separation_xy_m",
            "racket_side_ankle_ahead_toward_net_m",
            "racket_side_knee_flexion_deg",
            "opposite_knee_flexion_deg",
            "racket_side_hip_flexion_deg",
            "opposite_hip_flexion_deg",
          )
        },
        weighted_stance_slip_m_per_support_s=total_slip / duration
        if duration > 0
        else None,
        full_rally_falls=sum(r["fall_in_full_rally"] for r in rr),
        court={
          k: quant([r["court_coverage"][k] for r in rr])
          for k in (
            "depth_range_m",
            "lateral_range_m",
            "convex_hull_m2",
            "net_displacement_m",
          )
        },
      )
  return dict(
    seeds=seeds,
    definition="Each seed contributes the shared live duration; pool individual complete swings or racket contacts by athlete. Court coverage statistics pool one value per seed. Full-rally scores and falls keep their actual duration.",
    metrics=metrics,
    cases=rows,
  )


def paired_cli(argv):
  p = argparse.ArgumentParser(description=matched_courts.__doc__)
  p.add_argument("baseline", type=Path)
  p.add_argument("candidate", type=Path)
  p.add_argument("--seeds", type=int, nargs="+", required=True)
  p.add_argument("--out", type=Path, required=True)
  args = p.parse_args(argv)
  report = matched_courts(args.baseline, args.candidate, args.seeds)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  with args.out.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(
      [
        "version",
        "side",
        "metric",
        "number_of_observations",
        "p25",
        "median",
        "p75",
        "aggregate",
      ]
    )
    for label, roles in report["metrics"].items():
      for side, values in roles.items():
        ncases = len(report["cases"])
        for group, num in (
          ("steps", values["n_steps"]),
          ("at_hits", values["n_hits"]),
          ("court", ncases),
        ):
          for field, q in values[group].items():
            w.writerow(
              [
                label,
                side,
                field,
                num,
                *([q["p25"], q["median"], q["p75"]] if q else ["", "", ""]),
                "",
              ]
            )
        w.writerow(
          [
            label,
            side,
            "weighted_material_slip_m_per_support_s",
            "",
            "",
            "",
            "",
            values["weighted_stance_slip_m_per_support_s"],
          ]
        )
        w.writerow(
          [
            label,
            side,
            "full_rally_falls",
            ncases,
            "",
            "",
            "",
            values["full_rally_falls"],
          ]
        )
  for label, roles in report["metrics"].items():
    for side, r in roles.items():

      def median(q):
        return round(q["median"], 3) if q else None

      print(
        label,
        side,
        r["n_steps"],
        "steps; median m",
        median(r["steps"]["step_m"]),
        r["n_hits"],
        "touches; median ankle distance m",
        median(r["at_hits"]["ankle_separation_xy_m"]),
      )


if __name__ == "__main__":
  if sys.argv[1:2] == ["paired"]:
    paired_cli(sys.argv[2:])
  elif sys.argv[1:2] == ["run"]:
    run_placement(sys.argv[2:])
  else:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = from_qpos(args.source, args.output)
    print(json.dumps(report, indent=2))
