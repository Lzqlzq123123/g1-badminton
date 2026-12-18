"""Development-only recovery for the native live shuttle audition."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from supermimic.badminton import native_air_option, native_duel
from supermimic.badminton.curved_net import curved_model, net_top
from supermimic.badminton.footwork import KD, KP
from supermimic.badminton.fullcourt_jump import ease, plan_mobile_fast
from supermimic.badminton.moving_jump_skill import MovingJumpSkill
from supermimic.badminton.scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT, SIDES
from supermimic.badminton.stroke import FULL, state_of


@dataclass(frozen=True)
class Profile:
  pitch: float
  knee: float
  roll: float = 0.0
  balance: float = 0.0
  arm: float = 0.0
  blend: float = 0.08


@dataclass(frozen=True)
class Handoff:
  extension: float
  bilateral_s: float
  blend_s: float = 0.09


class Soles:
  def __init__(self, jump):
    self.jump = jump
    self.indices = {int(g): i for i, geoms in enumerate(jump.feet) for g in geoms}
    self.wrench = np.empty(6)

  def load(self, model, data):
    load = np.zeros(2)
    for i in range(data.ncon):
      contact = data.contact[i]
      if contact.efc_address < 0 or self.jump.floor not in contact.geom:
        continue
      foot = self.indices.get(int(sum(contact.geom) - self.jump.floor))
      if foot is not None:
        mujoco.mj_contactForce(model, data, i, self.wrench)
        load[foot] += max(0.0, self.wrench[0])
    return load


class Recovery:
  def __init__(self, court, side, profile):
    self.profile = profile
    self.motor = court.jump_planners[side]
    self.walk = court.walkers[side]
    self.soles = Soles(self.motor.jump)
    self.last_time = None
    self.saw_hit = False
    self.release = None
    self.touchdown = None
    self.stable_s = 0.0
    self.longest_stable_s = 0.0
    self.first_stable = None
    self.fall = None
    self.first_air = None
    self.hit = None
    self.legs = None
    self.arm_weight = 0.0
    self.rows = []
    self.handover = None
    self.support_start = None
    self.loaded = np.zeros(2)
    self.load_filtered = np.zeros(2)
    self.release_xyz = None
    self.release_v = None
    self.ankles = np.array(
      [
        court.model.body(f"{SIDES[side]}/{foot}_ankle_roll_link").id
        for foot in ("left", "right")
      ]
    )

  def observe(self, court, data):
    if self.last_time == data.time:
      return
    self.last_time = data.time
    m, w, p = court.model, self.walk, self.profile
    root = w.angular - 3
    rot = data.xmat[w.pelvis].reshape(3, 3)
    xyz = data.xpos[w.pelvis]
    load = self.soles.load(m, data)
    self.loaded = load
    self.load_filtered += (PHYSICS_DT / 0.008) * (load - self.load_filtered)
    clearance = self.motor.jump.sole_clearance(data)
    airborne = (load < 1.0).all() and clearance.min() > 0.01
    t = float(data.time)
    hit = data.sensordata[self.motor.touch] > 0
    if airborne and self.first_air is None:
      self.first_air = t
    if hit and not self.saw_hit:
      self.saw_hit = True
      self.hit = dict(
        time=t,
        foot_load_n=load.tolist(),
        sole_clearance_m=clearance.tolist(),
        airborne=bool(airborne),
      )
    if self.saw_hit and not hit and self.release is None:
      self.release = t
      self.release_xyz = data.qpos[self.motor.bq : self.motor.bq + 3].tolist()
      self.release_v = data.qvel[self.motor.bv : self.motor.bv + 3].tolist()
    if (
      self.first_air is not None
      and t - self.first_air > 0.04
      and load.max() >= 1.0
      and self.touchdown is None
    ):
      self.touchdown = dict(
        time=t, foot_load_n=load.tolist(), sole_clearance_m=clearance.tolist()
      )
    if (xyz[2] < 0.46 or rot[2, 2] < 0.45) and self.fall is None:
      self.fall = t
    stable = (
      self.touchdown is not None
      and (load >= 1.0).all()
      and xyz[2] > 0.55
      and rot[2, 2] > 0.90
      and abs(data.qvel[root + 2]) < 0.45
    )
    self.stable_s = self.stable_s + PHYSICS_DT if stable else 0.0
    self.longest_stable_s = max(self.stable_s, self.longest_stable_s)
    if self.stable_s >= 0.12 and self.first_stable is None:
      self.first_stable = t
    self.rows.append(
      (
        t,
        *xyz,
        rot[2, 2],
        *load,
        *clearance,
        *data.qvel[root : root + 6],
        *data.qpos[w.q[:12]],
        *data.xpos[self.ankles, :2].ravel(),
        *data.qpos[self.motor.bq : self.motor.bq + 7],
        *data.qvel[self.motor.bv : self.motor.bv + 6],
      )
    )
    if isinstance(p, Handoff):
      if (
        self.release is not None
        and self.touchdown is not None
        and self.support_start is None
        and t - self.touchdown["time"] >= 0.024
        and stable
        and self.stable_s >= p.bilateral_s
      ):
        self.support_start = t
      return
    if self.release is None or p is None:
      return

    # Align the shanks to the measured pelvis attitude. Before touchdown,
    # move the soles ahead of the CoM to arrest the native forward lean.
    theta = np.arctan2(-rot[2, 0], rot[2, 2])
    rho = np.arctan2(rot[2, 1], rot[2, 2])
    vx, vy = data.qvel[root : root + 2] @ rot[:2, :2]
    omega = data.qvel[w.angular : w.angular + 3]
    since_release = t - self.release
    since_touch = 0.0 if self.touchdown is None else t - self.touchdown["time"]
    flex = p.knee
    tuck = p.pitch
    if self.touchdown is not None:
      # Load transfer is sensor-gated. Reduce the capture placement once
      # the feet are supporting the body and extend during deceleration.
      settle = ease(since_touch / 0.18)
      flex += settle * (0.43 - flex)
      tuck *= 1.0 - 0.78 * settle
    targets = np.zeros((2, 6))
    targets[:, 0] = -0.50 * flex - tuck - 0.22 * theta - 0.045 * omega[1] - 0.14 * vx
    targets[:, 1] = -0.78 * rho + p.roll - 0.09 * vy + np.array([0.10, -0.10])
    targets[:, 3] = flex
    targets[:, 4] = -0.87 * theta - targets[:, 0] - flex
    targets[:, 5] = -0.82 * rho - targets[:, 1]
    if self.touchdown is not None and p.balance:
      # Extend the lower-loaded leg while preserving the loaded stance.
      unloaded = np.clip((0.45 - load / max(1.0, load.sum())) / 0.40, 0.0, 1.0)
      targets[:, [0, 3, 4]] += (
        p.balance
        * unloaded[:, None]
        * np.array([0.55, -1.0, 0.38])
        * (1.0 - ease(since_touch / 0.16))
      )
    self.legs = targets.ravel()
    self.arm_weight = p.arm * ease(since_release / 0.10)

  def apply(self, court, data, cmd):
    self.observe(court, data)
    if isinstance(self.profile, Handoff):
      self.load_transfer(court, data, cmd)
      return
    if self.legs is None:
      return
    p = self.profile
    u = ease((data.time - self.release) / p.blend)
    handover = ease((data.time - court.jump_strike - 1.09) / 0.26)
    w = self.walk
    ids = w.actuators[:12]
    ctrl_range = court.model.actuator_ctrlrange[ids].T
    cmd[ids] = np.clip(
      cmd[ids] + u * (1.0 - handover) * (self.legs - cmd[ids]), *ctrl_range
    )
    arm = court.active_arm
    cmd[arm] += self.arm_weight * (1.0 - handover) * (court.ready[arm] - cmd[arm])

  def load_transfer(self, court, data, cmd):
    """Blend toward measured-state walking torque and seat the light foot."""
    profile, w = self.profile, self.walk
    bounds = court.model.actuator_ctrlrange
    if self.support_start is not None:
      elapsed = data.time - self.support_start
      gain = ease(elapsed / profile.blend_s)
      q, dq = data.qpos[w.q[:15]], data.qvel[w.dq[:15]]
      equivalent = q + (KP * (w.targets - q) + (court.high_d - KD) * dq) / court.high_k
      ids = w.actuators
      cmd[ids] = np.clip(cmd[ids] + gain * (equivalent - cmd[ids]), *bounds[ids].T)
    if self.touchdown is not None and profile.extension and self.release is not None:
      elapsed = data.time - self.touchdown["time"]
      load = self.load_filtered
      if load.sum() > 24.0:
        low = np.clip((0.42 - load / load.sum()) / 0.34, 0.0, 1.0)
        envelope = ease(elapsed / 0.028) * (1.0 - ease((elapsed - 0.16) / 0.14))
        ids = self.motor.jump.legs
        delta = (
          profile.extension * envelope * low[:, None] * np.array([0.60, -1.0, 0.34])
        )
        cmd[ids] = np.clip(cmd[ids] + delta, bounds[ids, 0], bounds[ids, 1])

  def evidence(self, origin):
    def event_time(t):
      return None if t is None else t - origin

    def relative(event):
      return None if event is None else dict(event, time=event_time(event["time"]))

    return dict(
      hit=relative(self.hit),
      release_s=event_time(self.release),
      first_air_s=event_time(self.first_air),
      touchdown=relative(self.touchdown),
      longest_stable_s=self.longest_stable_s,
      first_stable_s=event_time(self.first_stable),
      first_fall_s=event_time(self.fall),
      gain_handover_s=event_time(self.handover),
      support_feedback_start_s=event_time(self.support_start),
      release_xyz=self.release_xyz,
      release_v=self.release_v,
    )


class TrialCourt(native_duel.DuelCourt):
  profile = None
  recovery = None

  def engage(self, data, side):
    super().engage(data, side)
    self.recovery = None
    self.recovery_data = data

  def release(self):
    if self.recovery is not None and self.jump_side is not None:
      self.recovery.handover = float(self.recovery_data.time)
    super().release()

  def overlay(self, data, cmd):
    super().overlay(data, cmd)
    if (
      self.jump_side is not None
      and self.jump_strike is not None
      and data is self.recovery_data
    ):
      if self.recovery is None:
        self.recovery = Recovery(self, self.jump_side, self.profile)
      # Calling from both drive and match.step must not add the residual twice.
      # The native overlay rewrites these same controlled channels first.
      self.recovery.apply(self, data, cmd)

  def drive(self, data, ctrl):
    if (
      self.recovery is not None
      and self.jump_side is None
      and data is self.recovery_data
    ):
      self.recovery.observe(self, data)
    super().drive(data, ctrl)


def scout_rank(motor, state, signal):
  """Shortlist native legal airborne actions by landing posture and flight."""
  hits = np.flatnonzero(signal[:, motor.touch] > 0)
  if not len(hits):
    return None
  first = hits[0]
  released = np.flatnonzero(signal[first:, motor.touch] <= 0)
  if not len(released):
    return None
  release = first + released[0]
  vel = state[release, 1 + motor.model.nq + motor.bv :][:3]
  sign = motor.frame[0]
  if vel[2] >= 0 or sign * vel[0] <= 0:
    return None
  ball = state[:, 1 + motor.bq : 4 + motor.bq]
  crossing = np.flatnonzero(sign * ball[release:, 0] > 0)
  if not len(crossing):
    return None
  k = release + crossing[0]
  a, b = ball[k - 1 : k + 1]
  cross = a + (b - a) * (-a[0] / (b[0] - a[0]))
  if (
    abs(cross[1]) >= HALF_WIDTH
    or cross[2] - motor.cork_radius <= net_top(cross[1], curved_model(motor.model))
    or signal[release : k + 1, [motor.any_touch, motor.floor, motor.net]].any()
  ):
    return None
  work = motor.work[0]
  mujoco.mj_setState(motor.model, work, state[first], FULL)
  mujoco.mj_fwdPosition(motor.model, work)
  if (
    motor.jump.feet_on_floor(work).any()
    or motor.jump.sole_clearance(work).min() <= 0.01
  ):
    return None
  floor = np.flatnonzero(signal[k:, motor.floor] > 0)
  inside = 0.0
  if floor.size:
    x, y = ball[k + floor[0], :2]
    if not (0 < sign * x <= HALF_LENGTH and abs(y) <= HALF_WIDTH):
      return None
    inside = 1.0
  posture = state[:, motor.root : motor.root + 7]
  up = 1.0 - 2.0 * (posture[:, 4] ** 2 + posture[:, 5] ** 2)
  if up.min() < 0.45 or posture[:, 2].min() < 0.46:
    return None
  return float(
    10.0 * up[-300:].mean()
    + 5.0 * posture[-300:, 2].mean()
    + inside
    + 0.1 * min(-vel[2], 3.0)
    - 0.10 * abs(cross[1])
  )


class LandingSearch:
  def __init__(self, mode):
    self.mode = mode
    self.original = native_air_option._shadow_result
    self.main = None
    self.trials = []
    self.seed = None

  def coupled(self, view, data, side, reset, nominal, rows):
    # The only extra source is verify_legs.py's public 890619 launch
    # experiment. It contains native feedback results for one open origin.
    source = Path(__file__).resolve().parent.parent / "air_landing/verified.json"
    selection = {row["i"]: row["params"] for row in json.loads(source.read_text())}
    motor = view.jump_planners[side]
    commands = motor.commands
    jump_controls = motor.jump.controls
    profiles = (4, 6, 3, 0) if self.mode != "coupled" else (3, 6, 4, 0)
    for index in profiles:
      reset()
      view.profile = None
      residual = MovingJumpSkill(selection[index], PHYSICS_DT).targets
      ids = view.walkers[side].actuators[:12]

      def adjusted(actions, residual=residual, ids=ids):
        drives = commands(actions)
        n = min(len(residual), drives.shape[1])
        drives[:, :n, ids] += residual[:n]
        return drives

      def adjusted_aim(ready, elapsed, residual=residual, ids=ids):
        drives = jump_controls(ready, elapsed)
        ticks = np.clip(
          np.rint(np.asarray(elapsed) / PHYSICS_DT).astype(int), 0, len(residual) - 1
        )
        drives[..., ids] += residual[ticks]
        return drives

      scouts = []
      batch = []
      original_score = motor.score

      def remember(actions, batch=batch):
        drives = commands(actions)
        batch[:] = [drives]
        return drives

      def scout(
        states, signals, original_score=original_score, scouts=scouts, batch=batch
      ):
        scores = original_score(states, signals)
        for i, (state, signal) in enumerate(zip(states, signals, strict=True)):
          candidate = scout_rank(motor, state, signal)
          if candidate is not None:
            scouts.append((candidate, batch[0][i].copy()))
        return scores

      if self.mode in {"coupled_aim", "contact"}:
        motor.jump.controls = adjusted_aim
        motor.commands = remember
        motor.score = scout
      else:
        motor.commands = adjusted
      try:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 24640]))
        chosen, plan = plan_mobile_fast(motor, data, rng, view.jump_iterations)
      finally:
        if self.mode in {"coupled_aim", "contact"}:
          del motor.jump.controls
          del motor.score
        del motor.commands
      finalists = [("native_rank", plan["accept_jump"], chosen)]
      for rank, trial in sorted(scouts, key=lambda item: item[0], reverse=True)[:4]:
        if not any(np.array_equal(trial, known) for _, _, known in finalists):
          finalists.append((f"landing_rank_{rank:.3f}", True, trial))
      for route, quick_legal, trial in finalists:
        feedbacks = [None]
        for feedback in feedbacks:
          reset()
          view.profile = feedback
          verdict = self.original(view, data, side, trial)
          observed = view.recovery.evidence(float(view.jump_strike))
          legal_flight = (
            quick_legal
            and verdict["airborne"]
            and verdict["cleared"]
            and verdict.get("first_floor_xy") is not None
            and verdict["in_landing_or_opponent_contact"]
            and not verdict.get("fault")
            and verdict["release_v"][2] < 0.0
          )
          verdict["accepted"] = bool(
            verdict["accepted"]
            and legal_flight
            and observed["hit"]
            and observed["hit"]["airborne"]
            and observed["first_fall_s"] is None
            and observed["longest_stable_s"] >= 0.12
          )
          rows.append(
            dict(
              leg_profile=index,
              rank=route,
              motor_search=plan,
              feedback=None if feedback is None else asdict(feedback),
              result=verdict,
              measured=observed,
            )
          )
          print("coupled", index, route, feedback, verdict, observed, flush=True)
          if verdict["accepted"]:
            nominal[:] = trial
            return verdict, feedback
          if (
            self.mode == "contact"
            and feedback is None
            and legal_flight
            and observed["longest_stable_s"] >= 0.02
          ):
            feedbacks.extend(
              [
                Handoff(0.10, 0.020),
                Handoff(0.19, 0.020),
                Handoff(0.25, 0.012),
                Handoff(0.0, 0.020),
                Handoff(0.13, 0.040),
              ]
            )
          if (
            self.mode == "wrist"
            and route == "native_rank"
            and feedback is None
            and verdict["recovered"]
            and observed["first_fall_s"] is None
            and observed["hit"] is not None
            and observed["hit"]["airborne"]
          ):
            corrected = self.wrist(
              view,
              data,
              side,
              reset,
              motor,
              trial,
              rows,
              index,
              observed["hit"]["time"],
            )
            if corrected is not None:
              nominal[:] = corrected
              return rows[-1]["result"], None
    return None

  def wrist(self, view, data, side, reset, motor, base, rows, index, hit):
    """Preserve the stable jump and vary only the terminal wrist face."""
    reset()
    time = np.arange(len(base)) * PHYSICS_DT
    weight = ease((time - (hit - 0.075)) / 0.052) * (
      1.0 - ease((time - hit - 0.008) / 0.068)
    )
    axes = motor.arm.a[4:7]
    bounds = motor.model.actuator_ctrlrange
    proposals = []
    controls = []
    for axis, sign, size in product(axes, (-1.0, 1.0), (0.07, 0.14, 0.23, 0.34)):
      cmd = base.copy()
      cmd[:, axis] = np.clip(cmd[:, axis] + sign * size * weight, *bounds[axis])
      controls.append(cmd)
      proposals.append((motor.model.actuator(int(axis)).name, sign * size))
    controls = np.stack(controls)
    split = round((hit - 0.076) / PHYSICS_DT)
    before, _ = motor.pool.rollout(
      motor.model, motor.work, state_of(motor.model, data), base[:split]
    )
    states, signals = motor.pool.rollout(
      motor.model, motor.work, before[0, -1], controls[:, split:]
    )
    scores = []
    for i, (state, signal) in enumerate(zip(states, signals, strict=True)):
      score = scout_rank(motor, state, signal)
      if score is not None:
        scores.append((score, i))
    print("wrist shortlist", index, len(scores), proposals, flush=True)
    for rank, i in sorted(scores, reverse=True)[:8]:
      reset()
      verdict = self.original(view, data, side, controls[i])
      measured = view.recovery.evidence(float(view.jump_strike))
      verdict["accepted"] = bool(
        verdict["accepted"]
        and verdict.get("first_floor_xy")
        and measured["hit"]
        and measured["hit"]["airborne"]
        and measured["first_fall_s"] is None
        and measured["longest_stable_s"] >= 0.12
      )
      rows.append(
        dict(
          leg_profile=index,
          wrist_correction=proposals[i],
          rank=rank,
          result=verdict,
          measured=measured,
        )
      )
      print("wrist", index, proposals[i], verdict, measured, flush=True)
      if verdict["accepted"]:
        return controls[i]
    return None

  def judge(self, view, data, side, controls):
    base = mujoco.MjData(view.model)
    mujoco.mj_copyData(base, view.model, data)
    fields = (
      "goals",
      "commands",
      "next_command",
      "height",
      "speed_limits",
      "arrival_time",
      "active_receiver",
      "heading",
      "turn_live",
    )
    memory = {key: deepcopy(getattr(view, key)) for key in fields}
    walks = [w.snapshot() for w in view.walkers]
    launch = float(data.time)
    params = [None]
    if not self.trials and self.mode == "postrelease":
      params.extend(
        Profile(pitch, knee, balance=b, arm=arm)
        for arm, b, pitch, knee in product(
          (0.0, 0.65), (0.10,), (0.2, 0.42, 0.64), (0.45, 0.72, 1.0)
        )
      )
    rows = []
    winner = None

    def reset():
      view.release()
      mujoco.mj_copyData(data, view.model, base)
      for k, v in memory.items():
        setattr(view, k, deepcopy(v))
      for w, saved in zip(view.walkers, walks, strict=True):
        w.restore(deepcopy(saved))
      view.engage(data, side)

    try:
      for profile in params:
        reset()
        view.profile = profile
        verdict = self.original(view, data, side, controls)
        observed = view.recovery.evidence(launch)
        verdict["accepted"] = bool(
          verdict["accepted"]
          and observed["hit"]
          and observed["hit"]["airborne"]
          and observed["first_fall_s"] is None
          and observed["longest_stable_s"] >= 0.12
        )
        print(
          "shadow",
          profile,
          verdict["accepted"],
          "stable",
          round(observed["longest_stable_s"], 3),
          "fall",
          observed["first_fall_s"],
          "final",
          round(verdict["final_pelvis_height_m"], 3),
          round(verdict["final_pelvis_up"], 3),
          flush=True,
        )
        rows.append(
          dict(
            profile=None if profile is None else asdict(profile),
            result=verdict,
            measured=observed,
          )
        )
        if profile is None and not (
          verdict["airborne"]
          and verdict["cleared"]
          and verdict["in_landing_or_opponent_contact"]
          and not verdict.get("fault")
          and verdict["release_v"]
          and verdict["release_v"][2] < 0
        ):
          break
        if verdict["accepted"]:
          winner = profile
          break
      if (
        self.mode != "postrelease"
        and not self.trials
        and verdict["airborne"]
        and verdict["cleared"]
        and verdict["in_landing_or_opponent_contact"]
        and not verdict.get("fault")
        and not verdict["accepted"]
      ):
        coupled = self.coupled(view, data, side, reset, controls, rows)
        if coupled is not None:
          verdict, winner = coupled
      self.trials.append(rows)
      self.main.profile = winner
      if verdict["accepted"]:
        trace_path = self.main.duel_leg_trace_path
        np.savez_compressed(
          trace_path.with_suffix(".shadow.npz"),
          samples=np.asarray(view.recovery.rows),
          columns=COLUMNS,
        )
      return verdict
    finally:
      view.profile = None


COLUMNS = (
  "time",
  "pelvis_x",
  "pelvis_y",
  "pelvis_z",
  "pelvis_up",
  "left_n",
  "right_n",
  "left_clearance",
  "right_clearance",
  "pelvis_vx",
  "pelvis_vy",
  "pelvis_vz",
  "pelvis_wx",
  "pelvis_wy",
  "pelvis_wz",
  *[f"joint_{i}" for i in range(12)],
  "left_ankle_x",
  "left_ankle_y",
  "right_ankle_x",
  "right_ankle_y",
  *[f"shuttle_qpos_{i}" for i in range(7)],
  *[f"shuttle_qvel_{i}" for i in range(6)],
)


def finish_recovery(match, recovery):
  """Continue hardware-equivalent control in the existing data after scoring."""
  from supermimic.badminton.leg_measurement import intervals

  data, court = match.data, match.court
  side = SIDES.index(recovery.motor.jump.side)
  point_end = float(data.time)
  walk = recovery.walk
  move_start = None
  move_from = None
  move_goal = None
  # The point remains scored at the first floor contact. Keep the same two
  # robots and falling shuttle integrated while they return to their bases.
  if match.reason == "floor":
    court.active_receiver = None
    court.turn_live = False
    court.goals[:] = data.xpos[court.pelves, :2]
    while data.time < max(point_end + 0.60, court.jump_strike + 1.90) - 1e-9:
      recovery.observe(court, data)
      if court.jump_side is not None and data.time >= court.jump_end:
        court.release()
      if (
        court.jump_side is None
        and recovery.first_stable is not None
        and move_start is None
      ):
        move_start = float(data.time)
        move_from = data.xpos[walk.pelvis, :2].copy()
        move_goal = np.array([(2 * side - 1) * court.recovery_depth[side], 0.0])
        court.goals[side] = move_goal
      ctrl = court.ready.copy()
      court.drive(data, ctrl)
      data.ctrl[:] = ctrl
      mujoco.mj_step(court.model, data)
      match.record_pose()
  recovery.observe(court, data)
  metrics = recovery.evidence(match.start)
  ending = data.xpos[walk.pelvis, :2].copy()
  metrics.update(
    point_end_s=point_end - match.start,
    physics_end_s=float(data.time - match.start),
    final_pelvis_m=float(data.xpos[walk.pelvis, 2]),
    final_pelvis_up=float(data.xmat[walk.pelvis, 8]),
  )
  rows = np.asarray(recovery.rows)
  metrics["return_to_base"] = None
  if move_start is not None:
    direction = move_goal - move_from
    distance = np.linalg.norm(direction)
    complete = []
    for foot in range(2):
      for lo, hi in intervals(rows[:, 5 + foot] < 1.0):
        if lo == 0 or hi == len(rows) or rows[lo, 0] < move_start - 0.005:
          continue
        if rows[hi, 0] - rows[lo, 0] < 0.05 or rows[lo:hi, 7 + foot].max() <= 0.01:
          continue
        offset = 27 + 2 * foot
        delta = rows[hi, offset : offset + 2] - rows[lo - 1, offset : offset + 2]
        if np.linalg.norm(delta) >= 0.02:
          complete.append(
            dict(
              foot=("left", "right")[foot],
              toe_off_s=rows[lo, 0] - match.start,
              loaded_s=rows[hi, 0] - match.start,
              displacement_xy_m=delta.tolist(),
            )
          )
    metrics["return_to_base"] = dict(
      start_s=move_start - match.start,
      goal_xy=move_goal.tolist(),
      displacement_xy_m=(ending - move_from).tolist(),
      completed_steps=complete,
      progress_m=float((ending - move_from) @ direction / max(1e-9, distance)),
    )
  np.savez_compressed(
    court.duel_leg_trace_path.with_suffix(".recovery.npz"),
    samples=rows,
    columns=COLUMNS,
    point_start=match.start,
    point_end=point_end,
  )
  return metrics


def install(match_class, mode):
  """Patch only this process, leaving the repository entry and stock run untouched."""
  search = LandingSearch(mode)
  original = native_air_option.AirOption

  class Option(original):
    def __init__(self, workers, seed):
      super().__init__(workers, seed)
      self.seed = seed

    def play(self, planner, env, side, previous):
      search.main = planner.court
      search.seed = self.seed
      search.trials.clear()
      starting = len(self.events)
      start = perf_counter()
      result = super().play(planner, env, side, previous)
      if len(self.events) > starting:
        self.events[-1]["development_shadow_recovery"] = deepcopy(search.trials)
        self.events[-1]["adapter_wall_s"] = perf_counter() - start
      return result

  class ObservedRecoveryMatch(match_class):
    def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)
      self.poses = []
      if self.record:
        handover = self.data.time - self.start
        # The existing native service records release and every 40th step.
        self.poses.extend(
          (n * 40 * PHYSICS_DT, pose)
          for n, (pose, _, _) in enumerate(self.frames[:-1])
          if n * 40 * PHYSICS_DT < handover - 1e-9
        )
        self.record_pose()

    def record_pose(self):
      if self.record:
        self.poses.append((self.data.time - self.start, self.data.qpos.copy()))

    def step(self, ctrl):
      t = self.data.time
      super().step(ctrl)
      if self.data.time != t:
        self.record_pose()

    def motion_report(self):
      result = super().motion_report()
      recovery = self.court.recovery
      if recovery is not None and recovery.hit is not None:
        result["main_recovery"] = finish_recovery(self, recovery)
      if self.record:
        timestamps, qpos = zip(*self.poses, strict=True)
        np.savez_compressed(
          self.court.duel_leg_trace_path.with_suffix(".poses.npz"),
          time_s=np.asarray(timestamps),
          qpos=np.stack(qpos),
        )
      return result

  TrialCourt.match_class = ObservedRecoveryMatch
  native_duel.DuelCourt = TrialCourt
  native_air_option.AirOption = Option
  native_air_option._shadow_result = search.judge
