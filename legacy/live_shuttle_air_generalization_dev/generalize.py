"""Process-local transfer and exact repeated-rollout reuse for live shuttle jumps."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import blake2b
from time import perf_counter, process_time

import mujoco
import numpy as np

from supermimic.badminton import native_air_option
from supermimic.badminton.scene import PHYSICS_DT, SIDES

IMPACT_SAMPLES = round(0.100 / PHYSICS_DT)


def foot_forces(model, data, soles):
  out = np.zeros((2, 3))
  wrench = np.empty(6)
  floor = soles.jump.floor
  for i in range(data.ncon):
    contact = data.contact[i]
    if contact.efc_address < 0:
      continue
    g0, g1 = contact.geom
    if g0 == floor:
      foot, sign = soles.indices.get(int(g1)), 1
    elif g1 == floor:
      foot, sign = soles.indices.get(int(g0)), -1
    else:
      continue
    if foot is not None:
      mujoco.mj_contactForce(model, data, i, wrench)
      out[foot] += sign * (contact.frame.reshape(3, 3).T @ wrench[:3])
  return out


def impact_class(base):
  class ImpactRecovery(base):
    def __init__(self, court, side, profile):
      super().__init__(court, side, profile)
      self.sampled_forces = []
      self.closest_air_gap = None
      self.body_mass = float(court.model.body_subtreemass[self.walk.pelvis])

    def observe(self, court, data):
      fresh = self.last_time != data.time
      super().observe(court, data)
      if fresh:
        row = self.rows[-1]
        if max(row[5:7]) < 1.0 and min(row[7:9]) > 0.01 and self.touchdown is None:
          ball = data.qpos[self.motor.bq : self.motor.bq + 3]
          sweet = data.sensordata[self.motor.sweet : self.motor.sweet + 3]
          gap = float(np.linalg.norm(ball - sweet))
          if self.closest_air_gap is None or gap < self.closest_air_gap[1]:
            self.closest_air_gap = (float(data.time), gap)
      if (
        fresh
        and self.touchdown is not None
        and len(self.sampled_forces) < IMPACT_SAMPLES
      ):
        self.sampled_forces.append(foot_forces(court.model, data, self.soles))

    def evidence(self, origin):
      result = super().evidence(origin)
      if self.closest_air_gap is not None:
        time, gap = self.closest_air_gap
        result["closest_air_racket_gap_m"] = gap
        result["closest_air_gap_s"] = time - origin
      if len(self.sampled_forces) == IMPACT_SAMPLES:
        feet = np.sum(self.sampled_forces, axis=0) * PHYSICS_DT
        impulse = feet.sum(axis=0)
        z = float(impulse[2] / self.body_mass)
        xy = float(np.linalg.norm(impulse[:2]) / self.body_mass)
        result["impact_100ms"] = dict(
          normal_mps=z,
          tangential_mps=xy,
          impulse_world_ns=impulse.tolist(),
          per_foot_world_ns=feet.tolist(),
          mass_kg=self.body_mass,
          bounded=bool(0 < z <= 3.25 and xy <= 1.35),
        )
      return result

  return ImpactRecovery


class ExactRolloutReuse:
  """Reuse only identical controls and initial state within one native search."""

  def __init__(self, backend, enable):
    self.backend = backend
    self.enable = enable
    self.previous = {}
    self.calls = []
    self.sensors = None

  def rollout(self, model, data, initial_state, control):
    start = perf_counter()
    control = np.asarray(control)
    if control.ndim != 3:
      answer = self.backend.rollout(model, data, initial_state, control)
      self.calls.append(
        dict(candidates=1, reused=0, steps=len(control), wall_s=perf_counter() - start)
      )
      return answer
    n, steps = control.shape[:2]
    initial_state = np.asarray(initial_state)
    reused = 0
    if self.enable and initial_state.ndim == 1:
      prefix = blake2b(np.ascontiguousarray(initial_state), digest_size=16).digest()
      keys = [
        (prefix, blake2b(np.ascontiguousarray(row), digest_size=16).digest())
        for row in control
      ]
      missing = [i for i, key in enumerate(keys) if key not in self.previous]
      reused = n - len(missing)
      if not reused:
        answer = self.backend.rollout(model, data, initial_state, control)
      else:
        native = (
          self.backend.rollout(model, data, initial_state, control[missing])
          if missing
          else None
        )
        misses = {i: j for j, i in enumerate(missing)}
        answer = tuple(
          np.stack(
            [
              self.previous[key][part] if i not in misses else native[part][misses[i]]
              for i, key in enumerate(keys)
            ]
          )
          for part in range(2)
        )
      self.previous = {key: (answer[0][i], answer[1][i]) for i, key in enumerate(keys)}
    else:
      answer = self.backend.rollout(model, data, initial_state, control)
    self.calls.append(
      dict(candidates=n, reused=reused, steps=steps, wall_s=perf_counter() - start)
    )
    return answer


def shadow_cycle(prior, search, planner, env, side, event):
  court = planner.court
  # Trials cannot mutate the match. Stance delay observes real simulated load
  # in the branch and is replayed as live controls only after a valid audition.
  view = type(court)(
    jump_mode="opportunity",
    jump_motor="fast",
    jump_workers=1,
    jump_iterations=court.jump_iterations,
    fast_approach=True,
  )
  start = perf_counter()
  data = native_air_option._copy_court(court, view, env.data)
  motor = view.jump_planners[side]
  feet = prior.Soles(motor.jump)
  load = feet.load(view.model, data)
  delay = 0
  chosen = None
  try:

    def shadow_step(cmd):
      view.overlay(data, cmd)
      data.ctrl[:] = cmd
      mujoco.mj_step(view.model, data)
      return data.sensordata[motor.any_touch] <= 0 and data.sensordata[motor.floor] <= 0

    if event.get("rejected") == "stance":
      while delay < round(0.068 / PHYSICS_DT) and not (load >= 1.0).any():
        cmd = view.ready.copy()
        view.drive(data, cmd)
        if not shadow_step(cmd):
          return None
        delay += 1
        load = feet.load(view.model, data)
      event["transfer_stance_delay_s"] = delay * PHYSICS_DT
      event["transfer_new_foot_load_n"] = load.tolist()
    if not (load >= 1.0).any() or data.xmat[motor.jump.pelvis, 8] < np.cos(
      np.deg2rad(30)
    ):
      return None

    # Select a contact from the physical incoming state after stance delay.
    chance = planner.opportunity(data, side)
    if chance is None:
      return None
    _, flight, point = chance
    wait = round(max(0.0, flight - motor.horizon - 0.12) / PHYSICS_DT)
    event["transfer_window_s"] = float(flight)
    event["transfer_window_xyz"] = point.tolist()
    if not native_air_option._plant(view, data, side, point, wait, shadow_step):
      event["transfer_rejected"] = "premature_contact"
      return None

    planted = mujoco.MjData(view.model)
    mujoco.mj_copyData(planted, view.model, data)
    memory = {
      name: np.asarray(getattr(view, name)).copy() for name in ("goals", "commands")
    }
    next_command = view.next_command
    walkers = [walk.snapshot() for walk in view.walkers]

    def reset():
      view.release()
      mujoco.mj_copyData(data, view.model, planted)
      for name, value in memory.items():
        getattr(view, name)[:] = value
      view.next_command = next_command
      for walk, state in zip(view.walkers, walkers, strict=True):
        walk.restore(deepcopy(state))
      view.engage(data, side)

    rows = event["transfer_shadow_trials"] = []
    nominal = np.empty((round(1.12 / PHYSICS_DT), view.model.nu))
    close_candidates = []

    def record_close(active, sample, striker, controls):
      report = search.native_shadow(active, sample, striker, controls)
      observed = active.recovery.evidence(float(active.jump_strike))
      if close_legal(report, observed) and observed["longest_stable_s"] >= 0.050:
        close_candidates.append((observed["longest_stable_s"], controls.copy()))
      return report

    search.original = record_close
    verdict = search.coupled(view, data, side, reset, nominal, rows)
    if verdict is None and close_candidates:
      amended = choose_feedback(
        prior, search, view, data, side, reset, rows, close_candidates
      )
      if amended is not None:
        nominal, verdict = amended
    if verdict is None:
      event["transfer_rejected"] = "no_joint_flight_and_landing_candidate"
      return None
    prediction, feedback = verdict
    measured = view.recovery.evidence(float(view.jump_strike))
    impact = measured.get("impact_100ms", {})
    event["transfer_impact"] = impact
    if not impact.get("bounded"):
      event["transfer_rejected"] = "impact"
      return None
    out = court.duel_leg_trace_path
    np.savez_compressed(
      out.with_suffix(".shadow.npz"),
      samples=np.asarray(view.recovery.rows),
      columns=prior.COLUMNS,
    )
    chosen = (nominal, feedback, delay, wait, point, flight, prediction)
    return chosen
  finally:
    event["transfer_wall_s"] = perf_counter() - start
    view.close()


def close_legal(verdict, observed):
  vel = verdict["release_v"]
  return bool(
    verdict["airborne"]
    and verdict["cleared"]
    and not verdict.get("fault")
    and verdict.get("first_floor_xy")
    and verdict["in_landing_or_opponent_contact"]
    and vel is not None
    and vel[2] < 0
    and observed["hit"]["airborne"]
    and observed["first_fall_s"] is None
  )


def quiet_handoff_type(base):
  @dataclass(frozen=True)
  class QuietHandoff(base):
    quiet_s: float = 0.0

  return QuietHandoff


def choose_feedback(prior, search, view, data, side, reset, rows, candidates):
  make = quiet_handoff_type(prior.Handoff)
  # First configurations engage regular stand torque without hard joint stops.
  routes = (
    make(0.0, 0.020, 0.09, 0.52),
    make(0.060, 0.020, 0.12, 0.49),
    make(0.115, 0.025, 0.11, 0.44),
    make(0.0, 0.040, 0.14, 0.57),
    make(0.080, 0.030, 0.14, 0.0),
    make(0.0, 0.012, 0.09, 0.68),
  )
  for score, controls in sorted(candidates, key=lambda item: item[0], reverse=True)[:2]:
    for profile in routes:
      reset()
      view.profile = profile
      verdict = search.native_shadow(view, data, side, controls)
      observed = view.recovery.evidence(float(view.jump_strike))
      verdict["accepted"] = bool(
        verdict["accepted"]
        and close_legal(verdict, observed)
        and observed["longest_stable_s"] >= 0.12
        and observed.get("impact_100ms", {}).get("bounded")
      )
      rows.append(
        dict(
          handoff=asdict(profile),
          prior_stable_s=score,
          result=verdict,
          measured=observed,
        )
      )
      print(
        "load_handoff",
        verdict["accepted"],
        round(observed["longest_stable_s"], 4),
        asdict(profile),
        observed.get("impact_100ms"),
        flush=True,
      )
      if verdict["accepted"]:
        return controls, (verdict, profile)
  return None


def attach_quiet_gait(court_type):
  original = court_type.drive

  def drive(court, data, ctrl):
    recovery = court.recovery
    quiet = getattr(recovery.profile, "quiet_s", 0.0) if recovery is not None else 0.0
    if (
      not quiet
      or data is not court.recovery_data
      or recovery.touchdown is None
      or data.time >= recovery.touchdown["time"] + quiet
    ):
      return original(court, data, ctrl)
    walk = recovery.walk
    native_apply = walk.apply

    def quiet_stance(sample, command, target, **kwargs):
      return native_apply(sample, np.zeros(3), target, **kwargs)

    walk.apply = quiet_stance
    try:
      return original(court, data, ctrl)
    finally:
      del walk.apply

  court_type.drive = drive


def commit(planner, env, side, event, candidate):
  court = planner.court
  cmd_sequence, feedback, delay, wait, point, flight, shadow = candidate
  turn = len(env.strokes)
  event["accepted"] = True
  event["initial_rejection"] = event.pop("rejected")
  event["shadow"] = shadow
  trial = dict(
    side=SIDES[side],
    previous_racket_contacts=turn,
    mode="live_air_transfer",
    selected_tactical_family=planner.intent.family,
    decision_s=env.data.time - env.start,
    predicted_time_to_contact_s=flight,
    predicted_point=point.tolist(),
    opponent_control_steps=0,
    opponent_contacts_during_jump=0,
    opponent_start_xy=env.data.xpos[court.pelves[1 - side], :2].tolist(),
    motor="fast",
    execution="approach",
  )
  court.attempts.append(trial)

  def live_step(cmd):
    env.step(cmd)
    return not env.reason and env.judge.receiver.item() == side

  for _ in range(delay):
    cmd = court.ready.copy()
    court.drive(env.data, cmd)
    if not live_step(cmd):
      return True
  if not native_air_option._plant(court, env.data, side, point, wait, live_step):
    court.release()
    return True
  court.profile = feedback
  trial.update(execution="fast_motor", jump_start_s=env.data.time - env.start)
  court.jump_controls = cmd_sequence
  court.jump_strike = env.data.time
  court.jump_end = env.data.time + 1.35
  striker = court.jump_planners[side]
  while not env.reason:
    if len(env.strokes) == turn:
      if env.data.time >= court.jump_strike + 0.87:
        break
    elif env.data.sensordata[striker.touch] <= 0:
      break
    cmd = court.ready.copy()
    court.drive(env.data, cmd)
    env.step(cmd)
  if len(env.strokes) > turn and env.strokes[-1]["side"] == SIDES[side]:
    env.strokes[-1].update(
      intent=asdict(replace(planner.intent, family="smash")),
      player=planner.profiles[side].name,
      observation=planner.observation,
      jump_selection_mode="live_air_transfer",
    )
  return True


def attach_late_recovery_audit(prior):
  original = prior.finish_recovery

  def finish(match, recovery):
    measures = original(match, recovery)
    movement = measures["return_to_base"]
    if movement is None or movement["start_s"] <= measures["point_end_s"] + PHYSICS_DT:
      return measures

    # A step is measured only after the existing force/stability gate. Keep the
    # same scored match and observe 850 ms from the first valid movement cue.
    from supermimic.badminton.leg_measurement import intervals

    court, data = match.court, match.data
    walk = recovery.walk
    start = match.start + movement["start_s"]
    end = start + 0.85
    while data.time < end - 1e-9:
      ctrl = court.ready.copy()
      court.drive(data, ctrl)
      data.ctrl[:] = ctrl
      mujoco.mj_step(court.model, data)
      match.record_pose()
    recovery.observe(court, data)
    rows = np.asarray(recovery.rows)
    idx = int(np.searchsorted(rows[:, 0], start - 1e-9))
    start_xy = rows[idx, 1:3]
    delta = data.xpos[walk.pelvis, :2] - start_xy
    direction = np.asarray(movement["goal_xy"]) - start_xy
    steps = []
    for i, foot in enumerate(("left", "right")):
      for a, b in intervals(rows[:, 5 + i] < 1.0):
        if not a or b == len(rows) or a < idx or rows[b, 0] - rows[a, 0] < 0.05:
          continue
        if rows[a:b, 7 + i].max() <= 0.01:
          continue
        col = 27 + 2 * i
        swing_delta = rows[b, col : col + 2] - rows[a - 1, col : col + 2]
        if np.linalg.norm(swing_delta) >= 0.02:
          steps.append(
            dict(
              foot=foot,
              toe_off_s=rows[a, 0] - match.start,
              loaded_s=rows[b, 0] - match.start,
              displacement_xy_m=swing_delta.tolist(),
            )
          )
    movement.update(
      displacement_xy_m=delta.tolist(),
      completed_steps=steps,
      progress_m=float(delta @ direction / np.linalg.norm(direction)),
    )
    measures.update(recovery.evidence(match.start))
    measures.update(
      physics_end_s=float(data.time - match.start),
      final_pelvis_m=float(data.xpos[walk.pelvis, 2]),
      final_pelvis_up=float(data.xmat[walk.pelvis, 8]),
    )
    np.savez_compressed(
      court.duel_leg_trace_path.with_suffix(".recovery.npz"),
      samples=rows,
      columns=prior.COLUMNS,
      point_start=match.start,
      point_end=match.start + measures["point_end_s"],
    )
    return measures

  prior.finish_recovery = finish


def install(prior, mode, cache, requested_rounds, paired):
  measurements = []
  native_plan = native_air_option.plan_mobile_fast
  old_option = native_air_option.AirOption
  old_judge = native_air_option._shadow_result
  prior.Recovery = impact_class(prior.Recovery)
  if mode == "transfer":
    attach_quiet_gait(prior.TrialCourt)
    attach_late_recovery_audit(prior)

  def one_plan(motor, data, rng, rounds, reuse):
    pool = motor.pool
    timing = ExactRolloutReuse(pool, reuse)
    wall, cpu = perf_counter(), process_time()
    motor.pool = timing
    try:
      controls, result = native_plan(motor, data, rng, rounds)
      return (
        controls,
        result,
        dict(
          rounds=rounds,
          reuse=reuse,
          wall_s=perf_counter() - wall,
          cpu_s=process_time() - cpu,
          calls=timing.calls,
          physics_candidates=result["physics_candidates"],
        ),
      )
    finally:
      motor.pool = pool

  def plan(motor, data, rng, rounds):
    effective = rounds if requested_rounds is None else requested_rounds
    if not paired:
      controls, result, metrics = one_plan(motor, data, rng, effective, cache)
      measurements.append(metrics)
      return controls, result

    reference_order = len(measurements) % 2 == 0
    candidates = {}
    for reuse in (False, True) if reference_order else (True, False):
      clone = deepcopy(rng)
      controls, result, metrics = one_plan(motor, data, clone, effective, reuse)
      candidates[reuse] = (controls, result, metrics, clone.bit_generator.state)
    exact = bool(
      np.array_equal(candidates[False][0], candidates[True][0])
      and candidates[False][1] == candidates[True][1]
      and candidates[False][3] == candidates[True][3]
    )
    measurements.append(
      dict(
        paired_same_state=True,
        exact_output=exact,
        reference_first=reference_order,
        reference=candidates[False][2],
        cached=candidates[True][2],
      )
    )
    if not exact:
      raise RuntimeError("Same-state rollout reuse diverged from original plan")
    controls, result, _, state = candidates[False]
    rng.bit_generator.state = state
    return controls, result

  native_air_option.plan_mobile_fast = plan
  prior.plan_mobile_fast = plan

  class Option(old_option):
    def play(self, planner, env, side, previous):
      opening = len(self.events)
      measurements.clear()
      jump = planner.court.jump_planners[side].jump
      decision_load = prior.Soles(jump).load(env.model, env.data).tolist()
      decision_v = env.data.qvel[env.bv : env.bv + 3].tolist()
      decision_up = float(env.data.xmat[jump.pelvis, 8])
      applied = super().play(planner, env, side, previous)
      if len(self.events) == opening:
        return applied
      event = self.events[-1]
      event.update(
        decision_foot_load_n=decision_load,
        decision_shuttle_velocity_mps=decision_v,
        decision_pelvis_up=decision_up,
      )
      event["motor_wall_pairs"] = measurements.copy()
      if applied or mode != "transfer":
        return applied
      search = prior.LandingSearch("wrist")
      # The unwrapped native adjudicator is needed for these full alternate
      # auditions. The existing original mode remains exactly as registered.
      search.native_shadow = native_shadow
      search.seed = self.seed
      search.main = planner.court
      candidate = shadow_cycle(prior, search, planner, env, side, event)
      event["motor_wall_pairs"] = measurements.copy()
      if candidate is None:
        return False
      return commit(planner, env, side, event, candidate)

  # The installed prior judge is bound to a LandingSearch whose original is
  # the stock shadow adjudicator used before this process-local adapter.
  native_shadow = old_judge.__self__.original
  native_air_option.AirOption = Option
