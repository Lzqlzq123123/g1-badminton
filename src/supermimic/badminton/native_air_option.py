"""Optional native single-point jump audition using only the current match state."""

from copy import deepcopy
from dataclasses import asdict, replace

import mujoco
import numpy as np

from .fullcourt_jump import plan_mobile_fast
from .scene import HALF_LENGTH, HALF_WIDTH, PHYSICS_DT, SIDES


def _copy_court(source, view, origin):
  """Copy walker memory and live physics into an independent court and actuator model."""
  for key in (
    "goals",
    "commands",
    "height",
    "speed_limits",
    "next_command",
    "arrival_time",
    "active_receiver",
    "heading",
    "turn_live",
    "turning",
    "fast_approach",
  ):
    setattr(view, key, deepcopy(getattr(source, key)))
  # The heading policy reads only the current intercept, handedness and racket offset.
  view.planner = source.planner
  for original, cloned in zip(source.walkers, view.walkers, strict=True):
    cloned.restore(original.snapshot())
    cloned.stride_input = getattr(original, "stride_input", None)
    cloned.running_gait = getattr(original, "running_gait", None)
  data = mujoco.MjData(view.model)
  mujoco.mj_copyData(data, view.model, origin)
  return data


def _plant(court, data, side, point, wait, step):
  """The preview and accepted live action use the same steps and feedback."""
  motor = court.jump_planners[side]
  court.goals[side] = point[:2] - motor.frame[:2] * [0.24, 0.35]
  for phase, ticks in enumerate((wait, round(0.12 / PHYSICS_DT))):
    if phase:
      court.engage(data, side)
      court.goals[side] = data.xpos[court.pelves[side], :2]
    for _ in range(ticks):
      cmd = court.ready.copy()
      court.drive(data, cmd)
      if not step(cmd):
        return False
  return True


def _shadow_result(view, data, side, controls):
  """Verify contact, crossing, in-court arrival and balanced feet after the swing."""
  from .curved_net import curved_model, net_top

  motor = view.jump_planners[side]
  sign = 1 - 2 * side
  view.jump_controls = controls
  view.jump_strike = data.time
  view.jump_end = data.time + 1.35
  start = data.time
  other = view.model.sensor(SIDES[1 - side] + "_contact").adr[0]
  feet = motor.jump
  was_contact = False
  previous = data.qpos[motor.bq : motor.bq + 3].copy()
  report = dict(
    physical_contact=False,
    airborne=False,
    release_v=None,
    cleared=False,
    in_landing_or_opponent_contact=False,
    recovered=False,
    longest_stable_bilateral_s=0.0,
  )
  stable = 0.0
  while data.time - start < 1.9:
    cmd = view.ready.copy()
    view.drive(data, cmd)
    view.overlay(data, cmd)
    data.ctrl[:] = cmd
    mujoco.mj_step(view.model, data)
    hit = data.sensordata[motor.touch] > 0
    if hit and not report["physical_contact"]:
      report.update(
        physical_contact=True,
        airborne=bool(
          not feet.feet_on_floor(data).any() and min(feet.sole_clearance(data)) > 0.01
        ),
      )
    if was_contact and not hit and report["release_v"] is None:
      report["release_v"] = data.qvel[motor.bv : motor.bv + 3].tolist()
    was_contact = hit
    pos = data.qpos[motor.bq : motor.bq + 3]
    if (
      not report["cleared"]
      and report["release_v"] is not None
      and previous[0] * sign <= 0 < pos[0] * sign
    ):
      cross = previous + (pos - previous) * (-previous[0] / (pos[0] - previous[0]))
      report["cleared"] = bool(
        abs(cross[1]) <= HALF_WIDTH
        and cross[2] - motor.cork_radius > net_top(cross[1], curved_model(view.model))
      )
    if not report["in_landing_or_opponent_contact"]:
      if data.sensordata[motor.net] > 0 or (
        data.sensordata[motor.any_touch] > 0
        and data.sensordata[motor.floor] <= 0
        and not hit
        and data.sensordata[other] <= 0
      ):
        report["fault"] = True
      if data.sensordata[motor.floor] > 0:
        report["first_floor_xy"] = pos[:2].tolist()
        report["in_landing_or_opponent_contact"] = bool(
          report["cleared"]
          and 0 < sign * pos[0] <= HALF_LENGTH
          and abs(pos[1]) <= HALF_WIDTH
        )
        if not report["in_landing_or_opponent_contact"]:
          report["fault"] = True
      if report["cleared"] and data.sensordata[other] > 0:
        report["in_landing_or_opponent_contact"] = True
    previous = pos.copy()
    q = feet.pelvis
    ok = (
      data.time - start > 0.90
      and feet.feet_on_floor(data).all()
      and data.xpos[q, 2] > 0.55
      and data.xmat[q, 8] > 0.90
      and abs(data.qvel[view.walkers[side].angular - 1]) < 0.45
    )
    stable = stable + PHYSICS_DT if ok else 0.0
    report["longest_stable_bilateral_s"] = max(
      report["longest_stable_bilateral_s"], stable
    )
    if stable >= 0.12:
      report["recovered"] = True
    if view.jump_side is not None and data.time >= view.jump_end:
      view.release()
  report["final_pelvis_height_m"] = float(data.xpos[feet.pelvis, 2])
  report["final_pelvis_up"] = float(data.xmat[feet.pelvis, 8])
  vel = report["release_v"]
  report["accepted"] = bool(
    report["airborne"]
    and report["recovered"]
    and report["final_pelvis_height_m"] > 0.55
    and report["final_pelvis_up"] > 0.90
    and report["cleared"]
    and report["in_landing_or_opponent_contact"]
    and not report.get("fault")
    and vel is not None
    and vel[2] < 0
    and vel[0] * sign > 0
  )
  return report


class AirOption:
  def __init__(self, workers, seed):
    self.workers = workers
    self.rng = np.random.default_rng(np.random.SeedSequence([seed, 24640]))
    self.events = []
    self.considered = set()

  def play(self, planner, env, side, previous):
    court = planner.court
    if (
      not previous or previous["side"] != SIDES[1 - side] or court.jump_side is not None
    ):
      return False
    turn = len(env.strokes)
    if turn in self.considered:
      return False
    self.considered.add(turn)
    chance = planner.opportunity(env.data, side)
    if chance is None:
      return False
    _, flight, point = chance
    jump = court.jump_planners[side].jump
    feet = jump.feet_on_floor(env.data)
    event = dict(
      side=SIDES[side],
      incoming_stroke=turn,
      original_family=planner.intent.family,
      physical_window_s=float(flight),
      physical_window_xyz=point.tolist(),
      supported_feet=feet.tolist(),
      sole_clearance_m=jump.sole_clearance(env.data).tolist(),
      foot_xy_m=[env.data.geom_xpos[g, :2].mean(0).tolist() for g in jump.feet],
      pelvis_xy=env.data.xpos[jump.pelvis, :2].tolist(),
      accepted=False,
    )
    self.events.append(event)
    if not feet.any() or env.data.xmat[jump.pelvis, 8] < np.cos(np.deg2rad(30)):
      event["rejected"] = "stance"
      return False
    view = type(court)(
      jump_mode="opportunity",
      jump_motor="fast",
      jump_workers=self.workers,
      jump_iterations=court.jump_iterations,
      fast_approach=True,
    )
    try:
      data = _copy_court(court, view, env.data)
      motor = view.jump_planners[side]
      wait = round(max(0.0, flight - motor.horizon - 0.12) / PHYSICS_DT)

      def shadow_step(cmd):
        if view.jump_side is not None:
          view.overlay(data, cmd)
        data.ctrl[:] = cmd
        mujoco.mj_step(view.model, data)
        return (
          data.sensordata[motor.any_touch] <= 0 and data.sensordata[motor.floor] <= 0
        )

      if not _plant(view, data, side, point, wait, shadow_step):
        event["rejected"] = "premature_contact"
        return False
      controls, plan = plan_mobile_fast(motor, data, self.rng, court.jump_iterations)
      event["candidate_search"] = plan
      if not plan["accept_jump"]:
        event["rejected"] = "no_airborne_legal_motor_candidate"
        return False
      # Only alter commands after racket release; use the existing motor's
      # hip/ankle landing perturbations. Each branch starts from the same plant.
      base = mujoco.MjData(view.model)
      mujoco.mj_copyData(base, view.model, data)
      walks = [w.snapshot() for w in view.walkers]
      commands = view.commands.copy()
      next_command = view.next_command
      adjustments = [
        (0, 0),
        (-0.10, 0),
        (0.10, 0),
        (0, -0.08),
        (0, 0.08),
        (-0.085, -0.065),
        (-0.085, 0.065),
        (0.085, -0.065),
        (0.085, 0.065),
      ]
      event["landing_trials"] = []
      for pitch, roll in adjustments:
        view.release()
        mujoco.mj_copyData(data, view.model, base)
        view.commands[:] = commands
        view.next_command = next_command
        for w, state in zip(view.walkers, walks, strict=True):
          w.restore(deepcopy(state))
        view.engage(data, side)
        trial_commands = (
          motor.prepare_landing(controls, pitch, roll) if pitch or roll else controls
        )
        prediction = _shadow_result(view, data, side, trial_commands)
        event["landing_trials"].append(dict(hip_pitch_roll=[pitch, roll], **prediction))
        if prediction["accepted"]:
          controls = trial_commands
          break
        if not (
          prediction["airborne"]
          and prediction["cleared"]
          and prediction["in_landing_or_opponent_contact"]
          and not prediction.get("fault")
        ):
          break
      event["shadow"] = prediction
      if not prediction["accepted"]:
        event["rejected"] = "full_recovery_or_flight_check"
        return False
    finally:
      view.close()
    # All preceding trials used an independent MjModel/MjData and independent RNG.
    event["accepted"] = True
    trial = dict(
      side=SIDES[side],
      previous_racket_contacts=turn,
      mode="live_air_option",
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

    if not _plant(court, env.data, side, point, wait, live_step):
      court.release()
      return True
    trial.update(execution="fast_motor", jump_start_s=env.data.time - env.start)
    court.jump_controls = controls
    court.jump_strike = env.data.time
    court.jump_end = env.data.time + 1.35
    while (
      not env.reason
      and len(env.strokes) == turn
      and env.data.time < court.jump_strike + 0.87
    ):
      cmd = court.ready.copy()
      court.drive(env.data, cmd)
      env.step(cmd)
    if len(env.strokes) > turn:
      while not env.reason and env.data.sensordata[court.jump_planners[side].touch] > 0:
        cmd = court.ready.copy()
        court.drive(env.data, cmd)
        env.step(cmd)
      shot = env.strokes[-1]
      shot.update(
        intent=asdict(replace(planner.intent, family="smash")),
        player=planner.profiles[side].name,
        observation=planner.observation,
        jump_selection_mode="live_air_option",
      )
    return True
