"""Optional live-ball jump branch of the two-player mobile match."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np

from .athletes import PlayerStyle
from .curved_net import curved_model, net_top
from .footwork import KD, KP, WEIGHTS
from .fullcourt import FullCourt, MobileMatch, MovingStrokePlanner
from .jump_smash import JumpSmashPlanner, ease
from .match import play_match
from .scene import HALF_WIDTH, PHYSICS_DT, SIDES
from .stroke_model import StrokeModel


class JumpMobileMatch(MobileMatch):
  def step(self, ctrl):
    court = self.court
    jump_side = court.jump_side
    if jump_side is not None:
      control = ctrl.copy()
      court.overlay(self.data, control)
      ctrl = control
    n = len(self.strokes)
    super().step(ctrl)
    if jump_side is None:
      return
    trial = court.attempts[-1]
    jump = court.jump_planners[jump_side].jump
    feet = jump.feet_on_floor(self.data)
    soles = jump.sole_clearance(self.data)
    t = self.data.time - self.start
    trial["opponent_control_steps"] += 1
    trial["opponent_displacement_during_jump_m"] = float(
      np.linalg.norm(
        self.data.xpos[court.pelves[1 - jump_side], :2] - trial["opponent_start_xy"]
      )
    )
    if self.steps % 100 == 0:
      trial.setdefault("body_samples", []).append(
        [
          float(t),
          float(self.data.xpos[jump.pelvis, 2]),
          float(self.data.xmat[jump.pelvis, 8]),
          *feet.tolist(),
        ]
      )
    if not feet.any() and soles.min() > 0.01:
      trial.setdefault("first_airborne_s", t)
      trial["last_airborne_s"] = t
      trial["max_sole_clearance_m"] = max(
        trial.get("max_sole_clearance_m", 0.0), float(soles.min())
      )
    if (
      "first_airborne_s" in trial
      and feet.any()
      and "landing_s" not in trial
      and t - trial["first_airborne_s"] > 0.04
    ):
      trial["landing_s"] = t
    if "first_airborne_s" in trial:
      q = self.root[jump_side]
      v = court.walkers[jump_side].angular - 3
      stable = (
        feet.all()
        and self.data.qpos[q + 2] > 0.55
        and self.data.xmat[jump.pelvis, 8] > 0.90
        and abs(self.data.qvel[v + 2]) < 0.45
      )
      trial["stable_bilateral_support_s"] = (
        (trial.get("stable_bilateral_support_s", 0.0) + PHYSICS_DT) if stable else 0.0
      )
      if trial["stable_bilateral_support_s"] >= 0.12:
        trial.setdefault("first_stable_landing_s", float(t))
    if n != len(self.strokes):
      stroke = self.strokes[-1]
      if stroke["side"] == SIDES[jump_side] and (
        trial.get("motor") != "fast" or court.jump_strike is not None
      ):
        stroke["jump_attempt"] = len(court.attempts)
        stroke["bilateral_sole_clearance_m"] = soles.tolist()
        trial["contact_s"] = t
        trial["contact_was_airborne"] = bool(not feet.any() and soles.min() > 0.01)
        trial["contact_index"] = n
        if trial.get("motor") == "fast":
          stroke["jump_motor"] = "fast"
      elif stroke["side"] == SIDES[1 - jump_side]:
        trial["opponent_contacts_during_jump"] += 1
    if court.jump_end is not None and self.data.time >= court.jump_end:
      trial["upright_at_gait_handover"] = bool(
        self.data.xmat[jump.pelvis, 8] > 0.93 and self.data.xpos[jump.pelvis, 2] > 0.62
      )
      trial["standing_after_transition"] = bool(
        feet.all() and self.data.xmat[jump.pelvis, 8] > 0.93
      )
      court.release()

  def motion_report(self):
    result = super().motion_report()
    for a in self.court.attempts:
      idx = a.get("contact_index")
      if idx is not None:
        stroke = self.strokes[idx]
        a["outgoing_velocity"] = stroke.get("outgoing_velocity")
        if a.get("motor") == "fast" and a["outgoing_velocity"] is not None:
          velocity = np.asarray(a["outgoing_velocity"])
          a["release_speed_mps"] = float(np.linalg.norm(velocity))
          a["opponent_next_racket_contact"] = idx + 1 < len(self.strokes)
          a["floor_in_opposing_singles"] = stroke.get(
            "landed_in_opposing_singles_court"
          )
          a["downward_angle_deg"] = float(
            np.rad2deg(np.arctan2(-velocity[2], np.linalg.norm(velocity[:2])))
          )
        if len(self.crossings) > idx:
          a["net_crossing"] = self.crossings[idx]
    result["jump_attempts"] = self.court.attempts
    return result


class JumpFullCourt(FullCourt):
  match_class = JumpMobileMatch

  def __init__(
    self,
    *args,
    jump_mode="opportunity",
    jump_iterations=6,
    jump_factory=JumpSmashPlanner,
    jump_motor="previous",
    jump_workers=6,
    **kwargs,
  ):
    super().__init__(*args, **kwargs)
    self.jump_motor = jump_motor
    if jump_motor == "fast":
      import torch

      from .fast_smash import FAST_DIR, MODEL_DIR, FastSmash
      from .smash_rl import StrikeActor

      actor = StrikeActor().eval()
      actor.load_state_dict(
        torch.load(MODEL_DIR / "smash.pt", map_location="cpu", weights_only=True)[
          "actor"
        ]
      )
      biases = np.load(MODEL_DIR / "robust_actions.npy")

      def jump_factory(court, side):
        return FastSmash(
          court,
          side,
          actor,
          biases,
          workers=jump_workers,
          rounds=0,
          samples=16,
          checkpoint=FAST_DIR / "motor_policy.json",
        )

    self.jump_mode = jump_mode
    self.jump_iterations = jump_iterations
    self.jump_side = None
    self.jump_end = None
    self.attempts = []
    self.jump_planners = [jump_factory(self, i) for i in (0, 1)]

  def engage(self, data, side):
    self.jump_side = side
    self.jump_start = data.time
    self.jump_strike = None
    self.jump_end = None
    self.jump_controls = None
    w = self.walkers[side]
    a = w.actuators
    self.old_gains = self.model.actuator_gainprm[a, 0].copy()
    self.old_damping = -self.model.actuator_biasprm[a, 2].copy()
    self.old_range = self.model.actuator_ctrlrange[a].copy()
    self.high_k = np.r_[np.full(12, 640.0), np.full(3, 245.0)]
    self.high_d = np.r_[np.full(12, 24.0), np.full(3, 10.5)]
    self.model.actuator_gainprm[a, 0] = self.high_k
    self.model.actuator_biasprm[a, 1] = -self.high_k
    self.model.actuator_biasprm[a, 2] = -self.high_d
    j = self.model.actuator_trnid[a, 0]
    self.model.actuator_ctrlrange[a] = (
      self.model.jnt_range[j] + self.model.actuator_forcerange[a] / self.high_k[:, None]
    )
    # The first high-gain target reproduces the current walking torque exactly.
    self.source_ctrl = data.ctrl.copy()
    self.active_arm = self.jump_planners[side].arm.a

  def overlay(self, data, cmd):
    """Overlay the jumping player only; the opponent keeps its normal live control."""
    side = self.jump_side
    if side is None:
      return
    w = self.walkers[side]
    a = w.actuators
    measured = data.qpos[w.q[:15]]
    velocity = data.qvel[w.dq[:15]]
    walk_equivalent = (
      measured
      + (KP * (w.targets - measured) + (self.high_d - KD) * velocity) / self.high_k
    )
    if self.jump_strike is None:
      weight = ease((data.time - self.jump_start) / 0.11)
      cmd[a] = (1 - weight) * walk_equivalent + weight * self.ready[a]
      cmd[self.active_arm] = (1 - weight) * self.source_ctrl[
        self.active_arm
      ] + weight * self.ready[self.active_arm]
      return
    elapsed = data.time - self.jump_strike
    tick = round(elapsed / PHYSICS_DT)
    if tick < 0:
      return
    if tick < len(self.jump_controls):
      jumping = self.jump_controls[tick]
    else:
      jumping = self.jump_planners[side].jump.controls(self.ready, elapsed)
    handover = ease((elapsed - 1.09) / 0.26)
    cmd[a] = (1 - handover) * jumping[a] + handover * walk_equivalent
    cmd[self.active_arm] = (1 - handover) * jumping[self.active_arm] + handover * cmd[
      self.active_arm
    ]

  def drive(self, data, ctrl):
    super().drive(data, ctrl)
    self.overlay(data, ctrl)

  def release(self):
    if self.jump_side is None:
      return
    a = self.walkers[self.jump_side].actuators
    self.model.actuator_gainprm[a, 0] = self.old_gains
    self.model.actuator_biasprm[a, 1] = -self.old_gains
    self.model.actuator_biasprm[a, 2] = -self.old_damping
    self.model.actuator_ctrlrange[a] = self.old_range
    self.jump_side = None
    self.jump_end = None

  def close(self):
    self.release()
    for p in self.jump_planners:
      p.close()


def plan_mobile_fast(motor, data, rng, rounds):
  """Rank native motor rollouts from the actual walking pose before committing."""
  from .fast_smash import RANGES, SEARCH_SCALE
  from .stroke import FULL

  controls, plan = motor.plan(data, rng)
  center = np.array(plan["parameters"])
  actor = center - plan["residual"]
  landing = plan["landing_hip_pitch_roll"]
  split = round(0.38 / motor.dt)
  state, _ = motor.pool.rollout(
    motor.model, motor.work, motor.initial, controls[:split]
  )
  branch = state[0, -1]
  curved = curved_model(motor.model)
  best = -np.inf
  count = 0
  for turn in range(max(1, rounds)):
    actions = [center, actor]
    if rounds:
      spread = SEARCH_SCALE * (1.1 if turn < 2 else 0.62)
      actions.extend(center + rng.normal(size=(22, len(center))) * spread)
    actions = np.clip(actions, *RANGES)
    drives = np.stack(
      [motor.prepare_landing(cmd, *landing) for cmd in motor.commands(actions)]
    )
    states, signals = motor.pool.rollout(
      motor.model, motor.work, branch, drives[:, split:]
    )
    scores = motor.score(states, signals)
    count += len(actions)
    for i, signal in enumerate(signals):
      hits = np.flatnonzero(signal[:, motor.touch] > 0)
      if not len(hits):
        continue
      released = np.flatnonzero(signal[hits[0] :, motor.touch] <= 0)
      if not len(released):
        continue
      release = hits[0] + released[0]
      trajectory = states[i, :, 1 + motor.bq : 4 + motor.bq]
      velocity_start = 1 + motor.model.nq + motor.bv
      velocity = states[i, release, velocity_start : velocity_start + 3]
      speed = np.linalg.norm(velocity)
      down = np.rad2deg(np.arctan2(-velocity[2], np.linalg.norm(velocity[:2])))
      across = np.flatnonzero(trajectory[release:, 0] * motor.frame[0] > 0)
      clearance = None
      clean = False
      if across.size:
        k = release + across[0]
        a, b = trajectory[k - 1 : k + 1]
        hit_net = a + (b - a) * (-a[0] / (b[0] - a[0]))
        clearance = hit_net[2] - motor.cork_radius - net_top(hit_net[1], curved)
        clean = bool(
          abs(hit_net[1]) < HALF_WIDTH
          and clearance > 0.0
          and not signal[
            release : k + 1, [motor.any_touch, motor.floor, motor.net]
          ].any()
        )
      work = motor.work[0]
      mujoco.mj_setState(motor.model, work, states[i, hits[0]], FULL)
      mujoco.mj_fwdPosition(motor.model, work)
      airborne = (
        not motor.jump.feet_on_floor(work).any()
        and motor.jump.sole_clearance(work).min() > 0.01
      )
      accept = bool(
        clean and airborne and down > 0 and velocity[0] * motor.frame[0] > 0
      )
      # First approach a physically reachable down-angle from this hit height.
      # An aggressive near-net angle from the static training feed fails further back.
      forward_speed = velocity[0] * motor.frame[0]
      eta = np.expm1(0.19 * abs(trajectory[release, 0])) / (
        0.19 * max(forward_speed, 1.0)
      )
      target_vz = (
        net_top(0, curved) + 0.08 - trajectory[release, 2] + 4.905 * eta * eta
      ) / eta
      error = (
        3.0 * abs(velocity[2] - np.clip(target_vz, -4.0, -0.3))
        + 0.65 * abs(forward_speed - 20)
        + 0.9 * abs(velocity[1])
      )
      score = 55 / (1 + 0.06 * error) + 5 * airborne + 3 * clean
      if accept:
        score += 100 + speed + min(18.0, down) * 0.55
      scores[i] = score
      if score > best:
        best = score
        controls = drives[i].copy()
        plan.update(
          accept_jump=accept,
          parameters=actions[i].tolist(),
          residual=(actions[i] - actor).tolist(),
          projected_release_mps=velocity.tolist(),
          projected_airborne=bool(airborne),
          projected_clearance_m=clearance,
        )
    center = actions[scores.argmax()].copy()
  plan["controller"] = "fast_smash_with_mobile_contact_search"
  plan["physics_candidates"] = count
  plan.setdefault("accept_jump", False)
  return controls, plan


class JumpMovingPlanner(MovingStrokePlanner):
  def opportunity(self, data, side):
    """Choose a future descending, reachable high contact from current ball state."""
    jump = self.court.jump_planners[side]
    free = self.free
    free.qpos[:] = data.qpos[self.bq : self.bq + 7]
    free.qvel[:] = data.qvel[self.bv : self.bv + 6]
    mujoco.mj_forward(self.shuttle, free)
    aim = data.xpos[self.court.pelves[side], :2] + jump.frame[:2] * [0.24, 0.35]
    choices = []
    for step in range(170):
      t = step * 0.01
      p = free.qpos[:3].copy()
      if p[2] < 0.3:
        break
      gap = np.linalg.norm(p[:2] - aim)
      if (
        0.77 <= t
        and 1.62 <= p[2] <= 2.03
        and free.qvel[2] < -0.4
        and p[0] * jump.frame[0] < -0.45
        and gap < 0.78 + 0.45 * max(t - 0.85, 0)
      ):
        target_height = 1.92 if self.court.jump_motor == "fast" else 1.84
        score = gap + 0.82 * abs(p[2] - target_height)
        choices.append((score, t, p))
      mujoco.mj_step(self.shuttle, free, nstep=20)
    return min(choices, key=lambda x: x[0]) if choices else None

  def play_jump_turn(self, env, side, previous, rng):
    court = self.court
    if not previous or court.jump_side is not None:
      return False
    if court.jump_motor == "fast" and previous["side"] != SIDES[1 - side]:
      return False
    if court.jump_mode == "policy" and (
      not self.intent or self.intent.family != "smash"
    ):
      return False
    choice = self.opportunity(env.data, side)
    if choice is None:
      return False
    _, flight, point = choice
    jp = court.jump_planners[side]
    trial = dict(
      side=SIDES[side],
      previous_racket_contacts=len(env.strokes),
      mode=court.jump_mode,
      selected_tactical_family=self.intent.family if self.intent else None,
      decision_s=env.data.time - env.start,
      predicted_time_to_contact_s=flight,
      predicted_point=point.tolist(),
      opponent_control_steps=0,
      opponent_contacts_during_jump=0,
      opponent_start_xy=env.data.xpos[court.pelves[1 - side], :2].tolist(),
    )
    fast = court.jump_motor == "fast"
    start_distance = env.distance[side] if fast else None
    if fast:
      trial.update(
        motor="fast",
        execution="approach",
        previous_contact_side=previous["side"],
        previous_contact_time_s=previous["time"],
        approach_start_xy=env.data.xpos[court.pelves[side], :2].tolist(),
      )
    court.attempts.append(trial)
    court.goals[side] = point[:2] - jp.frame[:2] * [0.24, 0.35]
    if fast:
      trial["approach_goal_xy"] = court.goals[side].tolist()
    self.arms[side].hint = env.data.qpos[self.arms[side].q].copy()
    wait = max(0.0, flight - jp.horizon - 0.12)
    env.prepare(court.ready, round(wait / PHYSICS_DT))
    if env.reason or env.judge.receiver.item() != side:
      return True
    if fast:
      end = env.data.xpos[court.pelves[side], :2].copy()
      trial["approach_end_xy"] = end.tolist()
      trial["approach_path_m"] = float(env.distance[side] - start_distance)
      trial["approach_duration_s"] = float(
        env.data.time - env.start - trial["decision_s"]
      )
      trial["execution"] = "preparation"
      trial["approach_displacement_m"] = float(
        np.linalg.norm(end - trial["approach_start_xy"])
      )
    court.engage(env.data, side)
    court.goals[side] = env.data.xpos[court.pelves[side], :2].copy()
    env.prepare(court.ready, round(0.12 / PHYSICS_DT))
    if env.reason or env.judge.receiver.item() != side:
      court.release()
      return True
    if fast:
      commands, plan = plan_mobile_fast(jp, env.data, rng, court.jump_iterations)
    else:
      commands, plan = jp.plan(
        env.data, rng, court.jump_iterations, verify_stance_recovery=False
      )
    trial["planning"] = plan
    if not plan.get("accept_jump", True):
      trial["ground_fallback"] = True
      if fast:
        trial["execution"] = "ground_fallback"
      court.release()
      self.select_interception(env.data, side)
      return False
    if fast:
      trial["execution"] = "fast_motor"
    court.jump_controls = commands
    court.jump_strike = env.data.time
    court.jump_end = env.data.time + 1.35
    trial["jump_start_s"] = env.data.time - env.start
    n = len(env.strokes)
    # Hand the rally back to the receiver immediately on impact. The hitter's
    # motor overlay continues concurrently through the first landing.
    while (
      not env.reason
      and len(env.strokes) == n
      and env.data.time < court.jump_strike + 0.87
    ):
      command = court.ready.copy()
      court.drive(env.data, command)
      env.step(command)
    if len(env.strokes) > n:
      while not env.reason and env.data.sensordata[jp.touch] > 0:
        command = court.ready.copy()
        court.drive(env.data, command)
        env.step(command)
      stroke = env.strokes[-1]
      if self.intent:
        stroke["intent"] = asdict(replace(self.intent, family="smash"))
        stroke["jump_selection_mode"] = court.jump_mode
        stroke["player"] = self.profiles[side].name
        stroke["observation"] = self.observation
      # Keep obeying the ball after a missed opportunity via the normal planner.
    return True


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--seed", type=int, default=8201)
  p.add_argument("--seconds", type=float, default=8)
  p.add_argument("--mode", choices=("policy", "opportunity"), default="opportunity")
  p.add_argument("--jump-motor", choices=("previous", "fast"), default="previous")
  p.add_argument("--workers", type=int, default=6)
  p.add_argument("--jump-iterations", type=int, default=6)
  p.add_argument("--reach", type=float, default=0.4)
  p.add_argument(
    "--serve",
    default="standard",
    choices=("standard", "rear-left", "rear-right", "front-left", "front-right"),
  )
  p.add_argument("--profiles", type=Path, default=WEIGHTS.parent / "athletes_expanded")
  p.add_argument(
    "--stroke-model", type=Path, default=WEIGHTS.parent / "g1_cooperative_stroke.npz"
  )
  p.add_argument("--report", type=Path, required=True)
  p.add_argument("--video", type=Path)
  a = p.parse_args()
  court = JumpFullCourt(
    jump_mode=a.mode,
    jump_iterations=a.jump_iterations,
    serve=a.serve,
    jump_motor=a.jump_motor,
    jump_workers=a.workers,
  )
  profiles = [
    PlayerStyle.load(a.profiles / (n + ".json")) for n in ("lin_dan", "lee_chong_wei")
  ]
  try:
    with JumpMovingPlanner(
      court,
      a.workers,
      StrokeModel.load(a.stroke_model),
      profiles,
      reach=a.reach or None,
    ) as pl:
      r = play_match(court, pl, a.seed, a.seconds, record=bool(a.video))
    r["jump_mode"] = a.mode
    r["jump_motor"] = a.jump_motor
    if a.jump_motor == "fast":
      r["jump_search_iterations"] = a.jump_iterations
    r["profile_directory"] = str(a.profiles)
    r["stroke_model"] = str(a.stroke_model)
    r["cooperative_lead_limit_m"] = a.reach or None
    r["serve_curriculum"] = a.serve
    if a.video:
      from .recording import write_video

      write_video(court, r.pop("frames"), a.video, profiles, r["strokes"])
    a.report.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(
      "hits",
      r["hits"],
      "returns",
      r["returns"],
      "jump attempts",
      r["jump_attempts"],
      flush=True,
    )
  finally:
    court.close()


if __name__ == "__main__":
  main()
