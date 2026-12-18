"""Measure floating-base G1 takeoff, airborne racket contact, crossing and landing."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from supermimic.badminton.cooperative import CooperativeCourt
from supermimic.badminton.jump_smash import JumpSmashPlanner
from supermimic.badminton.recording import write_video
from supermimic.badminton.scene import HALF_LENGTH, HALF_WIDTH, NET_HEIGHT, SIDES


def trial(court, planner, seed, iterations, record=False, *, feed_translation=None):
  m, jump = court.model, planner.jump
  data = court.new_data()
  mujoco.mj_step(m, data, nstep=1000)
  dt = m.opt.timestep
  base_height = data.xpos[jump.pelvis, 2]
  bq, bv = planner.bq, planner.bv
  feed_rng = np.random.default_rng(seed)
  position = np.array([0.65, 0.34, 2.18])
  velocity = np.array([-6.2, 0.07, 3.0])
  if seed:
    position += feed_rng.uniform(-1, 1, 3) * [0.045, 0.05, 0.04]
    velocity += feed_rng.uniform(-1, 1, 3) * [0.12, 0.08, 0.10]
  position *= planner.frame
  if feed_translation is not None:
    position += feed_translation
  velocity *= planner.frame
  data.qpos[bq : bq + 3] = position
  mujoco.mju_quatZ2Vec(data.qpos[bq + 3 : bq + 7], -velocity / np.linalg.norm(velocity))
  data.qvel[bv : bv + 6] = np.r_[velocity, [0, 0, 0]]
  mujoco.mj_forward(m, data)
  controls, planning = planner.plan(data, np.random.default_rng(108 + seed), iterations)
  sensors = [m.sensor(s + "_contact").adr[0] for s in ("any", "net", "floor")]
  rubber = m.geom("shuttle/cork").id
  result = dict(
    seed=seed,
    side=SIDES[planner.side],
    hand=court.hands[planner.side],
    initial_ball=dict(position=position.tolist(), velocity=velocity.tolist()),
    planning=planning,
  )
  start = None
  air_intervals = []
  longest_clearance = 0.0
  peak_height = base_height
  was_touching = False
  frames = []
  recovered_upright = []
  upright = []
  charge = False
  # Score the actual dynamics independently of the candidate search objective.
  for i in range(round(2.7 / dt)):
    t = i * dt
    data.ctrl[:] = (
      controls[i] if i < len(controls) else jump.apply(data, court.ready, t)
    )
    previous = data.qpos[bq : bq + 3].copy()
    v_before = data.qvel[bv : bv + 3].copy()
    mujoco.mj_step(m, data)
    p = data.qpos[bq : bq + 3]
    feet = jump.feet_on_floor(data)
    soles = jump.sole_clearance(data)
    on_air = not feet.any()
    if on_air and start is None:
      start = t
    if not on_air and start is not None:
      air_intervals.append((start, t))
      start = None
    longest_clearance = max(longest_clearance, float(soles.min()))
    peak_height = max(peak_height, data.xpos[jump.pelvis, 2])
    tilt = float(np.rad2deg(np.arccos(np.clip(data.xmat[jump.pelvis, 8], -1, 1))))
    upright.append(float(data.xpos[jump.pelvis, 2] > 0.46 and tilt < 63))
    if t > 1.4:
      recovered_upright.append(tilt)
    touching = data.sensordata[planner.touch] > 0
    any_hit, net, floor = data.sensordata[sensors] > 0
    if touching and not was_touching and "contact" not in result:
      result["contact"] = dict(
        time=t,
        position=p.tolist(),
        left_right_foot_contacts=feet.tolist(),
        sole_clearance=soles.tolist(),
        incoming=v_before.tolist(),
      )
    if was_touching and not touching and "outgoing" not in result:
      result["outgoing"] = data.qvel[bv : bv + 3].tolist()
    if (
      "contact" in result
      and "crossing" not in result
      and previous[0] * planner.frame[0] < 0 <= p[0] * planner.frame[0]
    ):
      alpha = -previous[0] / (p[0] - previous[0])
      crossing = previous + alpha * (p - previous)
      result["crossing"] = dict(
        time=t + alpha * dt,
        position=crossing.tolist(),
        cork_bottom_above_tape_m=float(
          crossing[2] - m.geom_size[rubber, 0] - NET_HEIGHT
        ),
      )
    if net:
      result.setdefault("net_contact", t)
    if floor:
      if "first_floor_contact" not in result:
        result["first_floor_contact"] = dict(
          time=t,
          position=p.tolist(),
          in_opponent_singles=bool(
            0 < p[0] * planner.frame[0] <= HALF_LENGTH and abs(p[1]) <= HALF_WIDTH
          ),
        )
    if any_hit and not touching and not net and not floor and not charge:
      charge = True
      result["non_racket_contact"] = dict(
        time=t,
        geoms=[
          m.geom(int(b if a == rubber else a)).name
          for a, b in data.contact.geom
          if rubber in (a, b)
        ],
      )
    if record and i % 40 == 0:
      frames.append(
        (data.qpos.copy(), int("contact" in result), int("crossing" in result))
      )
    was_touching = touching
  result["airborne_intervals_s"] = [
    list(x) for x in air_intervals if x[1] - x[0] > 0.02
  ]
  result["max_bilateral_sole_clearance_m"] = longest_clearance
  result["max_pelvis_rise_from_stance_m"] = float(peak_height - base_height)
  result["landing"] = dict(
    final_foot_contacts=jump.feet_on_floor(data).tolist(),
    final_pelvis_height_m=float(data.xpos[jump.pelvis, 2]),
    max_lean_after_1_4s_deg=max(recovered_upright),
    upright_for_full_trial=bool(all(upright)),
  )
  contact = result.get("contact", {})
  landing = result["landing"]
  result["valid_airborne_downward_return"] = bool(
    contact
    and min(contact["sole_clearance"]) > 0.01
    and not any(contact["left_right_foot_contacts"])
    and result.get("outgoing", [0, 0, 1])[2] < 0
    and result.get("crossing", {}).get("cork_bottom_above_tape_m", -1) > 0
    and "net_contact" not in result
    and "non_racket_contact" not in result
    and result.get("first_floor_contact", {}).get("in_opponent_singles", False)
    and all(landing["final_foot_contacts"])
    and landing["upright_for_full_trial"]
    and landing["max_lean_after_1_4s_deg"] < 12
  )
  return result, frames


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
  parser.add_argument("--sides", choices=SIDES, nargs="+", default=list(SIDES))
  parser.add_argument("--iterations", type=int, default=6)
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument("--report", type=Path, required=True)
  parser.add_argument(
    "--video",
    type=Path,
    help="Render the first trial with a valid airborne downward return.",
  )
  args = parser.parse_args()
  if args.iterations < 1:
    parser.error("--iterations must be positive")
  court = CooperativeCourt(hands=("left", "right"))
  records = []
  written = False
  for side in args.sides:
    planner = JumpSmashPlanner(court, SIDES.index(side), args.workers)
    try:
      for seed in args.seeds:
        rec, frames = trial(
          court, planner, seed, args.iterations, bool(args.video and not written)
        )
        records.append(rec)
        if args.video and not written and rec["valid_airborne_downward_return"]:
          write_video(court, frames, args.video)
          written = True
        print(side, seed, rec["valid_airborne_downward_return"], flush=True)
    finally:
      planner.close()
  report = dict(
    course="Single observed high feed, one physical smash attempt per trial. Initial robot stance settles for 0.5s. Only the initial feed sets shuttle state.",
    calibration="The seven arm residual priors and the jump were calibrated on the near-side nominal feed (seed 0). Other feeds use seeded offsets and fresh online rollouts.",
    frames_per_second=1 / court.model.opt.timestep,
    success_count=sum(r["valid_airborne_downward_return"] for r in records),
    trials=records,
  )
  args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
