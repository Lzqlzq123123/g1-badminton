"""Train the six-motor G1 jump option by episodic policy search in native MuJoCo."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

from .cooperative import CooperativeCourt
from .jump import JumpPrimitive
from .scene import SIDES
from .stroke import state_of

NAMES = (
  "squat",
  "extension",
  "tuck",
  "hip_coupling",
  "ankle_coupling",
  "extension_duration",
  "extension_hold",
  "tuck_duration",
  "landing_start",
  "stand_duration",
)
BASE = np.array(
  [0.6509, -0.4578, 0.53, -0.6576, -0.2876, 0.0757, 0.019, 0.080, 0.9, 0.31]
)
LOW = np.array([0.46, -0.84, 0.25, -0.88, -0.59, 0.045, 0.008, 0.045, 0.79, 0.20])
HIGH = np.array([1.02, -0.22, 0.85, -0.44, -0.16, 0.111, 0.056, 0.151, 1.15, 0.50])
SCALE = np.array([0.11, 0.086, 0.096, 0.042, 0.036, 0.009, 0.008, 0.018, 0.038, 0.053])
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS


class LearnedLegJump(JumpPrimitive):
  def __init__(self, court, side, parameters):
    super().__init__(court, side)
    p = np.asarray(parameters)
    if p.shape != BASE.shape or np.any(p < LOW) or np.any(p > HIGH):
      raise ValueError("Invalid learned jump parameters")
    squat, extension, tuck, hip, ankle, dt, hold, fold, land, recover = p
    self.duration = land + recover
    self.times = np.array(
      [
        0,
        0.34,
        0.40,
        0.40 + dt,
        0.40 + dt + hold,
        0.40 + dt + hold + fold,
        land,
        self.duration,
      ]
    )
    self.knee_targets = np.array([0, squat, squat, extension, extension, tuck, tuck, 0])
    self.ratios = np.array([hip, 1.0, ankle])

  @classmethod
  def load(cls, court, side, path):
    data = json.loads(Path(path).read_text())
    return cls(court, side, [data["parameters"][k] for k in NAMES])


def start(court, side, seed):
  data = court.new_data()
  rng = np.random.default_rng(seed)
  legs = JumpPrimitive(court, side).legs
  # A held motor command produces each varied stance and weight distribution.
  # Never overwrite a free base or set a velocity impulse.
  bias = np.clip(rng.normal(size=2), -2, 2) * 0.013 if seed else np.zeros(2)
  data.ctrl[legs] += bias[:, None] * [-0.66, 1, -0.28]
  mujoco.mj_step(court.model, data, nstep=1000)
  return state_of(court.model, data)


class JumpRollouts:
  def __init__(self, court, workers):
    self.court = court
    self.model = court.model
    self.dt = self.model.opt.timestep
    self.times = np.arange(round(1.9 / self.dt)) * self.dt
    self.work = [mujoco.MjData(self.model) for _ in range(workers)]
    self.scratch = mujoco.MjData(self.model)
    self.pool = rollout.Rollout(nthread=workers)

  def inspect(self, jump, states, initial):
    m = self.model
    d = self.scratch
    root = m.joint(jump.side + "/floating_base_joint")
    q = 1 + int(root.qposadr[0])
    v = 1 + m.nq + int(root.dofadr[0])
    height = states[:, q + 2]
    tilt_cos = 1 - 2 * (states[:, q + 4] ** 2 + states[:, q + 5] ** 2)
    late = states[:, 0] - initial[0] > 1.35
    recovery_lean = np.rad2deg(np.arccos(np.clip(tilt_cos[late].min(), -1, 1)))
    maximum_rise = float(height.max() - initial[q + 2])
    sample = np.arange(
      round(0.40 / self.dt), round(1.02 / self.dt), round(0.01 / self.dt)
    )
    gaps = []
    air = []
    for index in sample:
      mujoco.mj_setState(m, d, states[index], FULL)
      mujoco.mj_fwdPosition(m, d)
      gap = float(min(jump.sole_clearance(d)))
      gaps.append(gap)
      air.append(gap > 0.01 and not jump.feet_on_floor(d).any())
    gaps = np.array(gaps)
    air = np.array(air)
    nominal = int(np.argmin(abs(self.times[sample] - 0.648)))
    max_gap = float(gaps[air].max()) if air.any() else 0.0
    touch_gap = float(gaps[nominal]) if air[nominal] else 0.0
    duration = float(air.sum() * 0.010)
    contacts = []
    for index in np.arange(
      len(states) - round(0.16 / self.dt), len(states), round(0.01 / self.dt)
    ):
      mujoco.mj_setState(m, d, states[index], FULL)
      mujoco.mj_fwdPosition(m, d)
      contacts.append(jump.feet_on_floor(d).all())
    steady = bool(
      all(contacts)
      and recovery_lean < 9
      and height[late].min() > 0.65
      and np.linalg.norm(states[-1, v : v + 3]) < 0.16
      and tilt_cos.min() > 0.68
    )
    # Pelvis ascent and both soles leaving the ground are both rewarded;
    # raising knees without raising the freely simulated body cannot maximize this score.
    reward = (
      5.2 * maximum_rise
      + 3.4 * max_gap
      + 1.6 * touch_gap
      + 0.65 * duration
      + 0.75 * steady
      - 0.025 * max(0, recovery_lean - 6)
      - 1.2 * (not steady)
    )
    return dict(
      score=float(reward),
      pelvis_rise_m=maximum_rise,
      sole_clearance_m=max_gap,
      contact_window_clearance_m=touch_gap,
      air_s=duration,
      stable_landing=steady,
      max_lean_after_1_35s_deg=float(recovery_lean),
    )

  def evaluate(self, params, side, seed):
    initial = start(self.court, side, seed)
    jumps = [LearnedLegJump(self.court, side, p) for p in params]
    ctrl = np.stack([j.controls(self.court.ready, self.times) for j in jumps])
    states, _ = self.pool.rollout(self.model, self.work, initial, ctrl)
    return [self.inspect(j, s, initial) for j, s in zip(jumps, states, strict=True)]


def fit(args):
  court = CooperativeCourt(hands=("left", "right"))
  runner = JumpRollouts(court, args.workers)
  rng = np.random.default_rng(args.seed)
  center = BASE.copy()
  initial = getattr(args, "initial", None)
  if initial is not None:
    warm = json.loads(initial.read_text())["parameters"]
    center = np.array([warm[name] for name in NAMES])
  best = center.copy()
  sigma = SCALE.copy()
  archive = [BASE.copy(), center.copy()]
  progress = []
  evaluations = 0
  try:
    for epoch in range(args.generations):
      side = epoch % 2
      seed = 101 + epoch
      proposals = np.clip(
        center + rng.normal(size=(args.population, len(BASE))) * sigma, LOW, HIGH
      )
      proposals = np.vstack((proposals, center, best, BASE))
      results = runner.evaluate(proposals, side, seed)
      evaluations += len(results)
      scores = np.array([v["score"] for v in results])
      rank = np.argsort(-scores)
      elite = proposals[rank[: max(4, args.population // 4)]]
      center = 0.23 * center + 0.77 * elite.mean(axis=0)
      sigma = np.maximum(0.22 * SCALE, 0.60 * sigma + 0.40 * elite.std(axis=0))
      best = proposals[rank[0]]
      archive.extend([best.copy(), center.copy()])
      record = dict(
        generation=epoch,
        side=SIDES[side],
        winner=results[rank[0]],
        reference=results[-1],
      )
      progress.append(record)
      print(json.dumps(record), flush=True)
    pool = np.unique(np.asarray(archive), axis=0)
    scoring = []
    for side, seed in ((0, 1201), (1, 1202), (0, 1203), (1, 1204)):
      scoring.append(runner.evaluate(pool, side, seed))
      evaluations += len(pool)
    scores = np.array([[r["score"] for r in result] for result in scoring])
    # Favor lower-tail performance across four separate calibrated starts.
    value = 0.6 * scores.mean(0) + 0.4 * scores.min(0)
    winner = int(np.argmax(value))
    p = pool[winner]
    result = dict(
      method="Cross-entropy episodic policy search; six position-controlled sagittal motors on a free-base G1.",
      parameters=dict(zip(NAMES, p.tolist(), strict=True)),
      reference_parameters=dict(zip(NAMES, BASE.tolist(), strict=True)),
      evaluations=evaluations,
      seed=args.seed,
      generations=args.generations,
      population=args.population,
      initial_checkpoint=str(initial) if initial is not None else None,
      training_start_seeds=list(range(101, 101 + args.generations))
      + [1201, 1202, 1203, 1204],
      native_leg_actuator_force_ranges=court.model.actuator_forcerange[
        LearnedLegJump(court, 0, p).legs
      ].tolist(),
      progress=progress,
      final_selection=[x[winner] for x in scoring],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
  finally:
    runner.pool.close()


def evaluate(args):
  court = CooperativeCourt(hands=("left", "right"))
  runner = JumpRollouts(court, args.workers)
  trained = json.loads(args.policy.read_text())
  params = np.array([trained["parameters"][k] for k in NAMES])
  if set(args.seeds).intersection(trained["training_start_seeds"]):
    raise ValueError("Validation seeds overlap training")
  rows = []
  try:
    for i, seed in enumerate(args.seeds):
      side = i % 2
      metrics = runner.evaluate([BASE, params], side, seed)
      rows.append(
        dict(seed=seed, side=SIDES[side], baseline=metrics[0], learned=metrics[1])
      )
  finally:
    runner.pool.close()
  args.out.write_text(json.dumps(dict(validation=rows), indent=2) + "\n")
  for name in ("baseline", "learned"):
    print(
      name,
      {k: float(np.mean([r[name][k] for r in rows])) for k in rows[0][name]},
      flush=True,
    )


def smash(args):
  import hashlib

  import torch

  from supermimic.scripts.check_badminton_jump import trial

  from .recording import write_video
  from .scene import HALF_WIDTH
  from .smash_rl import LearnedSmash, StrikeActor

  trained = json.loads(args.policy.read_text())
  if set(args.seeds).intersection(trained["training_start_seeds"]):
    raise ValueError("Validation seed also used in training")
  torch.set_num_threads(1)
  actor = StrikeActor().eval()
  actor.load_state_dict(
    torch.load(args.actor, map_location="cpu", weights_only=True)["actor"]
  )
  court = CooperativeCourt(hands=("left", "right"))
  summary = {}
  rows = []
  chosen = None
  for i, seed in enumerate(args.seeds):
    side = i % 2
    pair = dict(seed=seed, side=SIDES[side])
    for label in ("reference", "learned"):
      planner = LearnedSmash(court, side, actor, workers=args.workers)
      planner.proposals = args.proposals
      if label == "learned":
        planner.jump = LearnedLegJump.load(court, side, args.policy)
      try:
        rec, frames = trial(
          court, planner, seed, 1, record=bool(args.video and label == "learned")
        )
      finally:
        planner.close()
      rec["net_in_singles_width"] = (
        abs(rec.get("crossing", {}).get("position", [0, 100, 0])[1]) <= HALF_WIDTH
      )
      rec["verified_return"] = bool(
        rec["valid_airborne_downward_return"] and rec["net_in_singles_width"]
      )
      vel = np.asarray(rec.get("outgoing", [0, 0, 0]))
      rec["speed_mps"] = float(np.linalg.norm(vel))
      rec["power_return"] = bool(
        rec["verified_return"] and rec["speed_mps"] >= 15.0 and vel[2] <= -1.5
      )
      pair[label] = rec
      if label == "learned" and args.video:
        key = (rec["power_return"], rec["verified_return"], rec["speed_mps"])
        if chosen is None or key > chosen[0]:
          write_video(court, frames, args.video)
          chosen = (key, seed)
    rows.append(pair)
    for role in ("reference", "learned"):
      rr = [row[role] for row in rows]
      clearance = [min(r["contact"]["sole_clearance"]) for r in rr if "contact" in r]
      summary[role] = dict(
        contacts=sum("contact" in r for r in rr),
        airborne_contacts=sum(
          "contact" in r
          and not any(r["contact"]["left_right_foot_contacts"])
          and min(r["contact"]["sole_clearance"]) > 0.01
          for r in rr
        ),
        avg_bilateral_clearance_at_contact_m=float(np.mean(clearance))
        if clearance
        else None,
        valid_downward_return_and_stable_landing=sum(r["verified_return"] for r in rr),
        power_returns=sum(r["power_return"] for r in rr),
        avg_release_speed_mps=float(np.mean([r["speed_mps"] for r in rr])),
        avg_release_vz_mps=float(
          np.mean([r["outgoing"][2] for r in rr if "outgoing" in r])
        )
        if clearance
        else None,
        stable_landings=sum(
          all(r["landing"]["final_foot_contacts"])
          and r["landing"]["upright_for_full_trial"]
          and r["landing"]["max_lean_after_1_4s_deg"] < 12
          for r in rr
        ),
      )
    args.out.write_text(
      json.dumps(
        dict(
          test="Fixed trained arm policy with identical number of native actuator-trajectory proposals, identical serve and RNG per pair. Each trial plays the shuttle to the first floor contact and measures recovery through 2.7s.",
          strike_actor_sha256=hashlib.sha256(args.actor.read_bytes()).hexdigest(),
          leg_policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
          proposals=args.proposals,
          summary=summary,
          video_seed=chosen[1] if chosen else None,
          trials=rows,
        ),
        indent=2,
      )
      + "\n"
    )
    print(seed, summary, flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest="cmd", required=True)
  f = sub.add_parser("fit")
  f.add_argument("--initial", type=Path, help="Warm-start the jump policy search.")
  f.add_argument("--seed", type=int, default=92817)
  f.add_argument("--generations", type=int, default=9)
  f.add_argument("--population", type=int, default=24)
  f.add_argument("--workers", type=int, default=6)
  f.add_argument("--out", type=Path, required=True)
  e = sub.add_parser("evaluate")
  e.add_argument("--policy", type=Path, required=True)
  e.add_argument("--seeds", nargs="+", type=int, default=list(range(77701, 77709)))
  e.add_argument("--workers", type=int, default=6)
  e.add_argument("--out", type=Path, required=True)
  e = sub.add_parser("smash")
  e.add_argument("--policy", type=Path, required=True)
  e.add_argument("--actor", type=Path, default=Path("../checkpoints/power_rl/smash.pt"))
  e.add_argument("--seeds", nargs="+", type=int, default=list(range(77851, 77859)))
  e.add_argument("--workers", type=int, default=6)
  e.add_argument("--proposals", type=int, default=16)
  e.add_argument("--out", type=Path, required=True)
  e.add_argument("--video", type=Path)
  args = p.parse_args()
  {"fit": fit, "evaluate": evaluate, "smash": smash}[args.cmd](args)


if __name__ == "__main__":
  main()
