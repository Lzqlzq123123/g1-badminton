"""Optimize a frontcourt G1 jumping overhead from the observed shuttle state."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .attack_search import FrontStrike
from .cooperative import CooperativeCourt
from .fast_smash_value import MotorValue, features
from .jump_leg_rl import LearnedLegJump
from .jump_smash import ease
from .scene import HALF_LENGTH, HALF_WIDTH, SIDES, visible_net_height
from .smash_rl import PRIOR, SCALE, SPREAD, StrikeActor, attack_position, feed
from .stroke import FULL

MODEL_DIR = Path(__file__).resolve().parents[4] / "checkpoints" / "power_frontcourt"
FAST_DIR = MODEL_DIR.parent / "g1_fast_smash"
RESULT_DIR = MODEL_DIR.parents[1] / "rally_results" / "jump_speed"
# Three extra actuated swing dimensions. The old policy sets each to zero.
SEARCH_SCALE = np.r_[SCALE * [0.65, 0.65, 0.70, 0.80, 0.8, 1.7, 0.85], 0.30, 0.23, 0.17]
RANGES = np.array(
  [
    [-0.22, 0.38],
    [-0.35, 0.22],
    [-0.3, 0.22],
    [-1.4, 1.4],
    [-1.4, 1.4],
    [0.35, 3.8],
    [-0.07, 0.07],
    [-1.1, 1.1],
    [-0.8, 0.8],
    [-0.65, 0.65],
  ]
).T


class FastSmash(FrontStrike):
  """Actor prior plus motor-space search, scored with unmodified MuJoCo contacts."""

  def __init__(
    self,
    court,
    side,
    actor,
    bias,
    workers=6,
    *,
    rounds=4,
    samples=20,
    prior=None,
    trained_legs=True,
    checkpoint=None,
    leg_checkpoint=None,
    value_checkpoint=None,
  ):
    if rounds < 0 or samples < 1 or workers < 1:
      raise ValueError(
        "Candidate rounds must be nonnegative, and samples and workers positive."
      )
    super().__init__(court, side, actor, bias, workers)
    if trained_legs:
      self.jump = LearnedLegJump.load(
        court,
        side,
        leg_checkpoint or MODEL_DIR.parent / "power_rally_offline" / "jump_legs.json",
      )
    self.value = MotorValue.load(value_checkpoint) if value_checkpoint else None
    self.rounds = rounds
    self.samples = samples
    self.bank = (
      []
      if checkpoint is None
      else [
        r
        for r in json.loads(Path(checkpoint).read_text())["examples"]
        if r["side"] == side
      ]
    )
    self.prior = np.zeros(10) if prior is None else np.asarray(prior, dtype=float)
    self.hip_roll = np.array(
      [
        self.model.actuator(f"{SIDES[side]}/{foot}_hip_roll_joint").id
        for foot in ("left", "right")
      ]
    )
    self.ankle_roll = np.array(
      [
        self.model.actuator(f"{SIDES[side]}/{foot}_ankle_roll_joint").id
        for foot in ("left", "right")
      ]
    )
    self.floor = self.model.sensor("floor_contact").adr[0]
    self.net = self.model.sensor("net_contact").adr[0]
    self.any_touch = self.model.sensor("any_contact").adr[0]
    self.cork_radius = self.model.geom("shuttle/cork").size[0]
    self.root = 1 + self.model.joint(SIDES[side] + "/floating_base_joint").qposadr[0]

  def commands(self, params):
    drives = super().candidates(params[:, :7])
    # Load the elbow before extension, then pronate and turn the racket at impact.
    # The burst has both windup and follow-through and decays to the recovery stance.
    t = self.time - self.horizon
    shape = (
      ease((t + 0.155) / 0.07)
      * (2 * ease((t + 0.046) / 0.072) - 1)
      * (1 - ease((t - 0.064) / 0.14))
    )
    ids = self.arm.a[[3, 4, 5]]
    deltas = params[:, None, 7:] * [1, self.arm.handed, 1] * shape[None, :, None]
    drives[:, :, ids] = np.clip(
      drives[:, :, ids] + deltas,
      self.arm.low[[3, 4, 5]] - 0.08,
      self.arm.high[[3, 4, 5]] + 0.08,
    )
    return drives

  def score(self, states, signals, *, check_landing=False):
    scores = []
    for state, signal in zip(states, signals, strict=True):
      xyz = state[:, 1 + self.bq : 4 + self.bq] * self.frame
      touches = signal[:, self.touch] > 0
      indices = np.flatnonzero(touches)
      if not len(indices):
        sweet = signal[:, self.sweet : self.sweet + 3] * self.frame
        scores.append(-80 - 30 * np.linalg.norm(xyz - sweet, axis=1).min())
        continue
      first = indices[0]
      # Score the first release; later impulses or a second racket touch cannot help.
      released = np.flatnonzero(~touches[first:])
      if not len(released):
        scores.append(-80.0)
        continue
      end = first + released[0]
      iv = 1 + self.model.nq + self.bv
      v = state[end, iv : iv + 3] * self.frame
      speed = np.linalg.norm(v)
      down = np.rad2deg(np.arctan2(-v[2], np.linalg.norm(v[:2])))
      d = self.work[0]
      mujoco.mj_setState(self.model, d, state[first], FULL)
      mujoco.mj_fwdPosition(self.model, d)
      air = (
        not self.jump.feet_on_floor(d).any()
        and self.jump.sole_clearance(d).min() > 0.01
      )
      cross = np.flatnonzero(xyz[end:, 0] > 0)
      floors = np.flatnonzero(signal[:, self.floor] > 0)
      kfloor = floors[0] if len(floors) else len(xyz)
      clean = not np.any((signal[:kfloor, self.any_touch] > 0) & ~touches[:kfloor])
      clear = False
      clearance = -1.0
      if len(cross) and end + cross[0] < kfloor:
        k = end + cross[0]
        a, b = xyz[k - 1 : k + 1]
        point = a + (b - a) * (-a[0] / (b[0] - a[0]))
        clearance = point[2] - self.cork_radius - visible_net_height(point[1])
        clear = (
          clearance > 0
          and abs(point[1]) < HALF_WIDTH
          and not signal[first : k + 1, self.net].any()
        )
      fraction = min(0, clearance) * 20
      score = (
        speed
        + min(down, 32.0) * 0.58
        + min(0, v[0])
        + 8 * air
        + 7 * clean
        + 9 * clear
        + fraction
        + 3 * (speed >= 15 and down >= 8)
      )
      if check_landing:
        inside = (
          len(floors)
          and 0 < xyz[kfloor, 0] <= HALF_LENGTH
          and abs(xyz[kfloor, 1]) <= HALF_WIDTH
        )
        root = state[:, self.root : self.root + 7]
        up = 1 - 2 * (root[:, 4:6] ** 2).sum(1)
        late = state[:, 0] > self.initial[0] + 1.4
        mujoco.mj_setState(self.model, d, state[-1], FULL)
        mujoco.mj_fwdPosition(self.model, d)
        stable = (
          self.jump.feet_on_floor(d).all()
          and up[late].min() > np.cos(np.deg2rad(12))
          and up.min() > np.cos(np.deg2rad(63))
          and root[:, 2].min() > 0.46
        )
        valid = (
          air
          and clean
          and clear
          and inside
          and stable
          and down > 0
          and len(indices[indices >= end]) == 0
        )
        score += 150 * int(bool(valid)) + 6 * int(bool(inside)) + 4 * int(bool(stable))
      scores.append(float(score))
    return np.asarray(scores)

  def situation(self, data):
    position = data.qpos[self.bq : self.bq + 3] - data.xpos[self.jump.pelvis]
    return np.r_[position * self.frame, data.qvel[self.bv : self.bv + 3] * self.frame]

  def prepare_landing(self, drives, pitch, roll):
    phase = (ease((self.time - 0.72) / 0.075) * (1 - ease((self.time - 0.95) / 0.168)))[
      :, None
    ]
    cmd = drives.copy()
    cmd[:, self.jump.legs[:, 0]] += phase * pitch
    cmd[:, self.jump.legs[:, 2]] -= phase * pitch
    cmd[:, self.hip_roll] += phase * roll
    cmd[:, self.ankle_roll] -= phase * roll
    return cmd

  def plan(self, data, rng=None, iterations=None, *, verify_stance_recovery=True):
    point = self.aim(data)
    with torch.no_grad():
      base = np.r_[
        PRIOR + SCALE * (self.actor(self.features(data)).numpy() + self.bias),
        0.0,
        0.0,
        0.0,
      ]
    rng = np.random.default_rng(4027) if rng is None else rng
    context = self.situation(data)
    examples = sorted(
      self.bank, key=lambda e: np.linalg.norm((context - e["context"]) / SPREAD)
    )
    hints = [np.clip(base + e["residual"], *RANGES) for e in examples[:3]]
    if self.value is not None:
      seeds = np.asarray([base, *hints])
      proposals = (
        seeds[rng.integers(len(seeds), size=512)]
        + rng.normal(size=(512, len(base))) * SEARCH_SCALE * 0.48
      )
      proposals = np.clip(np.vstack([seeds, proposals]), *RANGES)
      x = torch.from_numpy(features(self, data, proposals, base, SEARCH_SCALE))
      with torch.inference_mode():
        rank = self.value(x).numpy().argsort()[::-1]
      hints = [*proposals[rank[:4]], *hints]
    center = hints[0] if hints else np.clip(base + self.prior, *RANGES)
    if self.rounds == 0:
      landing = (
        examples[0]["landing"] if examples and self.value is None else [0.0, 0.0]
      )
      ctrl = self.prepare_landing(self.commands(center[None])[0], *landing)
      return ctrl, dict(
        controller="neural_action_value_G1_motor_policy"
        if self.value is not None
        else "frozen_situation_conditioned_G1_motor_policy",
        predicted_contact_position=point.tolist(),
        context=context.tolist(),
        residual=(center - base).tolist(),
        parameters=center.tolist(),
        landing_hip_pitch_roll=landing,
        physics_candidates=0,
        recovery_rollouts=0,
      )
    spread = SEARCH_SCALE.copy()
    split = round(0.38 / self.dt)
    stop = round(0.96 / self.dt)
    initial, _ = self.pool.rollout(
      self.model, self.work, self.initial, self.base[:split]
    )
    branch = initial[0, -1].copy()
    archive = {}
    balance_archive = {}
    for _ in range(self.rounds):
      draws = center + rng.normal(size=(self.samples, len(center))) * spread
      draws = np.clip(np.vstack([base, center, *hints, draws]), *RANGES)
      drives = self.commands(draws)
      st, sig = self.pool.rollout(self.model, self.work, branch, drives[:, split:stop])
      values = self.score(st, sig)
      last = st[:, -1]
      quat = last[:, self.root + 3 : self.root + 7]
      tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (quat[:, 1:3] ** 2).sum(1), -1, 1)))
      free_v = (
        1
        + self.model.nq
        + int(self.model.joint(SIDES[self.side] + "/floating_base_joint").dofadr[0])
      )
      drift = np.linalg.norm(last[:, free_v : free_v + 2], axis=1)
      balance_score = values - 0.6 * tilt - 10 * drift
      for i in np.argsort(-balance_score)[:2]:
        balance_archive[tuple(draws[i])] = balance_score[i]
      elite = np.argsort(-values)[: max(3, self.samples // 4)]
      for i in elite:
        archive[tuple(draws[i])] = values[i]
      center = 0.65 * draws[elite[0]] + 0.35 * draws[elite].mean(0)
      spread = np.maximum(0.35 * SEARCH_SCALE, 0.7 * spread + 0.3 * draws[elite].std(0))
    archive[tuple(base)] = archive.get(tuple(base), -np.inf)
    finalists = list(sorted(archive, key=archive.get, reverse=True)[:6])
    for key in sorted(balance_archive, key=balance_archive.get, reverse=True)[:2]:
      if key not in finalists:
        finalists.append(key)
    if tuple(base) not in finalists:
      finalists.append(tuple(base))
    finalists = np.asarray(finalists)
    drives = self.commands(finalists)
    # After release, shift the hip and ankle targets through the landing crouch.
    # These branches are identical through the hit and taper before arm handover.
    recovery = [
      [0.0, 0.0],
      [-0.10, 0.0],
      [0.10, 0.0],
      [0.0, -0.08],
      [0.0, 0.08],
      [-0.085, -0.065],
      [-0.085, 0.065],
      [0.085, -0.065],
      [0.085, 0.065],
    ]
    tail_t = np.arange(len(self.time), round(2.7 / self.dt)) * self.dt
    tail = self.jump.controls(self.court.ready, tail_t)
    best_score, best_controls, best_index, best_recovery = -np.inf, None, None, None
    checked = 0
    wide = [
      [pitch, roll]
      for pitch in (-0.23, 0.0, 0.23)
      for roll in (-0.16, 0.0, 0.16)
      if pitch or roll
    ]
    for attempt, adjustments in enumerate((recovery, wide)):
      if attempt and best_score > 150:
        break
      targets = (
        np.arange(len(drives))
        if attempt == 0
        else np.unique([0, 1, best_index, len(drives) - 1])
      )
      checked += len(targets) * len(adjustments)
      for batch in np.array_split(targets, max(1, (len(targets) + 1) // 2)):
        trials, pairs = [], []
        for j in batch:
          for pitch, roll in adjustments:
            trials.append(self.prepare_landing(drives[j], pitch, roll))
            pairs.append((j, [pitch, roll]))
        trials = np.asarray(trials)
        extra = np.broadcast_to(tail, (len(trials), *tail.shape))
        st, sig = self.pool.rollout(
          self.model,
          self.work,
          branch,
          np.concatenate([trials[:, split:], extra], axis=1),
        )
        scores = self.score(st, sig, check_landing=True)
        winner = int(scores.argmax())
        if scores[winner] > best_score:
          best_score, best_controls = scores[winner], trials[winner].copy()
          best_index, best_recovery = pairs[winner]
    return best_controls, dict(
      controller="G1_actor_and_online_motor_search",
      physics_candidates=self.rounds * (self.samples + 2 + len(hints)),
      context=context.tolist(),
      recovery_rollouts=checked,
      projected_valid=bool(best_score > 150),
      predicted_contact_position=point.tolist(),
      residual=(finalists[best_index] - base).tolist(),
      landing_hip_pitch_roll=best_recovery,
      parameters=finalists[best_index].tolist(),
    )


def main():
  from supermimic.scripts.check_badminton_jump import trial

  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--model", type=Path, default=MODEL_DIR)
  ap.add_argument("--out", type=Path, default=RESULT_DIR / "paired.json")
  ap.add_argument("--prior", type=Path)
  ap.add_argument(
    "--value-checkpoint",
    type=Path,
    help="Neural action-value weights for ranking motor residuals.",
  )
  ap.add_argument(
    "--checkpoint", type=Path, help="Frozen live-feed motor residual policy."
  )
  ap.add_argument(
    "--leg-checkpoint", type=Path, help="Optional alternative trained six-motor jump."
  )
  ap.add_argument(
    "--fit-from",
    type=Path,
    nargs="+",
    help="Fit a nearest-context motor residual policy using successful physical trials.",
  )
  ap.add_argument(
    "--save-checkpoint", type=Path, default=FAST_DIR / "motor_policy.json"
  )
  ap.add_argument("--legacy-legs", action="store_true")
  ap.add_argument("--seeds", type=int, nargs="+", default=[91401, 91402, 91403])
  ap.add_argument("--sides", type=int, nargs="+", choices=(0, 1), default=[0, 1])
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument("--rounds", type=int, default=4)
  ap.add_argument("--samples", type=int, default=20)
  args = ap.parse_args()
  torch.set_num_threads(1)
  saved = torch.load(args.model / "smash.pt", weights_only=True, map_location="cpu")
  actor = StrikeActor().eval()
  actor.load_state_dict(saved["actor"])
  bias = np.load(args.model / "robust_actions.npy")
  court = CooperativeCourt(hands=("left", "right"))
  shift = attack_position(court, saved["net_distance"])
  prior = np.load(args.prior) if args.prior else np.zeros((2, 10))
  records = []
  if args.fit_from:
    examples = []
    records = [r for path in args.fit_from for r in json.loads(path.read_text())]
    for side in (0, 1):
      p = FastSmash(court, side, actor, bias, workers=1)
      try:
        for rec in records:
          if (
            rec["controller"] != "fast"
            or rec["side"] != SIDES[side]
            or not rec["valid_airborne_downward_return"]
          ):
            continue
          data = feed(p, rec["seed"], shift)
          plan = rec["planning"]
          examples.append(
            dict(
              side=side,
              source_seed=rec["seed"],
              context=p.situation(data).tolist(),
              residual=plan["residual"],
              landing=plan["landing_hip_pitch_roll"],
            )
          )
      finally:
        p.close()
    if {e["side"] for e in examples} != {0, 1}:
      raise ValueError("Fit requires at least one verified motor action per side.")
    args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.save_checkpoint.write_text(
      json.dumps(
        dict(
          method="Nearest observed relative shuttle state, standardized by the frontcourt feed spread. Each label is a physically validated episodic motor-search residual on top of the neural actor.",
          sources=[str(p) for p in args.fit_from],
          examples=examples,
        ),
        indent=2,
      )
      + "\n"
    )
    print("Fitted", len(examples), "verified contextual motor residuals", flush=True)
    return
  args.out.parent.mkdir(parents=True, exist_ok=True)
  for side in args.sides:
    old = FrontStrike(court, side, actor, bias, args.workers)
    new = FastSmash(
      court,
      side,
      actor,
      bias,
      args.workers,
      prior=prior[side],
      rounds=args.rounds,
      samples=args.samples,
      trained_legs=not args.legacy_legs,
      checkpoint=args.checkpoint,
      leg_checkpoint=args.leg_checkpoint,
      value_checkpoint=args.value_checkpoint,
    )
    try:
      for seed in args.seeds:
        for name, p in (("previous", old), ("fast", new)):
          rec, _ = trial(
            court, p, seed, 0, False, feed_translation=shift * p.frame * [1, 0, 0]
          )
          v = np.array(rec["outgoing"]) if "outgoing" in rec else None
          rec.update(
            controller=name,
            speed_mps=float(np.linalg.norm(v)) if v is not None else None,
            downward_angle_deg=float(
              np.rad2deg(np.arctan2(-v[2], np.linalg.norm(v[:2])))
            )
            if v is not None
            else None,
          )
          records.append(rec)
          args.out.write_text(json.dumps(records, indent=2) + "\n")
          print(
            side,
            seed,
            name,
            rec["valid_airborne_downward_return"],
            rec["speed_mps"],
            rec["downward_angle_deg"],
            flush=True,
          )
    finally:
      old.close()
      new.close()


if __name__ == "__main__":
  main()
