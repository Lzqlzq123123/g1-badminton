"""Physical rear-court jump attack on a high feed with the left or right G1."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.scripts.check_badminton_jump import trial
from supermimic.scripts.render_power_smash import render_smash

from .cooperative import CooperativeCourt
from .curved_net import net_top, select_net
from .fast_smash import MODEL_DIR, RANGES, RESULT_DIR, FastSmash
from .high_jump import HighJump
from .jump_leg_rl import NAMES, LearnedLegJump
from .jump_smash import ease
from .scene import HALF_LENGTH, HALF_WIDTH
from .smash_rl import StrikeActor, attack_position
from .stroke import FULL


class BalancedRearJump(HighJump):
  """Add a trained takeoff lean and rearward landing stance to high-jump leg drives."""

  def __init__(self, court, side, params, brace):
    super().__init__(court, side, params)
    self.brace = np.asarray(brace)

  def controls(self, base_ctrl, elapsed):
    cmd = super().controls(base_ctrl, elapsed)
    t = np.asarray(elapsed)
    loading = (ease((t - 0.10) / 0.16) * (1 - ease((t - 0.40) / 0.12)))[..., None]
    landing = (ease((t - 0.70) / 0.10) * (1 - ease((t - 1.10) / 0.22)))[..., None]
    hip, ankle, step = self.brace
    cmd[..., self.legs[:, 0]] += hip * loading + step * landing
    cmd[..., self.legs[:, 2]] += ankle * loading
    cmd[..., self.legs] = np.clip(
      cmd[..., self.legs], self.ctrl_range[..., 0], self.ctrl_range[..., 1]
    )
    return cmd


class DeepSmash(FastSmash):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.desired_outgoing = np.array([26.0, 0.0, -0.3])
    self.free = mujoco.MjData(self.shuttle_model)
    self.refine = False

  def free_clearance(self, release):
    """Predict clearance for ranking even if a candidate would strike the net."""
    d = self.free
    d.qpos[:] = release[1 + self.bq : 8 + self.bq]
    d.qvel[:] = release[1 + self.model.nq + self.bv : 7 + self.model.nq + self.bv]
    mujoco.mj_forward(self.shuttle_model, d)
    for _ in range(90):
      prev = d.qpos[:3].copy()
      mujoco.mj_step(self.shuttle_model, d, nstep=20)
      pos = d.qpos[:3]
      if pos[0] * self.frame[0] >= 0:
        crossing = prev + (pos - prev) * (-prev[0] / (pos[0] - prev[0]))
        return crossing[2] - self.cork_radius - net_top(crossing[1], True), crossing[1]
      if pos[2] < 0 or d.qvel[0] * self.frame[0] < 0.1:
        break
    return -1.55 - abs(d.qpos[0]) * 0.25, d.qpos[1]

  def score(self, states, signals, *, check_landing=False):
    scores = []
    for state, signal in zip(states, signals, strict=True):
      xyz = state[:, 1 + self.bq : 4 + self.bq]
      touching = signal[:, self.touch] > 0
      inds = np.flatnonzero(touching)
      if not len(inds):
        dist = np.linalg.norm(xyz - signal[:, self.sweet : self.sweet + 3], axis=1)
        scores.append(-200 - 50 * dist.min())
        continue
      first = inds[0]
      off = np.flatnonzero(~touching[first:])
      if not len(off):
        scores.append(-200.0)
        continue
      end = first + off[0]
      vel = (
        state[end, 1 + self.model.nq + self.bv : 4 + self.model.nq + self.bv]
        * self.frame
      )
      forward, _, vertical = vel
      clearance, lateral = self.free_clearance(state[end])
      down = np.degrees(np.arctan2(-vertical, np.linalg.norm(vel[:2])))
      d = self.work[0]
      mujoco.mj_setState(self.model, d, state[first], FULL)
      mujoco.mj_fwdPosition(self.model, d)
      air = (
        not self.jump.feet_on_floor(d).any()
        and self.jump.sole_clearance(d).min() > 0.01
      )
      score = (
        forward * 0.75
        + 3 * air
        - 3 * max(abs(lateral) - 2.0, 0)
        - 100 * max(0.015 - clearance, 0)
        - 17 * max(vertical + 0.10, 0)
        + 1.2 * min(down, 12)
        - 0.9 * max(clearance - 0.05, 0)
      )
      if check_landing:
        floors = np.flatnonzero(signal[:, self.floor] > 0)
        kfloor = floors[0] if len(floors) else len(state)
        cross = np.flatnonzero(xyz[end:kfloor, 0] * self.frame[0] >= 0)
        clean = not np.any((signal[:kfloor, self.any_touch] > 0) & ~touching[:kfloor])
        actual = False
        if len(cross):
          k = end + cross[0]
          a, b = xyz[k - 1 : k + 1]
          pt = a + (b - a) * (-a[0] / (b[0] - a[0]))
          actual = (
            abs(pt[1]) <= HALF_WIDTH and pt[2] > net_top(pt[1], True) + self.cork_radius
          )
        inside = bool(
          len(floors)
          and 0 < xyz[kfloor, 0] * self.frame[0] <= HALF_LENGTH
          and abs(xyz[kfloor, 1]) <= HALF_WIDTH
        )
        pelvis = state[:, self.root : self.root + 7]
        up = 1 - 2 * np.square(pelvis[:, 4:6]).sum(1)
        late = state[:, 0] > self.initial[0] + 1.4
        mujoco.mj_setState(self.model, d, state[-1], FULL)
        mujoco.mj_fwdPosition(self.model, d)
        stable = (
          self.jump.feet_on_floor(d).all()
          and up[late].min() > np.cos(np.deg2rad(12))
          and up.min() > np.cos(np.deg2rad(63))
          and pelvis[:, 2].min() > 0.46
        )
        legal = (
          air
          and clean
          and actual
          and inside
          and down > 0
          and not touching[end:kfloor].any()
        )
        valid = legal and stable
        score += 1000 * int(valid) + 5 * int(stable) + 2 * int(inside)
        if isinstance(self.jump, BalancedRearJump):
          score += 85 * int(legal) + 2 * min(down, 12) * int(valid)
      scores.append(float(score))
    return np.array(scores)

  def refine_face(self, controls, info, rng):
    """Search small face/timing changes around the motor policy and check the landing."""
    start = round(0.38 / self.dt)
    stop = round(0.97 / self.dt)
    st, _ = self.pool.rollout(self.model, self.work, self.initial, controls[:start])
    branch = st[0, -1].copy()
    center = np.array(info["parameters"])
    scale = np.array(
      [0.008, 0.008, 0.008, 0.045, 0.045, 0.065, 0.0018, 0.045, 0.050, 0.038]
    )
    best = center.copy()
    pool = {tuple(center): 0.0}
    pitch, roll = info["landing_hip_pitch_roll"]
    for width in (1.0, 0.45):
      offsets = np.vstack(
        [np.eye(len(scale)), -np.eye(len(scale)), rng.normal(size=(22, len(scale)))]
      )
      params = np.clip(np.vstack([best, best + offsets * scale * width]), *RANGES)
      st, sig = self.pool.rollout(
        self.model, self.work, branch, self.commands(params)[:, start:stop]
      )
      scores = self.score(st, sig)
      for j in np.argsort(-scores)[:7]:
        pool[tuple(params[j])] = scores[j]
      best = params[scores.argmax()]
    tail_t = np.arange(len(self.time), round(2.7 / self.dt)) * self.dt
    tail = self.jump.controls(self.court.ready, tail_t)
    params = np.array(list(pool))
    best_value = -np.inf
    out = controls
    winner = center
    for group in np.array_split(params, (len(params) + 3) // 4):
      cmd = np.stack(
        [self.prepare_landing(x, pitch, roll) for x in self.commands(group)]
      )
      st, sig = self.pool.rollout(
        self.model,
        self.work,
        branch,
        np.concatenate(
          [cmd[:, start:], np.broadcast_to(tail, (len(cmd), *tail.shape))], axis=1
        ),
      )
      values = self.score(st, sig, check_landing=True)
      win = int(values.argmax())
      if values[win] > best_value:
        winner = group[win]
        out = cmd[win].copy()
        best_value = values[win]
    info["residual"] = (np.array(info["residual"]) + winner - center).tolist()
    info["parameters"] = winner.tolist()
    info["projected_valid"] = bool(best_value > 500)
    info["face_refinement_trials"] = dict(stroke=86, landing=len(params))
    return out, info

  def landing_search(self, controls, info, rng):
    """Choose a leg motor correction only after a measured clean racket release."""
    prefix, sig = self.pool.rollout(self.model, self.work, self.initial, controls)
    contact = np.flatnonzero(sig[0, :, self.touch] > 0)
    if not len(contact) or info["projected_valid"]:
      return controls, info
    cut = max(round(0.74 / self.dt), int(contact[-1]) + 3)
    if cut >= len(controls):
      return controls, info
    release = prefix[0, contact[-1] + 1]
    if release[3 + self.model.nq + self.bv] >= 0 or self.free_clearance(release)[0] < 0:
      return controls, info
    # Keep all motor targets through release exactly as scored. Native rollouts
    # determine how far the feet must move behind the decelerating pelvis.
    tries = np.vstack(
      [
        np.zeros(5),
        rng.uniform(
          [-0.65, -0.6, -0.45, -0.25, -0.22], [0.65, 0.6, 0.6, 0.25, 0.22], (111, 5)
        ),
      ]
    )
    t = np.arange(len(controls), round(2.7 / self.dt)) * self.dt
    base = np.vstack([controls, self.jump.controls(self.court.ready, t)])
    active = np.arange(cut, len(base)) * self.dt
    window = (ease((active - active[0]) / 0.09) * (1 - ease((active - 1.06) / 0.29)))[
      :, None
    ]
    root = self.root
    best = -np.inf
    winner = tries[0]
    evaluated = 0
    for radius in (None, 0.19, 0.09):
      if radius is not None:
        if best > 500:
          break
        tries = np.clip(
          winner
          + rng.normal(size=(40, 5)) * radius * np.array([1.0, 1.0, 0.9, 0.55, 0.55]),
          [-0.82, -0.72, -0.55, -0.3, -0.3],
          [0.82, 0.72, 0.72, 0.3, 0.3],
        )
      evaluated += len(tries)
      for gi in np.array_split(np.arange(len(tries)), (len(tries) + 5) // 6):
        candidates = []
        for i in gi:
          h, a, k, r, b = tries[i]
          part = base[cut:].copy()
          for ids, angle in (
            (self.jump.legs[:, 0], h),
            (self.jump.legs[:, 1], k),
            (self.jump.legs[:, 2], a),
            (self.hip_roll, r),
            (self.ankle_roll, b),
          ):
            part[:, ids] = np.clip(
              part[:, ids] + angle * window, *self.model.actuator_ctrlrange[ids].T
            )
          candidates.append(part)
        st, _ = self.pool.rollout(
          self.model, self.work, prefix[0, cut - 1], np.asarray(candidates)
        )
        for i, trajectory, target in zip(gi, st, candidates, strict=True):
          posture = trajectory[:, root : root + 7]
          up = 1 - 2 * np.square(posture[:, 4:6]).sum(1)
          late = active > 1.4
          angle = np.degrees(np.arccos(np.clip(up[late].min(), -1, 1)))
          d = self.work[0]
          mujoco.mj_setState(self.model, d, trajectory[-1], FULL)
          mujoco.mj_fwdPosition(self.model, d)
          stable = (
            angle < 12
            and up.min() > np.cos(np.radians(63))
            and posture[:, 2].min() > 0.46
            and self.jump.feet_on_floor(d).all()
          )
          value = 1000 * int(stable) - angle - 0.7 * np.linalg.norm(tries[i])
          if value > best:
            best = value
            winner = tries[i]
            winner_ctrl = target
    info["postcontact_balance_rad"] = winner.tolist()
    info["postcontact_balance_rollouts"] = evaluated
    info["projected_stable_after_balance"] = bool(best > 500)
    stop = round(1.36 / self.dt)
    return np.vstack([controls[:cut], winner_ctrl[: stop - cut]]), info

  def plan(self, data, rng=None, iterations=None, **kwargs):
    controls, info = super().plan(data, rng, iterations, **kwargs)
    if self.refine:
      controls, info = self.refine_face(
        controls, info, np.random.default_rng(4027) if rng is None else rng
      )
    if isinstance(self.jump, BalancedRearJump):
      controls, info = self.landing_search(
        controls, info, np.random.default_rng(5014) if rng is None else rng
      )
    audit = controls
    if "postcontact_balance_rad" in info:
      t = np.arange(len(controls), round(2.7 / self.dt)) * self.dt
      audit = np.vstack([controls, self.jump.controls(self.court.ready, t)])
    state, sig = self.pool.rollout(self.model, self.work, self.initial, audit)
    if "postcontact_balance_rad" in info:
      info["projected_valid_before_postcontact_balance"] = info["projected_valid"]
      info["projected_valid"] = bool(
        self.score(state, sig, check_landing=True)[0] > 500
      )
    touches = sig[0, :, self.touch] > 0
    onset = np.flatnonzero(touches & ~np.r_[False, touches[:-1]])
    info["contact_count_during_stroke"] = int(len(onset))
    info["actual_pelvis_depth_at_impact_m"] = (
      float(abs(state[0, onset[0], self.root])) if len(onset) else None
    )
    info["controller"] = "rear_court_actor_and_physical_search"
    return controls, info


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--depth", type=float, default=4.6)
  cli.add_argument("--raise-feed", type=float, default=0.08)
  cli.add_argument(
    "--brace",
    type=float,
    nargs=3,
    metavar=("HIP", "ANKLE", "LANDING_HIP"),
    help="Sagittal motor offsets for a loaded HighJump option, in radians.",
  )
  cli.add_argument("--horizon", type=float, default=0.648)
  cli.add_argument("--leg-checkpoint", type=Path)
  cli.add_argument("--motor-checkpoint", type=Path)
  cli.add_argument("--feed-x", type=float, default=0.0)
  cli.add_argument("--feed-y", type=float, default=0.0)
  cli.add_argument(
    "--refine",
    action="store_true",
    help="Refine the face and release timing locally in physical rollouts.",
  )
  cli.add_argument("--sides", type=int, nargs="+", choices=[0, 1], default=[0, 1])
  cli.add_argument("--seeds", type=int, nargs="+", default=[91405])
  cli.add_argument("--rounds", type=int, default=5)
  cli.add_argument("--samples", type=int, default=26)
  cli.add_argument("--workers", type=int, default=4)
  cli.add_argument(
    "--out", type=Path, default=RESULT_DIR / "backcourt" / "measured.json"
  )
  cli.add_argument("--video", type=Path)
  args = cli.parse_args()
  if not 3.8 <= args.depth <= HALF_LENGTH:
    cli.error("backcourt stance requires depth 3.8 m to baseline")
  leg_file = (
    args.leg_checkpoint or MODEL_DIR.parent / "power_rally_offline" / "jump_legs.json"
  )
  leg_bytes = leg_file.read_bytes()
  params = json.loads(leg_bytes)["parameters"]
  leg_sha = hashlib.sha256(leg_bytes).hexdigest()
  motor_sha = (
    hashlib.sha256(args.motor_checkpoint.read_bytes()).hexdigest()
    if args.motor_checkpoint
    else None
  )
  if args.brace and not isinstance(params, list):
    cli.error("--brace requires a high-jump leg checkpoint")
  torch.set_num_threads(1)
  checkpoint = torch.load(MODEL_DIR / "smash.pt", weights_only=True, map_location="cpu")
  actor = StrikeActor().eval()
  actor.load_state_dict(checkpoint["actor"])
  bias = np.load(MODEL_DIR / "robust_actions.npy")
  records = []
  best = -np.inf
  with select_net("bwf"):
    court = CooperativeCourt(hands=("left", "right"))
    court.exchange = "fullcourt"
    shift = attack_position(court, args.depth)
    for side in args.sides:
      planner = DeepSmash(
        court,
        side,
        actor,
        bias,
        args.workers,
        rounds=args.rounds,
        samples=args.samples,
        checkpoint=args.motor_checkpoint,
        trained_legs=False,
      )
      planner.horizon = args.horizon
      planner.refine = args.refine
      if isinstance(params, list):
        planner.jump = (
          BalancedRearJump(court, side, params, args.brace)
          if args.brace
          else HighJump(court, side, params)
        )
      else:
        planner.jump = LearnedLegJump(court, side, [params[name] for name in NAMES])
      try:
        for seed in args.seeds:
          rec, frames = trial(
            court,
            planner,
            seed,
            0,
            bool(args.video),
            feed_translation=np.array(
              [shift + args.feed_x, args.feed_y, args.raise_feed]
            )
            * planner.frame,
          )
          rec["input"] = {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
          }
          rec["leg_sha256"] = leg_sha
          if motor_sha:
            rec["motor_checkpoint_sha256"] = motor_sha
          rec["opening"] = (
            "Settled stationary backcourt stance and one high feed already in flight; the defender holds its stance."
          )
          cross = rec.get("crossing", {})
          if cross:
            x, y, z = cross["position"]
            cross["cork_bottom_above_tape_m"] = float(
              z - planner.cork_radius - net_top(y, True)
            )
          v = np.array(rec["outgoing"]) if "outgoing" in rec else None
          rec["speed_mps"] = float(np.linalg.norm(v)) if v is not None else None
          rec["downward_angle_deg"] = (
            float(np.degrees(np.arctan2(-v[2], np.linalg.norm(v[:2]))))
            if v is not None
            else None
          )
          rec["verified_backcourt_smash"] = bool(
            rec["valid_airborne_downward_return"]
            and cross.get("cork_bottom_above_tape_m", -1) > 0
            and abs(cross["position"][1]) <= HALF_WIDTH
            and rec["planning"]["contact_count_during_stroke"] == 1
            and rec["planning"]["actual_pelvis_depth_at_impact_m"] >= 3.8
          )
          records.append(rec)
          args.out.parent.mkdir(parents=True, exist_ok=True)
          args.out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
          print(
            side,
            seed,
            rec["verified_backcourt_smash"],
            rec["speed_mps"],
            rec["downward_angle_deg"],
            cross.get("cork_bottom_above_tape_m"),
            flush=True,
          )
          if args.video and rec["verified_backcourt_smash"] and rec["speed_mps"] > best:
            args.video.parent.mkdir(parents=True, exist_ok=True)
            render_smash(
              court.model,
              frames,
              args.video,
              side,
              args.depth,
              v,
              rec["contact"]["sole_clearance"],
              cross["cork_bottom_above_tape_m"],
            )
            best = rec["speed_mps"]
      finally:
        planner.close()


if __name__ == "__main__":
  main()
