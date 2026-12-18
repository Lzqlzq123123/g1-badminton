"""Coordinate the non-racket arm and waist with a physically verified backcourt smash."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .cooperative import CooperativeCourt
from .curved_net import net_top, select_net
from .deep_smash import DeepSmash
from .fast_smash import FAST_DIR, MODEL_DIR, RESULT_DIR
from .high_jump import HighJump
from .jump_smash import ease
from .scene import SIDES
from .smash_rl import StrikeActor, attack_position


class BodySmash(DeepSmash):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    side = SIDES[self.side]
    hand = self.court.hands[self.side]
    free = "right" if hand == "left" else "left"
    names = [
      f"{free}_shoulder_pitch",
      f"{free}_shoulder_roll",
      f"{free}_elbow",
      "waist_yaw",
      f"{hand}_shoulder_yaw",
    ]
    self.body_a = np.array(
      [self.model.actuator(f"{side}/{name}_joint").id for name in names]
    )
    self.body_q = self.model.jnt_qposadr[self.model.actuator_trnid[self.body_a, 0]]
    self.body_mirror = 1 if free == "right" else -1
    self.chest = self.model.body(f"{side}/torso_link").id
    self.free_hand = self.model.body(f"{side}/{free}_wrist_yaw_link").id
    self.free_shoulder = self.model.body(f"{side}/{free}_shoulder_pitch_link").id
    self.body_samples = 32
    self.body_rounds = 3

  def body_commands(self, base, params):
    """Load the free arm on ascent, rotate through contact and brake during landing."""
    time = np.arange(len(base)) * self.dt
    drives = np.broadcast_to(base, (len(params), *base.shape)).copy()
    for ctrl, p in zip(drives, params, strict=True):
      arm, waist, fold, release, follow, delay = p
      up = ease((time - 0.065) / 0.15)
      unwound = up * (1 - ease((time - (release - 0.13)) / 0.13))
      after = ease((time - (self.horizon + 0.006 + delay)) / 0.11) * (
        1 - ease((time - 0.835) / 0.23)
      )
      # Counter-rotate the racket shoulder while the axial waist motor winds up.
      yaw = self.body_mirror * waist * (unwound - follow * after)
      offsets = np.array(
        [
          -arm * unwound + 0.40 * arm * after,
          -0.35 * self.body_mirror * arm * unwound,
          fold * arm * (unwound + 0.5 * after),
          yaw,
          -0.82 * yaw,
        ]
      ).T
      limits = self.model.actuator_ctrlrange[self.body_a]
      ctrl[:, self.body_a] = np.clip(
        ctrl[:, self.body_a] + offsets, limits[:, 0], limits[:, 1]
      )
    return drives

  def kinematics(self, st, sig):
    touches = np.flatnonzero(sig[:, self.touch] > 0)
    if not len(touches):
      return None
    k = touches[0]
    off = np.flatnonzero(sig[k:, self.touch] == 0)
    if not len(off):
      return None
    end = k + off[0]
    iv = 1 + self.model.nq + self.bv
    out = st[end, iv : iv + 3]
    angles = np.degrees(st[:, 1 + self.body_q])
    prep = np.ptp(angles[: k + 1], axis=0)
    after = np.ptp(angles[k : min(k + round(0.34 / self.dt), len(angles))], axis=0)
    late = np.ptp(angles[max(0, k - round(0.15 / self.dt)) : k + 1], axis=0)
    return dict(
      release_s=float(end * self.dt),
      free_shoulder_last_150ms_deg=float(late[0]),
      waist_last_150ms_deg=float(late[3]),
      speed_mps=float(np.linalg.norm(out)),
      downward_deg=float(np.degrees(np.arctan2(-out[2], np.linalg.norm(out[:2])))),
      free_shoulder_pitch_prep_deg=float(prep[0]),
      waist_yaw_prep_deg=float(prep[3]),
      free_shoulder_pitch_follow_deg=float(after[0]),
      waist_yaw_follow_deg=float(after[3]),
    )

  def spatial_kinematics(self, states, signal):
    hits = np.flatnonzero(signal[:, self.touch] > 0)
    if not len(hits):
      return {}
    hit = hits[0]
    sample = np.unique(
      np.r_[
        np.arange(
          0, min(len(states), hit + round(0.34 / self.dt)), round(0.008 / self.dt)
        ),
        hit,
      ]
    )
    yaw, reach = [], []
    d = self.work[0]
    for i in sample:
      d.qpos[:] = states[i, 1 : 1 + self.model.nq]
      mujoco.mj_kinematics(self.model, d)
      rot = d.xmat[self.chest].reshape(3, 3)
      yaw.append(np.arctan2(rot[1, 0], rot[0, 0]))
      reach.append(rot.T @ (d.xpos[self.free_hand] - d.xpos[self.free_shoulder]))
    yaw = np.degrees(np.unwrap(yaw))
    hand = np.asarray(reach)
    before = sample <= hit
    after = sample >= hit
    return dict(
      chest_world_yaw_prep_deg=float(np.ptp(yaw[before])),
      chest_world_yaw_follow_deg=float(np.ptp(yaw[after])),
      free_wrist_fore_aft_prep_m=float(np.ptp(hand[before, 0])),
      free_wrist_fore_aft_follow_m=float(np.ptp(hand[after, 0])),
    )

  def optimize_body(self, base, info, rng):
    tail_t = np.arange(len(base), round(2.7 / self.dt)) * self.dt
    tail = self.jump.controls(self.court.ready, tail_t)

    def rollout(controls, full):
      if full:
        controls = np.concatenate(
          (controls, np.broadcast_to(tail, (len(controls), *tail.shape))), axis=1
        )
      else:
        controls = controls[:, : round(1.04 / self.dt)]
      return self.pool.rollout(self.model, self.work, self.initial, controls)

    st, sig = rollout(base[None], True)
    baseline = self.kinematics(st[0, : len(base)], sig[0, : len(base)])
    if baseline is None:
      return base, dict(info, body_control="baseline_without_contact")
    baseline.update(self.spatial_kinematics(st[0, : len(base)], sig[0, : len(base)]))
    baseline_valid = bool(self.score(st, sig, check_landing=True)[0] > 500)
    # Preserve pace on the same feed and require both pre-impact excursions.
    speed_floor = min(baseline["speed_mps"] * 0.92, 25.0)

    def merit(row):
      if row is None:
        return -1000.0
      return (
        min(row["free_shoulder_pitch_prep_deg"], 75) * 0.15
        + min(row["waist_yaw_prep_deg"], 28) * 0.4
        + min(row["waist_yaw_follow_deg"], 20) * 0.12
        + 0.6 * row["speed_mps"]
        - 9 * max(speed_floor - row["speed_mps"], 0)
        - 14 * max(0.75 - row["downward_deg"], 0)
      )

    low = [0.28, 0.06, 0.08, 0.28, 0.18, -0.035]
    high = [1.5, 0.75, 0.85, 0.62, 1.1, 0.05]
    center = np.array([0.85, 0.28, 0.43, 0.445, 0.67, 0.0])
    spread = np.array([0.36, 0.19, 0.24, 0.105, 0.35, 0.022])
    archive = {}
    for generation in range(self.body_rounds):
      draws = (
        rng.uniform(low, high, (self.body_samples, 6))
        if generation == 0
        else np.clip(
          center + rng.normal(size=(self.body_samples, 6)) * spread, low, high
        )
      )
      # Include early unloading for high swing impulses and lighter balanced strokes.
      params = np.vstack(
        [
          draws,
          center,
          [0.5, 0.12, 0.35, 0.33, 0.45, 0.015],
          [1.0, 0.22, 0.4, 0.35, 0.46, 0.025],
        ]
      )
      st, sig = rollout(self.body_commands(base, params), False)
      flight = self.score(st, sig)
      scores = []
      for j in range(len(params)):
        row = self.kinematics(st[j, : len(base)], sig[j, : len(base)])
        scores.append(merit(row) + flight[j])
      ranked = np.argsort(scores)[::-1][:8]
      for j in ranked:
        archive[tuple(params[j])] = scores[j]
      top = params[ranked[:4]]
      center = 0.6 * top[0] + 0.4 * top.mean(0)
      spread = np.maximum(spread * 0.65, top.std(0))
    best = base
    best_row = baseline
    best_p = None
    best_merit = -np.inf
    pool = np.asarray(sorted(archive, key=archive.get, reverse=True)[:18])
    for group in np.array_split(pool, max(1, (len(pool) + 5) // 6)):
      cmds = self.body_commands(base, group)
      st, sig = rollout(cmds, True)
      legal = self.score(st, sig, check_landing=True) > 500
      for j in np.flatnonzero(legal):
        row = self.kinematics(st[j, : len(base)], sig[j, : len(base)])
        feasible = (
          row["speed_mps"] >= speed_floor
          and row["downward_deg"] >= 0.75
          and row["free_shoulder_pitch_prep_deg"]
          >= baseline["free_shoulder_pitch_prep_deg"] + 12
          and row["waist_yaw_prep_deg"] >= baseline["waist_yaw_prep_deg"] + 3
        )
        if feasible and merit(row) > best_merit:
          best_merit = merit(row)
          best = cmds[j].copy()
          best_row = row
          best_p = group[j].tolist()
    # Starting with the validated stroke, check a second, shorter counter-arm
    # motion timed to takeoff. Late perturbations are assessed on the same live feed.
    limits = self.model.actuator_ctrlrange[self.body_a]
    time = np.arange(len(base)) * self.dt
    air_winner = None
    air_base = best.copy()
    centered = ease((time - (self.horizon - 0.235)) / 0.065)
    for group in np.array_split(
      rng.uniform([0.22, 0.05, 0.045], [1.1, 0.33, 0.13], (40, 3)), 5
    ):
      batch = []
      for arm, yaw, width in group:
        phase = centered * (1 - ease((time - (self.horizon - width - 0.06)) / 0.085))
        offsets = np.array(
          [
            -arm * phase,
            -0.24 * self.body_mirror * arm * phase,
            0.32 * arm * phase,
            self.body_mirror * yaw * phase,
            -0.85 * self.body_mirror * yaw * phase,
          ]
        ).T
        cmd = air_base.copy()
        cmd[:, self.body_a] = np.clip(cmd[:, self.body_a] + offsets, *limits.T)
        batch.append(cmd)
      st, sig = rollout(np.asarray(batch), True)
      for j in np.flatnonzero(self.score(st, sig, check_landing=True) > 500):
        row = self.kinematics(st[j, : len(base)], sig[j, : len(base)])
        if (
          row["speed_mps"] >= speed_floor
          and row["downward_deg"] >= 0.75
          and row["free_shoulder_pitch_prep_deg"]
          >= baseline["free_shoulder_pitch_prep_deg"] + 12
          and row["waist_yaw_prep_deg"] >= baseline["waist_yaw_prep_deg"] + 3
          and row["free_shoulder_last_150ms_deg"]
          > best_row["free_shoulder_last_150ms_deg"] + 2
        ):
          best = batch[j].copy()
          best_row = row
          air_winner = group[j].tolist()
    # Phase-lock the finish to the observed release in the candidate dynamics.
    # Once the cork is free, the waist can continue turning without perturbing
    # its flight. A fresh full-horizon rollout still rejects falls or a second hit.
    follow_base = best.copy()
    phase = ease((time - best_row["release_s"] - 0.004) / 0.095) * (
      1 - ease((time - 0.84) / 0.24)
    )
    follow_winner = None

    def after_score(row):
      return min(65, row["free_shoulder_pitch_follow_deg"]) + 1.6 * min(
        33, row["waist_yaw_follow_deg"]
      )

    for group in np.array_split(rng.uniform([0.30, 0.12], [1.30, 0.67], (32, 2)), 4):
      batch = []
      for arm, yaw in group:
        offsets = np.array(
          [
            arm * phase,
            0.26 * self.body_mirror * arm * phase,
            0.32 * arm * phase,
            -self.body_mirror * yaw * phase,
            0.35 * self.body_mirror * yaw * phase,
          ]
        ).T
        cmd = follow_base.copy()
        cmd[:, self.body_a] = np.clip(cmd[:, self.body_a] + offsets, *limits.T)
        batch.append(cmd)
      st, sig = rollout(np.asarray(batch), True)
      for j in np.flatnonzero(self.score(st, sig, check_landing=True) > 500):
        row = self.kinematics(st[j, : len(base)], sig[j, : len(base)])
        if (
          row["speed_mps"] >= speed_floor
          and row["downward_deg"] >= 0.75
          and after_score(row) > after_score(best_row) + 0.05
        ):
          best = batch[j].copy()
          best_row = row
          follow_winner = group[j].tolist()
    label = (
      "verified_free_arm_and_waist"
      if best_p or air_winner
      else "verified_follow_through_only"
      if follow_winner
      else "baseline_fallback"
    )
    state, signal = rollout(best[None], True)
    best_row.update(
      self.spatial_kinematics(state[0, : len(best)], signal[0, : len(best)])
    )
    contacts = signal[0, : len(best), self.touch] > 0
    onsets = np.flatnonzero(contacts & ~np.r_[False, contacts[:-1]])
    final_info = dict(
      info,
      contact_count_during_stroke=len(onsets),
      actual_pelvis_depth_at_impact_m=float(abs(state[0, onsets[0], self.root]))
      if len(onsets)
      else None,
      projected_valid=bool(self.score(state, signal, check_landing=True)[0] > 500),
    )
    return best, dict(
      final_info,
      body_control=label,
      body_air_parameters=air_winner,
      body_follow_parameters=follow_winner,
      body_parameters=best_p,
      baseline_kinematics=baseline,
      body_kinematics=best_row,
      baseline_projected_valid=baseline_valid,
      body_landing_rollouts=len(pool) + 72,
    )

  def plan(self, data, rng=None, iterations=None, **kwargs):
    ctrl, info = super().plan(data, rng, iterations, **kwargs)
    return self.optimize_body(ctrl, info, np.random.default_rng(57901))


def main():
  from supermimic.scripts.check_badminton_jump import trial

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--seed", type=int, default=97542)
  parser.add_argument("--workers", type=int, default=7)
  parser.add_argument("--samples", type=int, default=32)
  parser.add_argument("--rounds", type=int, default=3)
  parser.add_argument("--out", type=Path, default=RESULT_DIR / "body_smash.json")
  args = parser.parse_args()
  torch.set_num_threads(1)
  saved = torch.load(MODEL_DIR / "smash.pt", map_location="cpu", weights_only=True)
  actor = StrikeActor().eval()
  actor.load_state_dict(saved["actor"])
  bias = np.load(MODEL_DIR / "robust_actions.npy")
  with select_net("bwf"):
    court = CooperativeCourt(hands=("left", "right"))
    shift = attack_position(court, 4.5)
    p = BodySmash(
      court,
      0,
      actor,
      bias,
      args.workers,
      rounds=5,
      samples=32,
      checkpoint=RESULT_DIR / "backcourt" / "rear_motor.json",
    )
    p.jump = HighJump.load(court, 0, FAST_DIR / "high_jump_initial.json")
    p.horizon = 0.638
    p.refine = True
    p.body_samples = args.samples
    p.body_rounds = args.rounds
    try:
      r, _ = trial(
        court, p, args.seed, 0, False, feed_translation=[shift - 0.02, 0, 0.26]
      )
      cross = r.get("crossing")
      if cross:
        _, y, z = cross["position"]
        r["segmented_net_clearance_m"] = z - p.cork_radius - net_top(y, True)
      args.out.parent.mkdir(exist_ok=True, parents=True)
      args.out.write_text(json.dumps(r, indent=2) + "\n")
      print(
        r["planning"]["body_control"],
        r["valid_airborne_downward_return"],
        r["planning"]["baseline_kinematics"],
        r["planning"]["body_kinematics"],
        flush=True,
      )
    finally:
      p.close()


if __name__ == "__main__":
  main()
