"""Handed, contact-timed motor wind-up and follow-through for a free-base rally."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .athletes import FAMILIES
from .footwork import WEIGHTS
from .scene import PHYSICS_DT, SIDES

MOTION = WEIGHTS.parent / "athletes_motion" / "motion.pt"
CHANNELS = (
  "shoulder_pitch",
  "shoulder_roll",
  "shoulder_yaw",
  "elbow",
  "wrist_roll",
  "wrist_pitch",
  "wrist_yaw",
  "waist_yaw",
  "waist_pitch",
  "offhand_shoulder_pitch",
  "waist_roll",
)


def ease(x):
  u = np.clip(x, 0.0, 1.0)
  return u * u * (3.0 - 2.0 * u)


def weights(phase, elapsed, guard=0.09):
  """Compact envelopes leave the planned impact face and velocity free."""
  phase_back = phase + guard - 0.09
  back = (
    ease((phase_back + 0.55) / 0.16)
    * (1.0 - ease((phase_back + 0.26) / 0.17))
    * ease(elapsed / 0.10)
  )
  finish = ease((phase - 0.033) / 0.095) * (1.0 - ease((phase - 0.175) / 0.180))
  return back, finish


class ExpressiveSwingMatch:
  def __init__(self, *args, **kwargs):
    self.swing_baked = False
    super().__init__(*args, **kwargs)
    self.swing_samples = []
    self.sample_swing()

  def sample_swing(self):
    pl = self.court.planner
    obs = []
    for side in (0, 1):
      x = (
        self.data.site_xpos[pl.arms[side].site]
        - self.data.xpos[self.court.pelves[side]]
      )
      obs.extend(np.r_[self.data.qpos[pl.swing_joints[side]], x].tolist())
    self.swing_samples.append([round(self.data.time - self.start, 5), *obs])

  def step(self, ctrl):
    pl = self.court.planner
    if not self.swing_baked and pl.swing_scale and self.court.jump_side is None:
      # Prepare() applies the gait after IK and reuses the command buffer. Work
      # on a copy after both operations, so wrist/waist offsets neither vanish
      # nor accumulate across the repeated 0.5 ms steps.
      ctrl = ctrl.copy()
      pl.add_swing(ctrl, self.data.time, pl.side)
    n = len(self.strokes)
    super().step(ctrl)
    if len(self.strokes) > n:
      side = SIDES.index(self.strokes[-1]["side"])
      pl.swing_contact[side] = self.data.time
    if self.steps % 20 == 0:
      self.sample_swing()

  def run(self, controls):
    self.swing_baked = True
    try:
      return super().run(controls)
    finally:
      self.swing_baked = False

  def motion_report(self):
    result = super().motion_report()
    result["swing_channels"] = list(CHANNELS) + [
      "racket_rel_x_m",
      "racket_rel_y_m",
      "racket_rel_z_m",
    ]
    result["swing_sample_hz"] = 100
    result["swing_trace"] = self.swing_samples
    result["measured_swings"] = measure(self.swing_samples, self.strokes)
    return result


def measure(trace, strokes):
  data = np.asarray(trace)
  time = data[:, 0]
  obs = data[:, 1:].reshape(len(time), 2, -1)
  result = []
  for i, stroke in enumerate(strokes):
    side = SIDES.index(stroke["side"])
    t = stroke["time"]
    row = dict(
      stroke=i + 1,
      side=stroke["side"],
      family=stroke.get("intent", {}).get("family"),
      time_s=t,
    )
    # Drop incomplete end windows rather than understating their range.
    for label, lo, hi in [
      ("pre", -0.38, 0.0),
      ("follow", 0.0, 0.26),
      ("total", -0.38, 0.26),
    ]:
      if t + lo < time[0] - 0.006 or t + hi > time[-1] + 0.006:
        continue
      segment = obs[(time >= t + lo) & (time <= t + hi), side]
      if len(segment) < 3:
        continue
      q = segment[:, :-3]
      extent = np.rad2deg(np.ptp(q, axis=0))
      xyz = segment[:, -3:]
      row[label] = dict(
        elbow_rom_deg=float(extent[3]),
        forearm_roll_rom_deg=float(extent[4]),
        wrist_pitch_rom_deg=float(extent[5]),
        wrist_yaw_rom_deg=float(extent[6]),
        waist_yaw_rom_deg=float(extent[7]),
        shoulder_yaw_rom_deg=float(extent[2]),
        racket_relative_path_m=float(
          np.linalg.norm(np.diff(xyz, axis=0), axis=-1).sum()
        ),
        wrist_joint_path_deg=float(
          np.linalg.norm(np.diff(np.rad2deg(q[:, 4:7]), axis=0), axis=1).sum()
        ),
      )
    result.append(row)
  return result


class ExpressiveSwing:
  """Mixin for MovingStrokePlanner-derived controllers; use before the base class."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.swing_prior = None
    self.swing_prior_sha256 = None
    self.swing_sources = []
    self.swing_scale = 0.0
    self.swing_metered = False
    self.swing_guard = 0.09
    self.swing_contact = np.full(2, -100.0)
    self.swing_start = np.full(2, -100.0)
    self.swing_eta = np.full(2, -100.0)
    self.swing_clock = 0.0
    self.swing_axes = []
    self.swing_joints = []
    self.swing_bounds = []
    self.swing_shape = np.zeros((2, 2, len(CHANNELS)))
    # Keep the two court-end views pooled. Their monocular elbow flexion and
    # wrist height can scale a movement; they cannot identify forearm rotation.
    self.swing_prototypes = (
      torch.load(MOTION, map_location="cpu", weights_only=True)["centres"]
      .mean(1)
      .numpy()
    )
    for i, side in enumerate(SIDES):
      hand = self.court.hands[i]
      other = "right" if hand == "left" else "left"
      names = [
        *(hand + "_" + a for a in CHANNELS[:7]),
        "waist_yaw",
        "waist_pitch",
        other + "_shoulder_pitch",
        "waist_roll",
      ]
      joints = np.array([self.model.joint(f"{side}/{name}_joint").id for name in names])
      idx = np.array([self.model.actuator(f"{side}/{name}_joint").id for name in names])
      self.swing_axes.append(idx)
      self.swing_joints.append(self.model.jnt_qposadr[joints])
      self.swing_bounds.append(self.model.actuator_ctrlrange[idx].T)
    parent = self.court.match_class
    if not issubclass(parent, ExpressiveSwingMatch):
      self.court.match_class = type(
        "MeasuredSwingMatch", (ExpressiveSwingMatch, parent), {}
      )

  def start_turn(self, data, side, previous, rng):
    super().start_turn(data, side, previous, rng)
    self.swing_start[side] = data.time
    self.swing_eta[side] = self.court.arrival_time
    self.swing_clock = data.time
    shot = self.intent
    family = FAMILIES.index(shot.family)
    shape = self.swing_prototypes[side, family]
    elbow_back = np.clip(shape[0, 0] - shape[2, 0], -0.32, 0.50)
    elbow_follow = np.clip(shape[3, 0] - shape[2, 0], -0.32, 0.50)
    wrist_lift = np.clip(shape[2, 4] - shape[0, 4], -0.30, 0.75)
    handed = self.arms[side].handed
    factor = {
      "net": 0.62,
      "block": 0.70,
      "drop": 0.82,
      "drive": 0.94,
      "lift": 1.0,
      "clear": 1.04,
      "smash": 1.03,
    }[shot.family] * np.clip(shot.backswing / 0.185, 0.80, 1.20)
    # Radians in canonical right-handed joint coordinates. G1's wrist_roll
    # is its forearm pronation/supination axis. The signs mirror the racket arm.
    mirror = np.array([1, handed, handed, 1, handed, 1, handed, handed, 1, 1, handed])
    back = np.array(
      [
        0.27,
        -0.10,
        -0.46,
        0.46 + 0.5 * elbow_back,
        0.68,
        0.22,
        0.15,
        -0.22,
        0.07,
        -0.12,
        0.0,
      ]
    )
    follow = np.array(
      [
        -0.29 - 0.14 * wrist_lift,
        0.10,
        0.47,
        -0.38 + 0.40 * elbow_follow,
        -0.65,
        -0.23,
        -0.16,
        0.20,
        -0.065,
        0.11,
        0.0,
      ]
    )
    player = ("lin_dan", "lee_chong_wei")[side]
    source = dict(player=player, family=shot.family, source="athletes_motion")
    if self.swing_prior is not None:
      values = self.swing_prior.amplitude(player, shot.family)
      if values is not None:
        curve = self.swing_prior.target(player, shot.family, [0.0, 0.5, 1.0])["median"]
        amplitude = values["median"]
        # The publisher's wrist-speed peak is only an action landmark. Obtain
        # relative pre/post joint excursions, retaining contact timing from the
        # physical planner. Monocular tilt informs lateral roll, never axial yaw.
        bend = np.deg2rad(np.clip(amplitude["elbow_range_deg"], 12, 80))
        elbow = np.deg2rad(
          np.clip(curve["elbow_flex_deg"] - curve["elbow_flex_deg"][1], -50, 50)
        )
        out = np.clip(
          curve["wrist_out_torsos"] - curve["wrist_out_torsos"][1], -1.2, 1.2
        )
        up = np.clip(curve["wrist_up_torsos"] - curve["wrist_up_torsos"][1], -1.2, 1.2)
        roll = np.deg2rad(
          np.clip(curve["torso_out_tilt_deg"] - curve["torso_out_tilt_deg"][1], -18, 18)
        )
        # The arm's relative spread is transferable; an image-space elbow or
        # wrist cannot supply the G1's forearm axial rotation or racket normal.
        back[3], follow[3] = (
          0.53 * bend + 0.28 * elbow[0],
          -0.46 * bend + 0.24 * elbow[2],
        )
        back[2] += 0.16 * out[0]
        follow[2] += 0.16 * out[2]
        back[0] -= 0.14 * up[0]
        follow[0] -= 0.14 * up[2]
        back[10], follow[10] = 0.55 * roll[0], 0.55 * roll[2]
        back *= np.clip(0.8 + 0.18 * amplitude["pre_peak_path_torsos"], 0.82, 1.15)
        follow *= np.clip(0.8 + 0.18 * amplitude["post_peak_path_torsos"], 0.82, 1.15)
        source.update(
          source="named_action_windows",
          windows=values["windows"],
          fixtures=values["fixtures"],
        )
    available = float(self.swing_eta[side] - data.time)
    distance = float(
      np.linalg.norm(
        self.interception[:2]
        - (data.xpos[self.court.pelves[side], :2] + self._pelvis_offset(side))
      )
    )
    room = 1.0
    if self.swing_metered:
      # A short incoming stroke or an emergency reach uses the ordinary
      # compact racket stroke. Longer wind-up is possible on a settled base.
      room = float(ease((available - 0.72) / 0.22) * ease((0.72 - distance) / 0.35))
    source.update(room=room, time_to_intercept_s=available, required_shift_m=distance)
    self.swing_sources.append(source)
    self.swing_shape[side] = room * factor * np.stack((back, follow)) * mirror

  def set_swing_prior(self, path):
    from .swing_shape import SwingShapePrior

    raw = Path(path).read_bytes()
    self.swing_prior = SwingShapePrior(json.loads(raw))
    self.swing_prior_sha256 = hashlib.sha256(raw).hexdigest()

  def arm_preparation(self, data, side, flight, point, incoming, hint):
    result = super().arm_preparation(data, side, flight, point, incoming, hint)
    self.swing_eta[side] = data.time + flight
    self.swing_clock = data.time
    return result

  def add_swing(self, commands, clock, actor, actor_phase=None):
    for side in (0, 1):
      if actor == side:
        phase = clock - self.swing_eta[side] if actor_phase is None else actor_phase
        back, finish = weights(phase, clock - self.swing_start[side], self.swing_guard)
      else:
        phase = clock - self.swing_contact[side]
        back = 0.0
        _, finish = weights(phase, phase + 1)
      if np.all(back == 0) and np.all(finish == 0):
        continue
      offset = (
        np.asarray(back)[..., None] * self.swing_shape[side, 0]
        + np.asarray(finish)[..., None] * self.swing_shape[side, 1]
      )
      idx = self.swing_axes[side]
      low, high = self.swing_bounds[side]
      current = commands[..., idx]
      commands[..., idx] = np.where(
        offset != 0, np.clip(current + self.swing_scale * offset, low, high), current
      )

  def controls(self, side, basis, params, time_to_hit):
    command = super().controls(side, basis, params, time_to_hit)
    if self.swing_scale:
      elapsed = np.arange(command.shape[1]) * PHYSICS_DT
      self.add_swing(command, self.swing_clock + elapsed, side, elapsed - time_to_hit)
    return command
