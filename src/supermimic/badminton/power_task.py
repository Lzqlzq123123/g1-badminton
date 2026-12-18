"""Batched physical pursuit, jumping, racket impact and recovery on a G1 court."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor.sensor import Sensor, SensorCfg

from .curved_net import curved_model, field_profile
from .footwork import JOINTS
from .scene import (
  HALF_LENGTH,
  HALF_WIDTH,
  NET_HALF_WIDTH,
  NET_HEIGHT,
  POST_HEIGHT,
  READY_X,
  SIDES,
  make_scene_cfg,
)
from .task import make_env_cfg

SKILLS = ("footwork", "jump", "smash", "recover", "all", "rally")
NAMES = tuple(f"{joint}_joint" for joint in JOINTS)
# Per-player integrator state, event counts and measured physical quantities.
FIELDS = (
  "left_contact",
  "right_contact",
  "left_clearance",
  "right_clearance",
  "supported_s",
  "armed",
  "air_s",
  "in_jump",
  "takeoffs",
  "landings",
  "prev_face",
  "hits",
  "air_hits",
  "pending",
  "air_hit_jump",
  "smash_release",
  "released",
  "legal_returns",
  "smash_crossings",
  "smash_landed_in",
  "smash_recoveries",
  "crossed",
  "recovery_paid",
  "last_landed_jump",
  "release_speed",
  "release_vz",
  "net_height",
  "net_speed",
  "net_vz",
  "max_clearance",
  "peak_pelvis_speed",
  "goal_x",
  "goal_y",
  "eta",
  "approach_distance",
  "fast_arrivals",
  "speed_to_goal",
  "rack_distance",
  "upright",
  "root_z",
  "last_root_x",
  "last_root_y",
  "fallen",
  "shot_id",
  "peak_air_s",
  "smash_grounded",
  "hit_clearance",
  "net_lateral",
  "peak_toward_speed",
  "power_smash_crossings",
  "complete_smash_recoveries",
  "hit_x",
  "hit_y",
  "hit_z",
)
(
  LFOOT,
  RFOOT,
  LCLEAR,
  RCLEAR,
  SUPPORT,
  ARMED,
  AIR,
  INJUMP,
  JUMPS,
  LANDS,
  PREVFACE,
  HITS,
  AIRHITS,
  PENDING,
  HITJUMP,
  SMASH,
  RELEASED,
  RETURNS,
  SMASHES,
  INBOUNDS,
  RECOVERIES,
  CROSSED,
  PAID,
  LANDED_ID,
  SPEED,
  VZ,
  NETZ,
  NETSPEED,
  NETVZ,
  CLEARMAX,
  PEAKSPEED,
  GX,
  GY,
  ETA,
  PROGRESS,
  ARRIVALS,
  TOWARD,
  RACKDIST,
  UP,
  HEIGHT,
  OLDX,
  OLDY,
  FALL,
  SHOTID,
  PEAKAIR,
  GOODFLOOR,
  HITCLEAR,
  NETY,
  APPROACH_SPEED,
  POWERSMASHES,
  COMPLETE,
  HITX,
  HITY,
  HITZ,
) = [wp.constant(i) for i in range(len(FIELDS))]
IDX = {name: i for i, name in enumerate(FIELDS)}
EVENTS = (
  "fast_arrivals",
  "takeoffs",
  "hits",
  "air_hits",
  "landings",
  "legal_returns",
  "smash_crossings",
  "smash_landed_in",
  "smash_recoveries",
  "power_smash_crossings",
  "complete_smash_recoveries",
)
# Court state: receiver, dead, time, previous cork xyz, awaiting net crossing,
# time elapsed after end, globally unique stroke counter, current stroke owner,
# actual floor-contact latch (an illegal rally still physically falls to the floor).
# 11 winner (side+1), 12 first terminal reason, 13:16 terminal cork xyz,
# 16 tape touched since this shot. Zero winner is unscored.
_COURT_SIZE = 17


@wp.kernel
def _measure(
  qpos: wp.array2d(dtype=float),
  qvel: wp.array2d(dtype=float),
  sensors: wp.array2d(dtype=float),
  geompos: wp.array2d(dtype=wp.vec3),
  geomrot: wp.array2d(dtype=wp.mat33),
  sites: wp.array2d(dtype=wp.vec3),
  indices: wp.array2d(dtype=int),
  footshape: wp.array2d(dtype=wp.vec2),
  ballq: int,
  ballv: int,
  all_touch: int,
  net_touch: int,
  floor_touch: int,
  players: int,
  duel: int,
  dt: float,
  tape: float,
  tape_rise: float,
  tape_half_width: float,
  court_half_width: float,
  court_half_length: float,
  court: wp.array2d(dtype=float),
  s: wp.array3d(dtype=float),
):
  n = wp.tid()
  expected = int(court[n, 0])
  dead = court[n, 1] > 0.5
  px = qpos[n, ballq]
  py = qpos[n, ballq + 1]
  pz = qpos[n, ballq + 2]
  vel = wp.vec3(qvel[n, ballv], qvel[n, ballv + 1], qvel[n, ballv + 2])
  speed = wp.length(vel)
  previous_x = court[n, 3]
  direction = float(2 * expected - 1)
  crosses = court[n, 6] > 0.5 and direction * previous_x <= 0.0 and direction * px > 0.0
  net_contact = sensors[n, net_touch] > 0.0
  floor = sensors[n, floor_touch] > 0.0
  face_seen = bool(False)
  face_count = int(0)
  contact_owner = int(-1)
  contact_count = int(0)
  for i in range(players):
    if sensors[n, indices[i, 3]] > 0.0:
      face_seen = True
      face_count += 1
    if duel and sensors[n, indices[i, 21]] > 0.0:
      contact_owner = i
      contact_count += 1
  other_contact = (
    sensors[n, all_touch] > 0.0 and not face_seen and not floor and not net_contact
  )
  invalid = (net_contact and not duel) or other_contact or (duel and face_count > 1)
  failed_crossing = bool(False)
  bad_face = int(-1)
  fall_owner = int(-1)
  fall_count = int(0)
  previous_owner = int(court[n, 9])
  if net_contact and not dead:
    court[n, 16] = 1.0
  if crosses and not dead:
    f = wp.clamp(-previous_x / (px - previous_x), 0.0, 1.0)
    z = wp.lerp(court[n, 5], pz, f)
    y = wp.lerp(court[n, 4], py, f)
    # Eight linear sections exactly match the finite convex collision panels.
    u = wp.abs(y) * 4.0 / tape_half_width
    section = wp.floor(u)
    local_top = tape + tape_rise / 16.0 * (
      section * section + (u - section) * (2.0 * section + 1.0)
    )
    good = z - 0.013 > local_top and wp.abs(y) <= tape_half_width and not invalid
    if good:
      court[n, 6] = 0.0
      owner = int(court[n, 9])
      if owner >= 0 and owner < players:
        s[n, owner, RETURNS] += 1.0
        s[n, owner, NETZ] = z
        s[n, owner, NETY] = y
        s[n, owner, NETSPEED] = speed
        s[n, owner, NETVZ] = vel[2]
        s[n, owner, CROSSED] = 1.0
        if (
          s[n, owner, SMASH] > 0.5
          and direction * vel[0] >= 4.0
          and speed >= 5.0
          and vel[2] <= -0.5
        ):
          s[n, owner, SMASHES] += 1.0
          s[n, owner, CROSSED] = 2.0
          if s[n, owner, SPEED] >= 15.0 and s[n, owner, VZ] <= -1.5:
            s[n, owner, POWERSMASHES] += 1.0
    else:
      invalid = True
      failed_crossing = True
  for i in range(players):
    facing = float(1 - 2 * i)
    root = indices[i, 0]
    rv = indices[i, 1]
    rx = qpos[n, root]
    ry = qpos[n, root + 1]
    rz = qpos[n, root + 2]
    upright = 1.0 - 2.0 * (
      qpos[n, root + 4] * qpos[n, root + 4] + qpos[n, root + 5] * qpos[n, root + 5]
    )
    s[n, i, UP] = upright
    s[n, i, HEIGHT] = rz
    left = sensors[n, indices[i, 4]] > 0.0
    right = sensors[n, indices[i, 5]] > 0.0
    s[n, i, LFOOT] = float(left)
    s[n, i, RFOOT] = float(right)
    for leg in range(2):
      clearance = float(100.0)
      for k in range(7):
        at = leg * 7 + k
        geom = indices[i, 6 + at]
        shape = footshape[i, at]
        sole = (
          geompos[n, geom][2] - shape[0] - shape[1] * wp.abs(geomrot[n, geom][2, 2])
        )
        clearance = wp.min(clearance, sole)
      s[n, i, LCLEAR + leg] = clearance
    gap = wp.min(s[n, i, LCLEAR], s[n, i, RCLEAR])
    if left and right and upright > 0.90 and rz > 0.55:
      s[n, i, SUPPORT] += dt
    else:
      s[n, i, SUPPORT] = 0.0
    if s[n, i, SUPPORT] >= 0.025 and s[n, i, INJUMP] < 0.5:
      s[n, i, ARMED] = 1.0
    both_air = (
      not left and not right and gap > 0.01 and s[n, i, FALL] < 0.5 and upright > 0.7
    )
    if both_air:
      s[n, i, AIR] += dt
      s[n, i, CLEARMAX] = wp.max(s[n, i, CLEARMAX], gap)
      s[n, i, PEAKAIR] = wp.max(s[n, i, PEAKAIR], s[n, i, AIR])
    else:
      s[n, i, AIR] = 0.0
    if s[n, i, AIR] >= 0.025 and s[n, i, ARMED] > 0.5 and s[n, i, INJUMP] < 0.5:
      s[n, i, JUMPS] += 1.0
      s[n, i, INJUMP] = 1.0
      s[n, i, ARMED] = 0.0
    if (
      s[n, i, INJUMP] > 0.5
      and s[n, i, SUPPORT] >= 0.12
      and s[n, i, FALL] < 0.5
      and wp.abs(qvel[n, rv + 2]) < 0.45
    ):
      s[n, i, LANDS] += 1.0
      s[n, i, LANDED_ID] = s[n, i, JUMPS]
      s[n, i, INJUMP] = 0.0
      s[n, i, ARMED] = 1.0
    face = sensors[n, indices[i, 3]] > 0.0
    if face and s[n, i, PREVFACE] < 0.5 and not dead:
      if (
        i == expected
        and court[n, 6] < 0.5
        and facing * px < 0.0
        and not floor
        and not invalid
      ):
        court[n, 8] += 1.0
        court[n, 9] = float(i)
        s[n, i, SHOTID] = court[n, 8]
        s[n, i, HITS] += 1.0
        s[n, i, HITX] = px
        s[n, i, HITY] = py
        s[n, i, HITZ] = pz
        court[n, 16] = 0.0
        s[n, i, PENDING] = 1.0
        s[n, i, HITJUMP] = 0.0
        s[n, i, SMASH] = 0.0
        s[n, i, RELEASED] = 0.0
        s[n, i, CROSSED] = 0.0
        s[n, i, GOODFLOOR] = 0.0
        s[n, i, PAID] = 0.0
        s[n, i, HITCLEAR] = gap
        if both_air and s[n, i, INJUMP] > 0.5:
          s[n, i, AIRHITS] += 1.0
          s[n, i, HITJUMP] = s[n, i, JUMPS]
        court[n, 0] = float(1 - i)
        court[n, 6] = 1.0
      else:
        bad_face = i
        invalid = True
    if not face and s[n, i, PREVFACE] > 0.5 and s[n, i, PENDING] > 0.5:
      s[n, i, PENDING] = 0.0
      s[n, i, RELEASED] = 1.0
      s[n, i, SPEED] = speed
      s[n, i, VZ] = vel[2]
      if (
        s[n, i, HITJUMP] > 0.5
        and not invalid
        and not dead
        and facing * vel[0] >= 7.0
        and speed >= 8.0
        and vel[2] <= -0.6
      ):
        s[n, i, SMASH] = 1.0
    s[n, i, PREVFACE] = float(face)
    if (
      floor
      and not dead
      and not invalid
      and int(court[n, 9]) == i
      and s[n, i, CROSSED] > 1.5
      and facing * px > 0.0
      and wp.abs(px) <= court_half_length
      and wp.abs(py) <= court_half_width
    ):
      s[n, i, INBOUNDS] += 1.0
      s[n, i, GOODFLOOR] = 1.0
    if (
      s[n, i, CROSSED] > 1.5
      and s[n, i, PAID] < 0.5
      and s[n, i, LANDED_ID] == s[n, i, HITJUMP]
      and s[n, i, HITJUMP] > 0.5
      and s[n, i, FALL] < 0.5
    ):
      s[n, i, RECOVERIES] += 1.0
      s[n, i, PAID] = 1.0
    if s[n, i, PAID] == 1.0 and s[n, i, GOODFLOOR] > 0.5:
      s[n, i, COMPLETE] += 1.0
      s[n, i, PAID] = 2.0
    if upright < 0.45 or rz < 0.46:
      s[n, i, FALL] = 1.0
      fall_count += 1
      fall_owner = i
    # Closed-loop intercept estimate. The x-plane and lateral offset follow
    # the measured pelvis, with a quadratic drag approximation for lookahead.
    handed = float(indices[i, 20])
    plane = rx + 0.38 * facing
    eta = float(-1.0)
    gx = rx
    gy = ry
    if int(court[n, 0]) == i and not dead and facing * vel[0] < -0.2:
      distance = wp.clamp((plane - px) / vel[0], 0.0, 1.8)
      drag = 0.18 * speed
      eta = wp.clamp(
        (wp.exp(wp.min(drag * distance, 2.0)) - 1.0) / wp.max(drag, 0.001), 0.0, 1.6
      )
      # Attack on the descending branch around racket height. Tracking this
      # estimate also produces longitudinal, rather than solely lateral, runs.
      vz = vel[2]
      dz = pz - 1.65
      vertical_t = wp.clamp(
        (vz + wp.sqrt(wp.max(vz * vz + 19.62 * dz, 0.0))) / 9.81, 0.0, 1.65
      )
      travel_t = wp.log(1.0 + drag * vertical_t) / wp.max(drag, 0.001)
      gx = px + vel[0] * travel_t - 0.38 * facing
      gy = py + vel[1] * travel_t + 0.34 * facing * handed
      gx = -facing * wp.clamp(-facing * gx, 0.5, court_half_length - 0.18)
      gy = wp.clamp(gy, -court_half_width + 0.12, court_half_width - 0.12)
    elif not dead:
      gx = -facing * 3.0
      gy = 0.0
    s[n, i, GX] = gx
    s[n, i, GY] = gy
    s[n, i, ETA] = eta
    dx = gx - rx
    dy = gy - ry
    sep = wp.sqrt(dx * dx + dy * dy)
    speed_xy = wp.sqrt(qvel[n, rv] * qvel[n, rv] + qvel[n, rv + 1] * qvel[n, rv + 1])
    toward = (qvel[n, rv] * dx + qvel[n, rv + 1] * dy) / wp.max(sep, 0.01)
    s[n, i, TOWARD] = toward
    if not dead and int(court[n, 0]) == i and court[n, 2] > 0.0 and upright > 0.7:
      s[n, i, PEAKSPEED] = wp.max(s[n, i, PEAKSPEED], speed_xy)
      s[n, i, APPROACH_SPEED] = wp.max(s[n, i, APPROACH_SPEED], toward)
      progress = ((rx - s[n, i, OLDX]) * dx + (ry - s[n, i, OLDY]) * dy) / wp.max(
        sep, 0.01
      )
      s[n, i, PROGRESS] += wp.clamp(progress, -0.005, 0.005)
      if s[n, i, PROGRESS] > 0.45 and s[n, i, APPROACH_SPEED] > 0.90 and sep < 0.35:
        s[n, i, ARRIVALS] = 1.0
    s[n, i, OLDX] = rx
    s[n, i, OLDY] = ry
    s[n, i, RACKDIST] = wp.length(sites[n, indices[i, 2]] - wp.vec3(px, py, pz))
  if duel and not dead and (invalid or floor or fall_count > 0):
    winner = int(-1)
    reason = int(8)
    if previous_owner < 0 and int(court[n, 9]) < 0:
      reason = 7
    elif face_count > 1 or contact_count > 1:
      reason = 8
    elif other_contact and contact_count == 1:
      winner = 1 - contact_owner
      reason = 5
    elif other_contact:
      reason = 8
    elif failed_crossing:
      winner = 1 - previous_owner
      reason = 3
    elif bad_face >= 0 and not floor:
      winner = 1 - bad_face
      reason = 4
    elif floor:
      owner = int(court[n, 9])
      on_opponent_side = float(1 - 2 * owner) * px > 0.0
      inside = wp.abs(px) <= court_half_length and wp.abs(py) <= court_half_width
      if on_opponent_side and inside and court[n, 6] < 0.5:
        winner = owner
        reason = 1
      else:
        winner = 1 - owner
        reason = 3 if court[n, 16] > 0.5 and court[n, 6] > 0.5 else 2
    elif fall_count == 1:
      winner = 1 - fall_owner
      reason = 6
    court[n, 11] = float(winner + 1)
    court[n, 12] = float(reason)
    court[n, 13] = px
    court[n, 14] = py
    court[n, 15] = pz
    court[n, 1] = 1.0
  if floor:
    court[n, 10] = 1.0
  if invalid or floor:
    court[n, 1] = 1.0
  if court[n, 1] > 0.5:
    court[n, 7] += dt
  court[n, 2] += dt
  court[n, 3] = px
  court[n, 4] = py
  court[n, 5] = pz


@dataclass
class PowerSensorCfg(SensorCfg):
  hands: tuple[str, ...]
  duel_rules: bool = False

  def build(self):
    return PowerSensor(self.hands, self.duel_rules)


class PowerSensor(Sensor):
  def __init__(self, hands, duel_rules=False):
    super().__init__()
    self.hands = hands
    self.players = len(hands)
    self.duel_rules = duel_rules

  def edit_spec(self, spec, entities):
    for s in SIDES[: self.players]:
      if self.duel_rules:
        spec.add_sensor(
          name=f"{s}_shuttle_subtree",
          type=mujoco.mjtSensor.mjSENS_CONTACT,
          objtype=mujoco.mjtObj.mjOBJ_GEOM,
          objname="shuttle/cork",
          reftype=mujoco.mjtObj.mjOBJ_XBODY,
          refname=f"{s}/pelvis",
          intprm=[1, 0, 1],
        )
      for leg in ("left", "right"):
        spec.add_sensor(
          name=f"{s}_{leg}_sole",
          type=mujoco.mjtSensor.mjSENS_CONTACT,
          objtype=mujoco.mjtObj.mjOBJ_BODY,
          objname=f"{s}/{leg}_ankle_roll_link",
          reftype=mujoco.mjtObj.mjOBJ_GEOM,
          refname="floor",
          intprm=[1, 0, 1],
        )

  def initialize(self, mj_model, model, data, device):
    self.device = device
    self.mj_model = mj_model
    curved = curved_model(mj_model)
    self.tape_rise = POST_HEIGHT - NET_HEIGHT if curved else 0.0
    self.tape_half_width = NET_HALF_WIDTH if curved else HALF_WIDTH
    n = data.qpos.shape[0]
    self.values = torch.zeros(n, self.players, len(FIELDS), device=device)
    self.court = torch.zeros(n, _COURT_SIZE, device=device)
    self.last_court = torch.zeros_like(self.court)
    self.skills = torch.zeros(n, dtype=torch.long, device=device)
    self.player_rewards = torch.zeros(n, self.players, device=device)
    self.last_values = torch.zeros_like(self.values)
    self.last_metrics = {
      name: self.last_values[:, :, i] for i, name in enumerate(FIELDS)
    }
    self.metrics = {name: self.values[:, :, i] for i, name in enumerate(FIELDS)}
    self.reward_components = {}
    self.poses = []
    self.dofs = []
    self.rootq = []
    self.rootv = []
    self.ready = []
    self.sweet = []
    self.pelvis_body = []
    table = []
    shape = []
    for i, side in enumerate(SIDES[: self.players]):
      j = mj_model.joint(f"{side}/floating_base_joint")
      q = int(j.qposadr[0])
      v = int(j.dofadr[0])
      site = mj_model.site(f"{side}/sweet_spot").id
      foot = [
        mj_model.geom(f"{side}/{leg}_foot{k}_collision").id
        for leg in ("left", "right")
        for k in range(1, 8)
      ]
      table.append(
        [
          q,
          v,
          site,
          *[
            int(mj_model.sensor(tag).adr[0])
            for tag in (side + "_contact", side + "_left_sole", side + "_right_sole")
          ],
          *foot,
          -1 if self.hands[i] == "left" else 1,
          int(mj_model.sensor(f"{side}_shuttle_subtree").adr[0])
          if self.duel_rules
          else 0,
        ]
      )
      shape.append(mj_model.geom_size[foot, :2].copy())
      joints = [mj_model.joint(f"{side}/{name}").id for name in NAMES]
      self.poses.append(
        torch.as_tensor(mj_model.jnt_qposadr[joints].copy(), device=device).long()
      )
      self.dofs.append(
        torch.as_tensor(mj_model.jnt_dofadr[joints].copy(), device=device).long()
      )
      self.ready.append(
        torch.as_tensor(
          mj_model.key_qpos[0, mj_model.jnt_qposadr[joints]].copy(),
          device=device,
          dtype=torch.float32,
        ).expand(n, -1)
      )
      self.rootq.append(q)
      self.rootv.append(v)
      self.sweet.append(site)
      self.pelvis_body.append(mj_model.body(f"{side}/pelvis").id)
    self._ids = wp.array(np.array(table, np.int32), device=device, dtype=int)
    self._shape = wp.array(np.array(shape, np.float32), device=device, dtype=wp.vec2)
    self.ballq = int(mj_model.joint("shuttle/root").qposadr[0])
    self.ballv = int(mj_model.joint("shuttle/root").dofadr[0])
    self._args = [
      getattr(data, k).wp_array
      for k in ("qpos", "qvel", "sensordata", "geom_xpos", "geom_xmat", "site_xpos")
    ]
    self._args += [
      self._ids,
      self._shape,
      self.ballq,
      self.ballv,
      *[int(mj_model.sensor(k + "_contact").adr[0]) for k in ("any", "net", "floor")],
      self.players,
      int(self.duel_rules),
    ]
    self._court_wp = wp.from_torch(self.court)
    self._values_wp = wp.from_torch(self.values)

  def update(self, dt):
    super().update(dt)
    wp.launch(
      _measure,
      dim=self.court.shape[0],
      inputs=self._args
      + [
        dt,
        NET_HEIGHT,
        self.tape_rise,
        self.tape_half_width,
        HALF_WIDTH,
        HALF_LENGTH,
        self._court_wp,
        self._values_wp,
      ],
      device=self.device,
    )

  def reset(self, env_ids=None):
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self.values[ids] = 0
    self.court[ids] = 0
    self.court[ids, 9] = -1
    # last_values, player_rewards, and reward_components belong to the terminal
    # transition; the on-policy learner must be able to read them after auto-reset.

  def _compute_data(self):
    return self


def power_motor_state(env, side):
  """Live named-motor observations; world coordinates use each court's origin."""
  if isinstance(side, str):
    side = SIDES.index(side)
  s = env.scene["power"].data
  d = env.sim.data
  q = s.rootq[side]
  v = s.rootv[side]
  rotation = d.qpos[:, q + 3 : q + 7]
  w, x, y, z = rotation.unbind(dim=-1)
  yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  m = s.metrics
  goal = torch.stack((m["goal_x"][:, side], m["goal_y"][:, side]), dim=-1)
  # A nearby court may share a visual scene; MuJoCo-Warp worlds themselves
  # have independent state and identical local coordinate systems.
  player = env.scene[SIDES[side]].data
  return dict(
    q=d.qpos[:, s.poses[side]],
    dq=d.qvel[:, s.dofs[side]],
    ready=s.ready[side],
    omega_b=d.qvel[:, v + 3 : v + 6],
    gravity_b=player.projected_gravity_b,
    root_xy=d.qpos[:, q : q + 2],
    root_z=d.qpos[:, q + 2],
    root_vel=d.qvel[:, v : v + 3],
    yaw=yaw,
    goal_xy=goal,
    heading=torch.full_like(yaw, float(side * np.pi)),
    left_hand=torch.full_like(yaw, s.hands[side] == "left", dtype=torch.bool),
    time_to_hit=m["eta"][:, side],
    receiving=(s.court[:, 0] == side) & (s.court[:, 1] < 0.5),
    skill_id=s.skills,
    ball_pos=d.qpos[:, s.ballq : s.ballq + 3],
    ball_vel=d.qvel[:, s.ballv : s.ballv + 3],
    racket_pos=d.site_xpos[:, s.sweet[side]],
    foot_contacts=s.values[:, side, 0:2].bool(),
    sole_clearance=s.values[:, side, 2:4],
    time=s.court[:, 2],
    alive=s.court[:, 1] < 0.5,
  )


def _observations(env, side):
  d = power_motor_state(env, side)
  sign = 1 - 2 * side
  angle = d["yaw"]
  c, s = angle.cos(), angle.sin()

  def body(v):
    x, y = v[:, 0], v[:, 1]
    xy = torch.stack((c * x + s * y, -s * x + c * y), dim=1)
    return torch.cat((xy, v[:, 2:]), dim=1)

  xyz = torch.cat((d["root_xy"], d["root_z"][:, None]), dim=1)
  heading_error = d["heading"] - angle
  return torch.cat(
    (
      d["q"] - d["ready"],
      0.05 * d["dq"],
      0.5 * d["omega_b"],
      d["gravity_b"],
      body(d["root_vel"]),
      body(d["goal_xy"] - d["root_xy"]),
      body(d["ball_pos"] - xyz),
      0.15 * body(d["ball_vel"]),
      body(d["racket_pos"] - xyz),
      d["foot_contacts"].float(),
      d["sole_clearance"],
      d["time_to_hit"][:, None],
      d["receiving"][:, None].float(),
      d["root_z"][:, None],
      heading_error.sin()[:, None],
      heading_error.cos()[:, None],
      (d["root_xy"][:, 0] * sign)[:, None],
      d["left_hand"][:, None].float(),
      torch.nn.functional.one_hot(d["skill_id"], 6).float(),
    ),
    dim=1,
  )


def _serve(env, env_ids, skill):
  s = env.scene["power"].data
  n = len(env_ids)
  device = env.device
  receiver = torch.randint(s.players, (n,), device=device)
  known = SKILLS.index(skill)
  if skill == "all":
    choices = torch.tensor([0, 1, 2, 3, 5], device=device)
    sk = choices[torch.randint(len(choices), (n,), device=device)]
  else:
    sk = torch.full((n,), known, device=device, dtype=torch.long)
  s.skills[env_ids] = sk
  sign = (1 - 2 * receiver).float()
  handed = torch.tensor([-1.0 if h == "left" else 1.0 for h in s.hands], device=device)[
    receiver
  ]
  u = torch.rand(n, 8, device=device) * 2 - 1
  # Airborne-smash and recovery feeds are sampled around the native verified
  # high-feed setup. Footwork and rally episodes also include flat, deep,
  # and wide exchanges. Only this reset changes the shuttle's free state.
  fast = (sk == 0) | (sk == 5)
  high = (~fast) | (u[:, 6] > 0.48)
  p = torch.stack(
    (
      sign * (0.65 + 0.12 * u[:, 0]),
      -sign * handed * 0.34 + 0.10 * u[:, 1],
      2.18 + 0.075 * u[:, 2],
    ),
    dim=1,
  )
  vel = torch.stack(
    (-sign * (6.2 + 0.36 * u[:, 3]), 0.12 * u[:, 4], 3.0 + 0.22 * u[:, 5]), dim=1
  )
  p[:, 0] = torch.where(fast, sign * (0.8 + 0.5 * u[:, 0]), p[:, 0])
  p[:, 1] += fast * 0.45 * u[:, 1]
  p[:, 2] = torch.where(
    fast, torch.where(high, 2.35 + 0.25 * u[:, 2], 1.82 + 0.14 * u[:, 2]), p[:, 2]
  )
  vel[:, 0] = torch.where(fast, -sign * (8.2 + 1.6 * u[:, 3]), vel[:, 0])
  vel[:, 1] += fast * 2.6 * u[:, 4]
  vel[:, 2] = torch.where(
    fast, torch.where(high, 4.0 + 0.8 * u[:, 5], 1.35 + 0.6 * u[:, 5]), vel[:, 2]
  )
  ball = env.scene["shuttle"]
  state = ball.data.default_root_state[env_ids].clone()
  state[:, :3] = p
  state[:, 7:10] = vel
  state[:, 10:] = 0
  tail = -torch.nn.functional.normalize(vel, dim=1)
  state[:, 3:7] = torch.nn.functional.normalize(
    torch.stack(
      (1 + tail[:, 2], -tail[:, 1], tail[:, 0], torch.zeros_like(sign)), dim=1
    ),
    dim=1,
  )
  ball.write_root_state_to_sim(state, env_ids=env_ids)
  s.court[env_ids, 0] = receiver.float()
  s.court[env_ids, 3:6] = p
  s.court[env_ids, 6] = 1.0
  s.court[env_ids, 9] = -1.0
  for i in range(s.players):
    rootx = -(1 - 2 * i) * READY_X
    s.values[env_ids, i, IDX["goal_x"]] = rootx
    s.values[env_ids, i, IDX["last_root_x"]] = rootx
    # Seed a pre-step ETA so a freshly reset policy already observes its feed.
    k = 0.18 * vel.norm(dim=1)
    ratio = ((rootx + 0.38 * (1 - 2 * i) - p[:, 0]) / vel[:, 0]).clamp(0, 1.6)
    eta = (torch.expm1((k * ratio).clamp(max=2)) / k).clamp(0, 1.6)
    s.values[env_ids, i, IDX["eta"]] = torch.where(
      receiver == i, eta, -torch.ones_like(eta)
    )


class PowerReward:
  """Positive event credits are episode differences; a long contact pays once."""

  def __init__(self, cfg, env):
    self.sensor = env.scene["power"].data
    self.previous = torch.zeros_like(self.sensor.values)

  def reset(self, env_ids):
    self.previous[env_ids] = 0

  def __call__(self, env):
    s = self.sensor
    val = s.values
    m = s.metrics
    old = self.previous

    def gain(name):
      k = IDX[name]
      return val[:, :, k] - old[:, :, k]

    sk = s.skills[:, None]
    receive = (s.court[:, 0, None] == torch.arange(s.players, device=env.device)) & (
      s.court[:, 1, None] < 0.5
    )
    upright = m["upright"].clamp(0, 1)
    pursuit = (
      0.55 * gain("approach_distance").clamp(-0.08, 0.08)
      + 0.012 * receive * torch.exp(-2 * m["rack_distance"].square()) * upright
    )
    pursuit += 0.35 * gain("fast_arrivals")
    jump = (
      0.55 * gain("takeoffs")
      + 0.85 * gain("landings")
      + 2.8 * gain("max_clearance").clamp(0, 0.22)
    )
    jump += 0.16 * gain("peak_air_s").clamp(0, 0.12)
    strokes = 0.9 * gain("hits") + 1.8 * gain("air_hits") + 2.8 * gain("legal_returns")
    smash = (
      7.0 * gain("smash_crossings")
      + 3.0 * gain("smash_landed_in")
      + 4.0 * gain("smash_recoveries")
    )
    balance = 0.002 * upright - 0.008 * (1 - upright) - 2.0 * gain("fallen")
    pieces = {
      "pursuit": pursuit * torch.where(sk == 0, 2.0, 1.0),
      "jump": jump * torch.where((sk == 1) | (sk == 3), 1.3, 0.65),
      "strokes": strokes,
      "smash": smash,
      "balance": balance,
    }
    s.reward_components = {k: v.detach() for k, v in pieces.items()}
    s.player_rewards.copy_(sum(pieces.values()))
    s.last_values.copy_(val)
    s.last_court.copy_(s.court)
    old.copy_(val)
    return s.player_rewards.mean(dim=1)


def _finished(env):
  s = env.scene["power"].data
  if s.duel_rules:
    return s.court[:, 12] > 0.5
  # Ball death ends a rally. Jump/recovery trials continue briefly to measure
  # the robot's actual landing, including failures after a successful impact.
  delay = torch.where((s.skills == 1) | (s.skills == 2) | (s.skills == 3), 0.75, 0.10)
  physical_end = (s.metrics["fallen"].amax(dim=1) > 0.5) | (s.court[:, 7] > delay)
  return torch.where(
    s.skills == SKILLS.index("rally"), s.court[:, 10] > 0.5, physical_end
  )


def make_power_cfg(
  skill="all",
  hand="right",
  players=2,
  hands=None,
  num_envs=64,
  episode_length_s=4.0,
  physics_dt=0.0005,
  duel_rules=False,
):
  """Create independent MuJoCo-Warp courts sharing no shuttle or robot state.

  Actions are absolute joint targets in radians, 29 per side in JOINTS order.
  The observations are named actor and partner. Read terminal per-player event
  counts through scene["power"].data.last_metrics after step() auto-resets.
  """
  if skill not in SKILLS:
    raise ValueError(f"skill must be one of {SKILLS}")
  if players not in (1, 2):
    raise ValueError("Use one or two players")
  if (
    physics_dt <= 0
    or physics_dt > 0.001
    or abs(0.02 / physics_dt - round(0.02 / physics_dt)) > 1e-6
  ):
    raise ValueError("Use a physics timestep <= 1ms dividing the 20ms control period")
  hands = tuple(hands or ((hand,) if players == 1 else ("left", "right")))
  cfg = make_env_cfg(players)
  cfg.scene = field_profile(make_scene_cfg(players, hands))
  cfg.scene.num_envs = num_envs
  if duel_rules and players != 2:
    raise ValueError("Competitive scoring requires two players")
  cfg.scene.sensors = (
    PowerSensorCfg(name="power", hands=hands, duel_rules=duel_rules),
  )
  cfg.sim.mujoco.timestep = physics_dt
  cfg.decimation = round(0.02 / physics_dt)
  cfg.episode_length_s = episode_length_s
  cfg.events["serve"] = EventTermCfg(func=_serve, mode="reset", params={"skill": skill})
  cfg.metrics = {}
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "timeout"}
  cfg.terminations["physical_end"] = TerminationTermCfg(func=_finished)
  cfg.rewards = {"physical": RewardTermCfg(func=PowerReward, weight=1.0)}
  cfg.actions = {
    side: JointPositionActionCfg(
      entity_name=side,
      actuator_names=NAMES,
      scale=1.0,
      offset=0.0,
      use_default_offset=False,
    )
    for side in SIDES[:players]
  }
  cfg.observations = {
    ("actor", "partner")[i]: ObservationGroupCfg(
      {"live": ObservationTermCfg(func=_observations, params={"side": i})},
      enable_corruption=False,
    )
    for i in range(players)
  }
  return cfg
