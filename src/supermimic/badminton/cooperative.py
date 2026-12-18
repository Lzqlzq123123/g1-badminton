"""Closed-loop cooperative batting on the floating-base G1 court."""

import mujoco
import numpy as np
from mjlab.scene import Scene

from .curved_net import field_profile
from .scene import SIDES, make_scene_cfg


class CooperativeCourt:
  def __init__(self, hands=("right", "right"), exchange="sustained"):
    if exchange not in ("sustained", "placement"):
      raise ValueError("Unknown exchange drill")
    self.exchange = exchange
    self.hands = hands
    cfg = field_profile(make_scene_cfg(2, hands=hands))
    build = cfg.spec_fn

    def observed_court(spec):
      build(spec)
      for side in SIDES:
        spec.add_sensor(
          name=side + "_sweet_position",
          type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
          objtype=mujoco.mjtObj.mjOBJ_SITE,
          objname=side + "/sweet_spot",
        )

    cfg.spec_fn = observed_court
    self.model = model = Scene(cfg, device="cpu").compile()
    joints = model.actuator_trnid[:, 0]
    self.act_qpos = model.jnt_qposadr[joints]
    self.act_dof = model.jnt_dofadr[joints]
    for i, joint in enumerate(joints):
      name = model.joint(joint).name
      if "ankle" in name or "knee" in name or "hip" in name:
        stiffness, damping = 640.0, 24.0
      elif "waist" in name:
        stiffness, damping = 245.0, 10.5
      elif "wrist" in name:
        stiffness, damping = 32.0, 0.75
      else:
        stiffness, damping = 105.0, 2.8
      model.actuator_gainprm[i, 0] = stiffness
      model.actuator_biasprm[i, 1:3] = [-stiffness, -damping]
      model.actuator_ctrlrange[i] = (
        model.jnt_range[joint] + model.actuator_forcerange[i] / stiffness
      )

    # Widen double support while keeping both soles level. Free bases remain
    # free and actuator force limits remain those of the robot model.
    self.balance_axes, self.pelves, self.root_velocities = [], [], []
    for side in SIDES:
      leg_axes = []
      for leg, outward in (("left", 1), ("right", -1)):
        for joint, tilt in (("hip_roll", 0.085), ("ankle_roll", -0.085)):
          a = model.joint(f"{side}/{leg}_{joint}_joint").qposadr[0]
          if self.exchange == "placement":
            model.key_qpos[0, a] += outward * tilt
        leg_axes.append(
          [
            model.actuator(f"{side}/{leg}_ankle_{axis}_joint").id
            for axis in ("roll", "pitch")
          ]
        )
      self.balance_axes.append(leg_axes)
      self.pelves.append(model.body(f"{side}/pelvis").id)
      self.root_velocities.append(
        model.joint(f"{side}/floating_base_joint").dofadr[0] + 3
      )

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    torque = data.qfrc_bias.copy()
    jac = np.empty((3, model.nv))
    for side in SIDES:
      pelvis = model.body(f"{side}/pelvis").id
      center = data.subtree_com[pelvis]
      feet = [
        model.body(f"{side}/{leg}_ankle_roll_link").id for leg in ("left", "right")
      ]
      midpoint = data.xpos[feet].mean(axis=0)
      for foot in feet:
        point = data.xpos[foot].copy()
        point[:2] += center[:2] - midpoint[:2]
        point[2] = 0
        mujoco.mj_jac(model, data, jac, None, point, foot)
        torque -= jac[2] * model.body_subtreemass[pelvis] * -model.opt.gravity[2] / 2
    self.ready = (
      data.qpos[self.act_qpos] + torque[self.act_dof] / model.actuator_gainprm[:, 0]
    )

  def balance(self, data, *, active=False):
    delta = np.zeros(self.model.nu)
    if self.exchange == "sustained" and not active:
      return delta
    for axes, pelvis, angular in zip(
      self.balance_axes, self.pelves, self.root_velocities, strict=True
    ):
      up = data.xmat[pelvis].reshape(3, 3)[2]
      lean = np.arctan2([up[1], -up[0]], max(0.2, up[2]))
      # Retain a quiet double-support zone; respond through the ankle motors
      # when the swing or a displaced intercept tips the floating trunk.
      tilt = np.sign(lean) * np.maximum(abs(lean) - 0.03, 0)
      correction = np.clip(
        0.85 * tilt + 0.032 * data.qvel[angular : angular + 2], -0.15, 0.15
      )
      delta[axes] = correction
    return delta

  def new_data(self):
    data = mujoco.MjData(self.model)
    mujoco.mj_resetDataKeyframe(self.model, data, 0)
    data.ctrl[:] = self.ready
    mujoco.mj_forward(self.model, data)
    return data
