"""Batched floating-base G1 ground-stroke IK and measured impact residuals."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .footwork import WEIGHTS


def _mat(q):
  """MuJoCo world-from-local quaternion (wxyz)."""
  w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
  return torch.stack(
    (
      1 - 2 * (y * y + z * z),
      2 * (x * y - w * z),
      2 * (x * z + w * y),
      2 * (x * y + w * z),
      1 - 2 * (x * x + z * z),
      2 * (y * z - w * x),
      2 * (x * z - w * y),
      2 * (y * z + w * x),
      1 - 2 * (x * x + y * y),
    ),
    dim=-1,
  ).reshape(*q.shape[:-1], 3, 3)


def _mv(rot, x):
  return (rot @ x.unsqueeze(-1)).squeeze(-1)


def _spin(axis, angle):
  half = angle * 0.5
  return _mat(torch.cat((half.cos()[:, None], axis * half.sin()[:, None]), dim=1))


def _inv(j, damping):
  a = j @ j.mT + damping * torch.eye(j.shape[-2], device=j.device, dtype=j.dtype)
  return torch.linalg.solve_ex(a, j)[0].mT


class GroundPlan(NamedTuple):
  prep: Tensor
  center: Tensor
  drive: Tensor
  lead: Tensor
  low: Tensor
  high: Tensor
  ik: Tensor
  position_error: Tensor
  normal_error: Tensor
  params: Tensor


class BatchedGroundStroke(nn.Module):
  """Call plan on a new predicted interception, then sample upper at control rate.

  Inputs are batched. Spatial inputs use the world frame whose x=0 is the net.
  q is the 29 measured canonical G1 angles (legs, waist, left arm, right arm).
  The optional hint is a previous plan's uncorrected 7-DoF IK solution. Opponent
  destination and side_sign may be supplied explicitly for translated arenas.
  """

  def __init__(self, weights=WEIGHTS.parent / "g1_moving_aligned.npz", iterations=20):
    super().__init__()
    geom = json.loads(Path(__file__).with_name("ground_arm_geometry.json").read_text())
    hands = [geom["right"], geom["left"]]
    self.iterations = iterations

    def add(name, arr):
      self.register_buffer(name, torch.tensor(np.asarray(arr), dtype=torch.float32))

    for name in ("low", "high", "offset", "lead", "site_pos"):
      add(name, [h[name] for h in hands])
    for name in ("pos", "quat", "axis"):
      add(
        "link_" + name, [[row.get(name, (0, 0, 0)) for row in h["rows"]] for h in hands]
      )
    assert all(not any(row.get("anchor", ())) for h in hands for row in h["rows"])
    self.register_buffer("link_rot", _mat(self.link_quat))
    add("site_rot", [h["site_quat"] for h in hands])
    # All ten hinge axes go through their link origins. Precompose the fixed
    # rotations for Rodrigues' formula and the wrist-to-sweet-spot transform.
    ax = self.link_axis[:, :10]
    outer = ax.unsqueeze(-1) @ ax.unsqueeze(-2)
    x, y, z = ax.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(2, 10, 3, 3)
    fixed = self.link_rot[:, :10]
    for name, v in (
      ("rot_ax", fixed @ outer),
      ("rot_cos", fixed @ (torch.eye(3) - outer)),
      ("rot_sin", fixed @ skew),
    ):
      self.register_buffer(name, v)
    self.register_buffer(
      "tool_pos", self.link_pos[:, 10] + _mv(self.link_rot[:, 10], self.site_pos)
    )
    self.register_buffer(
      "tool_normal", (self.link_rot[:, 10] @ _mat(self.site_rot))[:, :, 2]
    )
    with np.load(weights, allow_pickle=False) as saved:
      for key in saved.files:
        add(key, saved[key])

  def _base(self, root, quat, waist, h):
    p, r = root, _mat(quat)
    for k in range(3):
      p = p + _mv(r, self.link_pos[h, k])
      r = r @ self.link_rot[h, k] @ _spin(self.link_axis[h, k], waist[:, k])
    return p, r

  def _fk(self, p, r, qarm, h):
    theta = qarm[:, :, None, None]
    local = (
      self.rot_ax[h, 3:]
      + self.rot_cos[h, 3:] * theta.cos()
      + self.rot_sin[h, 3:] * theta.sin()
    )
    position = self.link_pos[h, 3:10]
    # Prefix products give all seven joint frames in three batched operations.
    for step in (1, 2, 4):
      position = torch.cat(
        (
          position[:, :step],
          position[:, :-step] + _mv(local[:, :-step], position[:, step:]),
        ),
        1,
      )
      local = torch.cat((local[:, :step], local[:, :-step] @ local[:, step:]), 1)
    rotations = r[:, None] @ local
    pivots = p[:, None] + _mv(r[:, None], position)
    axis = _mv(rotations, self.link_axis[h, 3:10])
    p = pivots[:, -1] + _mv(rotations[:, -1], self.tool_pos[h])
    normal = _mv(rotations[:, -1], self.tool_normal[h])
    jpos = torch.linalg.cross(axis, p[:, None] - pivots).mT
    jnorm = torch.linalg.cross(axis, normal[:, None].expand_as(axis)).mT
    return p, normal, jpos, jnorm

  def kinematics(self, pelvis_pos_w, pelvis_quat_w, q, left_hand):
    h = left_hand.long()
    p, r = self._base(pelvis_pos_w, pelvis_quat_w, q[:, 12:15], h)
    arm = torch.where(left_hand[:, None], q[:, 15:22], q[:, 22:])
    return self._fk(p, r, arm, h)

  def _kernel(self, x, prefix):
    norm = (x - getattr(self, prefix + "_mean")) / getattr(self, prefix + "_scale")
    d = norm[:, None] - getattr(self, prefix + "_centers")
    kernel = (-0.85 * d.square().mean(-1)).exp()
    return kernel @ getattr(self, prefix + "_coefficients") + getattr(
      self, prefix + "_bias"
    ), kernel.amax(-1, keepdim=True)

  def predict(self, features):
    base, _ = self._kernel(features[:, :12], "base")
    local, score = self._kernel(features, "residual")
    return base + score * local

  def plan(
    self,
    pelvis_pos_w,
    pelvis_quat_w,
    q,
    point_w,
    incoming_w,
    outgoing_w,
    left_hand,
    root_vel_w=None,
    receiver_xy_w=None,
    side_sign=None,
    hint=None,
    extra_params=None,
    max_speed=6.0,
  ):
    h = left_hand.long()
    hand = 1 - 2 * h.to(q.dtype)
    sign = (
      torch.where(pelvis_pos_w[:, 0] < 0, 1.0, -1.0).to(q)
      if side_sign is None
      else side_sign.to(q)
    )
    arm = torch.where(left_hand[:, None], q[:, 15:22], q[:, 22:])
    reference = arm if hint is None else hint
    ref = reference.clamp(self.low[h], self.high[h])
    mirror = torch.stack(
      (
        torch.ones_like(hand),
        hand,
        hand,
        torch.ones_like(hand),
        hand,
        torch.ones_like(hand),
        hand,
      ),
      1,
    )
    tilt = torch.tensor(
      [-0.55, -0.6, 0.4, 1, 0.4, 0.4, 0], device=q.device, dtype=q.dtype
    )
    ready = torch.tensor([-1.4, -0.2, 0, 0.9, 0, 0, 0], device=q.device, dtype=q.dtype)
    poses = (
      torch.stack((ref, ready * mirror, tilt * mirror), 1).repeat(1, 2, 1).flatten(0, 1)
    )
    face = q.new_tensor([-1, -1, -1, 1, 1, 1]).repeat(len(q))
    normal = F.normalize(outgoing_w - incoming_w, dim=-1)
    bp, br = self._base(pelvis_pos_w, pelvis_quat_w, q[:, 12:15], h)

    def repeat(val):
      return val.repeat_interleave(6, dim=0)

    b, r, idx, dst, n, reg = (repeat(z) for z in (bp, br, h, point_w, normal, ref))
    lo, hi = self.low[idx], self.high[idx]
    jac_reg = torch.eye(7, device=q.device, dtype=q.dtype)
    best, utility = poses.clone(), torch.full_like(face, float("inf"))
    for k in range(self.iterations + 1):
      pos, orient, jp, jn = self._fk(b, r, poses, idx)
      errp, errn = dst - pos, n - face[:, None] * orient
      score = (
        errp.square().sum(-1)
        + (0.34 * errn).square().sum(-1)
        + (0.012 * (reg - poses)).square().sum(-1)
      )
      best = torch.where((score < utility)[:, None], poses, best)
      utility = torch.minimum(score, utility)
      if k == self.iterations:
        break
      j = torch.cat((jp, 0.34 * face[:, None, None] * jn), dim=1)
      error = torch.cat((errp, 0.34 * errn), 1)
      rhs = _mv(j.mT, error) + 0.012**2 * (reg - poses)
      update = torch.linalg.solve_ex(
        j.mT @ j + (0.001 + 0.012**2) * jac_reg, rhs.unsqueeze(-1)
      )[0].squeeze(-1)
      poses = (
        poses + update / (update.abs().amax(1, keepdim=True) / 0.4).clamp_min(1)
      ).clamp(lo, hi)
    pick = torch.arange(len(q), device=q.device) * 6 + utility.view(-1, 6).argmin(1)
    ik = best[pick]
    return self._finish(
      pelvis_pos_w,
      pelvis_quat_w,
      q,
      point_w,
      incoming_w,
      outgoing_w,
      h,
      root_vel_w,
      receiver_xy_w,
      extra_params,
      max_speed,
      sign,
      hand,
      arm,
      mirror,
      normal,
      bp,
      br,
      ik,
      face[pick, None],
    )

  def _finish(
    self,
    pelvis_pos_w,
    pelvis_quat_w,
    q,
    point_w,
    incoming_w,
    outgoing_w,
    h,
    root_vel_w,
    receiver_xy_w,
    extra_params,
    max_speed,
    sign,
    hand,
    arm,
    mirror,
    normal,
    bp,
    br,
    ik,
    sface,
  ):
    pos, orient, jp, jn = self._fk(bp, br, ik, h)
    j = torch.cat((jp, 0.34 * sface[:, :, None] * jn), 1)
    pinv = _inv(jp, 0.001)
    axes = torch.diag_embed(torch.stack((sign, sign * hand, torch.ones_like(hand)), 1))
    tangent = axes[:, :, 1:] - normal[:, :, None] * (
      normal[:, None, :] @ axes[:, :, 1:]
    )
    axis5 = F.pad(axes, (0, 2, 0, 3)) + F.pad(0.34 * tangent, (3, 0, 3, 0))
    offsets = _inv(j, 0.00035) @ axis5
    backswing = _mv(pinv, 0.19 * normal).clamp(-0.65, 0.65)
    prep = (ik - backswing).clamp(self.low[h], self.high[h]) + self.offset[h]
    speed = (
      (incoming_w * normal).sum(1) + (outgoing_w - incoming_w).norm(dim=1) / 1.63
    ).clamp(2.2, max_speed)
    if root_vel_w is None:
      root_vel_w = torch.zeros_like(incoming_w)
    if receiver_xy_w is None:
      receiver_xy_w = torch.stack((sign * 2.05, sign * 0.46), 1)
    root_rot = _mat(pelvis_quat_w)
    hv = torch.stack((torch.ones_like(hand), hand, torch.ones_like(hand)), 1)
    features = torch.cat(
      (
        (sign * hand * point_w[:, 1])[:, None],
        point_w[:, 2:3],
        incoming_w * torch.stack((sign, sign * hand, torch.ones_like(hand)), 1),
        arm * mirror,
        _mv(root_rot.mT, point_w - pelvis_pos_w) * hv,
        _mv(root_rot.mT, root_vel_w) * hv,
        (receiver_xy_w - point_w[:, :2]) * sign[:, None] * hv[:, :2],
        pelvis_pos_w[:, 2:3],
      ),
      1,
    )
    params = self.predict(features)
    if extra_params is not None:
      params = params + extra_params
    center = ik + self.offset[h] + _mv(offsets, params[:, :5])
    drive = _mv(pinv, speed[:, None] * normal) * (1 + params[:, 5:6])
    return GroundPlan(
      prep,
      center,
      drive,
      self.lead[h],
      self.low[h] - 0.12,
      self.high[h] + 0.12,
      ik,
      (pos - point_w).norm(dim=-1),
      (orient * sface - normal).norm(dim=-1),
      params,
    )

  @staticmethod
  def upper(plan, ready, left_hand, time_to_contact):
    """14 absolute arm motor positions. Positive seconds precede impact, 0 is impact."""
    time = time_to_contact.reshape(-1, 1)
    tau = (-time).clamp(-0.125, 0.052)
    strike = (plan.center + (tau + plan.lead) * plan.drive).clamp(plan.low, plan.high)
    racket = torch.where(time > 0.115, plan.prep, strike)
    upper = ready[:, -14:]
    neutral = torch.where(left_hand[:, None], upper[:, :7], upper[:, 7:])
    fraction = ((-time - 0.055) / 0.22).clamp(0, 1)
    racket = torch.lerp(racket, neutral, fraction.square() * (3 - 2 * fraction))
    return torch.cat(
      (
        torch.where(left_hand[:, None], racket, upper[:, :7]),
        torch.where(left_hand[:, None], upper[:, 7:], racket),
      ),
      1,
    )
