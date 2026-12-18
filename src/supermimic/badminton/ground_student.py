"""Learned fast ground-stroke prior distilled from batched G1 inverse kinematics."""

import torch
from torch import nn
from torch.nn import functional as F

from .footwork import WEIGHTS
from .ground_motor import BatchedGroundStroke, GroundPlan, _mat, _mv

DEFAULT_STUDENT = WEIGHTS.parent / "power_rl" / "ground_student.pt"


class GroundStudent(BatchedGroundStroke):
  """Same plan/upper contract as BatchedGroundStroke, with no iterative IK."""

  def __init__(self, checkpoint=DEFAULT_STUDENT, device="cpu"):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(32, 192),
      nn.SiLU(),
      nn.Linear(192, 192),
      nn.SiLU(),
      nn.Linear(192, 128),
      nn.SiLU(),
      nn.Linear(128, 4 * (28 + 1)),
    )
    self.register_buffer("input_offset", torch.zeros(32))
    self.register_buffer("input_scale", torch.ones(32))
    self.register_buffer("output_offset", torch.zeros(28))
    self.register_buffer("output_scale", torch.ones(28))
    self.register_buffer("clusters", torch.zeros(4, 7))
    if checkpoint is not None:
      saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
      self.load_state_dict(saved["state_dict"])
    self.to(device)

  @classmethod
  def load(cls, checkpoint=DEFAULT_STUDENT, device="cpu"):
    return cls(checkpoint, device).eval()

  @staticmethod
  def encode(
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
  ):
    hand = 1 - 2 * left_hand.to(q)
    one = torch.ones_like(hand)
    sign = (
      torch.where(pelvis_pos_w[:, 0] < 0, 1.0, -1.0).to(q)
      if side_sign is None
      else side_sign.to(q).reshape(-1)
    )
    hv = torch.stack((one, hand, one), 1)
    mirror = torch.stack((one, hand, hand, one, hand, one, hand), 1)
    arm = torch.where(left_hand[:, None], q[:, 15:22], q[:, 22:])
    ref = arm if hint is None else hint
    normal = F.normalize(outgoing_w - incoming_w, dim=-1)
    if root_vel_w is None:
      root_vel_w = torch.zeros_like(incoming_w)
    if receiver_xy_w is None:
      receiver_xy_w = torch.stack((sign * 2.05, sign * 0.46), 1)
    rot = _mat(pelvis_quat_w).mT

    def local(v):
      return _mv(rot, v) * hv

    # Only gravity, the contact geometry and the mirrored arm state determine IK.
    feature = torch.cat(
      (
        local(point_w - pelvis_pos_w),
        local(normal),
        q[:, 12:15] * torch.stack((hand, hand, one), 1),
        ref * mirror,
        local(incoming_w) / 6,
        local(outgoing_w) / 10,
        local(root_vel_w),
        (receiver_xy_w - point_w[:, :2]) * sign[:, None] * hv[:, :2] / 5,
        (point_w[:, 1] * sign * hand)[:, None] / 2,
        point_w[:, 2:3],
        pelvis_pos_w[:, 2:3],
        arm[:, 0:1],
        arm[:, 3:4],
      ),
      1,
    )
    return feature, mirror, sign, normal

  def all_outputs(self, x):
    scores = self.net(
      ((x - self.input_offset) / self.input_scale).clamp(-8, 8)
    ).reshape(-1, 4, 29)
    return scores[:, :, 1:] * self.output_scale + self.output_offset, scores[:, :, 0]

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
    feature, mirror, sign, normal = self.encode(
      pelvis_pos_w,
      pelvis_quat_w,
      q,
      point_w,
      incoming_w,
      outgoing_w,
      left_hand,
      root_vel_w,
      receiver_xy_w,
      side_sign,
      hint,
    )
    candidates, logits = self.all_outputs(feature)
    idx = torch.arange(len(q), device=q.device)
    h = left_hand.long()
    if hint is None:
      best = logits.argmax(-1)
    else:
      distance = ((candidates[:, :, :7] - hint[:, None] * mirror[:, None]) ** 2).mean(
        -1
      )
      best = (logits.log_softmax(1) - 3 * distance).argmax(-1)
    ik = candidates[idx, best, :7] * mirror
    # One geometric linearization corrects imprecise network IK. The exact
    # learned impact RBF remains live, including changes of incoming speed.
    arm = torch.where(left_hand[:, None], q[:, 15:22], q[:, 22:])
    bp, br = self._base(pelvis_pos_w, pelvis_quat_w, q[:, 12:15], h)
    ik = ik.clamp(self.low[h], self.high[h])
    p, face, jp, jn = self._fk(bp, br, ik, h)
    sf = torch.where((face * normal).sum(-1, keepdim=True) >= 0, 1.0, -1.0).to(q)
    j = torch.cat((jp, 0.34 * sf[:, :, None] * jn), 1)
    e = torch.cat((point_w - p, 0.34 * (normal - sf * face)), 1)
    identity = torch.eye(7, device=q.device, dtype=q.dtype)
    corr = torch.linalg.solve_ex(
      j.mT @ j + 0.001 * identity, _mv(j.mT, e).unsqueeze(-1)
    )[0].squeeze(-1)
    ik = (ik + corr.clamp(-0.32, 0.32)).clamp(self.low[h], self.high[h])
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
      1 - 2 * h.to(q),
      arm,
      mirror,
      normal,
      bp,
      br,
      ik,
      sf,
    )

  def correct_return(self, plan, root, quat, q, point, left, velocity, eta, eligible):
    """Move the predicted contact pose toward a live return, holding face orientation."""
    ids = torch.where(eligible)[0]
    if ids.numel() == 0:
      return plan
    hand = left[ids].long()
    # Predict the pelvis at the strike, using at most the lock window of drift.
    base = root[ids] + eta[ids, None].clamp(max=0.12) * velocity[ids]
    bp, br = self._base(base, quat[ids], q[ids, 12:15], hand)
    point0, _, position_j, normal_j = self._fk(bp, br, plan.ik[ids], hand)
    error = point[ids] - point0
    length = error.norm(dim=1, keepdim=True)
    displacement = error * ((length - 0.035).clamp(0.0, 0.14) / length.clamp_min(1e-6))
    j = torch.cat((position_j, 0.34 * normal_j), 1)
    e = torch.cat((displacement, torch.zeros_like(displacement)), 1)
    regularizer = 0.003 * torch.eye(7, dtype=q.dtype, device=q.device)
    adjustment = torch.linalg.solve_ex(j.mT @ j + regularizer, j.mT @ e.unsqueeze(2))[0]
    max_joint_step = 0.175
    delta = (0.7 * adjustment.squeeze(2)).clamp(-max_joint_step, max_joint_step)
    ik = plan.ik[ids]
    # A distilled IK reference can already lie outside a joint limit. Move it
    # toward the legal range by at most the same per-joint correction budget.
    reachable = (ik + delta).clamp(self.low[hand], self.high[hand])
    delta = (reachable - ik).clamp(-max_joint_step, max_joint_step)
    delta_all = torch.zeros_like(plan.ik).index_copy_(0, ids, delta)
    return plan._replace(
      ik=plan.ik + delta_all, prep=plan.prep + delta_all, center=plan.center + delta_all
    )

  def direct(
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
    """Single MLP alternative, including learned center, backswing and drive."""
    if extra_params is not None or max_speed != 6.0:
      raise ValueError("Use plan() when changing the native residual or speed limit")
    x, mirror, _, _ = self.encode(
      pelvis_pos_w,
      pelvis_quat_w,
      q,
      point_w,
      incoming_w,
      outgoing_w,
      left_hand,
      root_vel_w,
      receiver_xy_w,
      side_sign,
      hint,
    )
    out, logits = self.all_outputs(x)
    h = left_hand.long()
    pred = (
      out[torch.arange(len(q), device=q.device), logits.argmax(1)].reshape(-1, 4, 7)
      * mirror[:, None]
    )
    ik, prep, center, drive = pred.unbind(1)
    missing = torch.full_like(q[:, 0], float("nan"))
    return GroundPlan(
      prep,
      center,
      drive,
      self.lead[h],
      self.low[h] - 0.12,
      self.high[h] + 0.12,
      ik,
      missing,
      missing,
      missing[:, None].expand(-1, 6),
    )
