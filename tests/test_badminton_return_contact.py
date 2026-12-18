"""Regression checks for the post-opening live shuttle contact correction."""

from types import SimpleNamespace

import torch

from supermimic.badminton.ground_motor import GroundPlan
from supermimic.badminton.ground_student import GroundStudent


def test_return_adjustment_reduces_position_error_and_preserves_drive_and_other_players():
  # A three-axis translational arm with independently controllable face direction.
  # The hand can reach the nominated point without violating either set of bounds.
  n = 4
  x = torch.zeros(n, 7)
  rows = torch.tensor([True, False, True, False])
  point = torch.tensor([[0.18, 0.04, 0.0]]).expand(n, -1)
  jac_pos = torch.eye(7)[:3]
  jac_face = torch.eye(7)[3:6]
  arm = SimpleNamespace(
    low=-torch.ones(2, 7),
    high=torch.ones(2, 7),
    _base=lambda root, quat, waist, hand: (root, quat),
    _fk=lambda root, quat, angles, hand: (
      root + angles[:, :3],
      root,
      jac_pos.expand(len(hand), -1, -1),
      jac_face.expand(len(hand), -1, -1),
    ),
  )
  plan = GroundPlan(x.clone(), x.clone(), x + 1, x, x - 1, x + 1, x.clone(), x, x, x)
  q = torch.zeros(n, 29)
  root = torch.zeros(n, 3)
  quat = torch.zeros(n, 4)
  left = torch.tensor([False, False, True, True])
  args = (plan, root, quat, q, point, left, root, torch.full((n,), 0.1))
  out = GroundStudent.correct_return(arm, *args, rows)
  assert GroundStudent.correct_return(arm, *args, ~torch.ones_like(rows)) is plan
  for field in ("prep", "center", "ik"):
    new, old = getattr(out, field), getattr(plan, field)
    assert torch.equal(new[~rows], old[~rows])
    assert torch.equal(new[rows, 3:], old[rows, 3:])
    assert (new[rows].abs() <= 0.175).all()
  assert (point[rows] - out.ik[rows, :3]).norm(dim=1).lt(point[rows].norm(dim=1)).all()
  assert out.drive is plan.drive and out.lead is plan.lead
  assert plan.ik.count_nonzero() == 0


@torch.inference_mode()
def test_calibrated_student_limits_net_step_even_from_outside_joint_range():
  from supermimic.scripts.distill_ground_badminton import sample

  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(124687)
    student = GroundStudent.load()
    args, _ = sample(4096, "cpu")
  root, quat, q, point, _, _, left, velocity, _, _ = args
  old = student.direct(*args)
  lo, hi = student.low[left.long()], student.high[left.long()]
  below, above = old.ik < lo, old.ik > hi
  assert below.any() and above.any()
  new = student.correct_return(
    old,
    root,
    quat,
    q,
    point,
    left,
    velocity,
    torch.full_like(q[:, 0], 0.1),
    torch.ones_like(left),
  )
  for field in ("ik", "center", "prep"):
    delta = getattr(new, field) - getattr(old, field)
    assert torch.isfinite(delta).all()
    assert delta.abs().max() <= 0.175001
    assert (delta[below] >= -1e-6).all() and (delta[above] <= 1e-6).all()
