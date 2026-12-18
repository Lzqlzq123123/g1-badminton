import torch

from supermimic.badminton.turn_running import Motion, travel_command


def test_turning_uses_court_geometry_and_prepares_near_impact():
  cmd = torch.tensor([[0.5, 0.3, 0.0]] * 4)
  root = torch.zeros(4, 2)
  goal = torch.tensor([[0.3, 2.0], [0.3, -2.0], [0.3, 2.0], [0.3, 2.0]])
  yaw = torch.zeros(4)
  rec = torch.ones(4, dtype=torch.bool)
  active = torch.tensor([True, True, True, False])
  out, gate, _ = travel_command(
    cmd,
    root,
    goal,
    yaw,
    yaw,
    torch.tensor([0.9, 0.9, 0.10, 0.9]),
    rec,
    torch.zeros(4, 2),
    active,
  )
  assert out[0, 2] > 1 and out[1, 2] < -1
  torch.testing.assert_close(cmd[2:], out[2:])
  assert gate.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_running_needs_flight_between_opposite_supports_at_speed():
  y = torch.zeros(1, 2)
  trial = Motion(y)
  velocity = torch.tensor([[[2.0, 0.0], [1.0, 0.0]]])
  for angle, support in [(174, 1), (179, 0), (-179, 2), (-177, 0), (-176, 2)]:
    m = dict(
      left_contact=torch.full_like(y, support == 1),
      right_contact=torch.full_like(y, support == 2),
      left_clearance=torch.full_like(y, 0.06),
      right_clearance=torch.full_like(y, 0.06),
      upright=torch.ones_like(y),
      fallen=torch.zeros_like(y),
    )
    if angle == 174:
      trial = Motion(torch.deg2rad(torch.full_like(y, angle)))
    trial.step(torch.deg2rad(torch.full_like(y, angle)), velocity, m, 0.02)
  assert trial.cycles.tolist() == [[1, 0]]
  torch.testing.assert_close(
    torch.rad2deg(trial.high - trial.low), torch.full_like(y, 10.0)
  )


def test_double_support_interrupts_airborne_foot_exchange():
  y = torch.zeros(1, 1)
  velocity = torch.tensor([[[2.0, 0.0]]])
  m = dict(upright=torch.ones_like(y), fallen=torch.zeros_like(y))
  trial = Motion(y)
  for left, right in [(1, 0), (0, 0), (1, 1), (0, 1)]:
    m.update(
      left_contact=torch.full_like(y, left),
      right_contact=torch.full_like(y, right),
      left_clearance=torch.full_like(y, 0.0 if left else 0.04),
      right_clearance=torch.full_like(y, 0.0 if right else 0.04),
    )
    trial.step(y, velocity, m, 0.02)
  assert trial.cycles.item() == 0
