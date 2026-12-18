from types import SimpleNamespace

import torch

from supermimic.badminton import agility_transition


def test_flight_endpoints_survive_later_physics_substeps(monkeypatch):
  foot_names = ["left_ankle_roll_link", "right_ankle_roll_link"]
  robot = SimpleNamespace(
    body_names=foot_names,
    data=SimpleNamespace(root_link_lin_vel_b=torch.tensor([[2.0, 0.0, 0.0]])),
  )
  cmd = torch.tensor([[2.0, 0.0, 0.0]])
  env = SimpleNamespace(
    device="cpu",
    num_envs=1,
    physics_dt=0.005,
    scene={"robot": robot, "sole": SimpleNamespace(primary_names=foot_names)},
    command_manager=SimpleNamespace(get_command=lambda name: cmd),
  )
  cfg = SimpleNamespace(params={"sensor_name": "sole", "landing_window": True})
  history = agility_transition.ContactEndpointHistory(cfg, env)
  env.metrics_manager = SimpleNamespace(
    cfg={"sole_endpoints": SimpleNamespace(func=history)}
  )

  def substep(left_load, right_load, left_speed, right_speed):
    samples = torch.tensor([[[left_speed], [right_speed]]], dtype=torch.float32)
    forces = torch.tensor([[[left_load], [right_load]]], dtype=torch.float32)
    monkeypatch.setattr(
      agility_transition, "sole_contact_samples", lambda *_: (samples, forces)
    )
    return history(env, "sole", landing_window=True)

  substep(20.0, 0.0, 0.50, 0.0)
  substep(0.0, 0.0, 0.0, 0.0)
  substep(0.0, 0.0, 0.0, 0.0)
  expected = substep(0.0, 40.0, 0.0, 0.50)
  assert substep(0.0, 40.0, 0.0, 0.0).item() == 0.0
  torch.testing.assert_close(expected, torch.tensor([1.55]))
  torch.testing.assert_close(
    agility_transition.consume_sole_endpoint_cost(env), expected
  )
  assert agility_transition.consume_sole_endpoint_cost(env).item() == 0.0
  assert agility_transition.consume_landing_load_cost(env).item() == 0.0
  for _ in range(3):
    substep(0.0, 100.0, 0.0, 0.0)
  # This force peak occurs 25 ms after touchdown, past one policy interval.
  substep(0.0, 1450.0, 0.0, 0.0)
  torch.testing.assert_close(
    agility_transition.consume_landing_load_cost(env), torch.ones(1)
  )
  for _ in range(5):
    substep(0.0, 100.0, 0.0, 0.0)
  substep(0.0, 1450.0, 0.0, 0.0)
  assert agility_transition.consume_landing_load_cost(env).item() == 0.0


def test_reversal_load_tracks_one_foot_while_other_foot_stays_grounded(monkeypatch):
  feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
  robot = SimpleNamespace(
    body_names=feet,
    data=SimpleNamespace(root_link_lin_vel_b=torch.tensor([[-0.8, 0.0, 0.0]])),
  )
  term = SimpleNamespace(time_left=torch.ones(1), reverse_end=torch.zeros(1))
  env = SimpleNamespace(
    device="cpu",
    num_envs=1,
    physics_dt=0.005,
    scene={"robot": robot, "sole": SimpleNamespace(primary_names=feet)},
    command_manager=SimpleNamespace(
      get_command=lambda name: torch.tensor([[-1.2, 0.0, 0.0]]),
      get_term=lambda name: term,
    ),
  )
  cfg = SimpleNamespace(params={"sensor_name": "sole", "reversal_load": True})
  history = agility_transition.ContactEndpointHistory(cfg, env)
  env.metrics_manager = SimpleNamespace(
    cfg={"sole_endpoints": SimpleNamespace(func=history)}
  )
  loads = torch.tensor([[[250.0], [0.0]]])
  monkeypatch.setattr(
    agility_transition,
    "sole_contact_samples",
    lambda *_: (torch.zeros_like(loads), loads),
  )
  history(env, "sole", reversal_load=True)
  history(env, "sole", reversal_load=True)
  loads[0, 1, 0] = 1350.0
  history(env, "sole", reversal_load=True)
  torch.testing.assert_close(
    agility_transition.consume_landing_load_cost(env), torch.ones(1)
  )
  term.time_left.zero_()
  history(env, "sole", reversal_load=True)
  assert agility_transition.consume_landing_load_cost(env).item() == 0.0
