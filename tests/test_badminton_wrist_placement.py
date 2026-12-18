from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.badminton.scene import PHYSICS_DT
from supermimic.badminton.wrist_bandit import context, reward
from supermimic.badminton.wrist_placement import apply_wrist, bank


@pytest.mark.parametrize("mirror", [1, -1])
def test_wrist_at_impact_is_independent_of_other_joints(mirror):
  arm = SimpleNamespace(
    a=np.arange(2, 9),
    joint_mirror=np.array([1, 1, 1, 1, mirror, 1, mirror]),
    lead=np.full(7, 0.03),
  )
  commands = np.full((3, 401, 12), 0.1)
  original = commands.copy()
  actions = np.zeros((3, 6))
  actions[1, 0] = 0.20
  actions[2, 5] = 2.0
  impact = 300
  apply_wrist(commands, arm, impact * PHYSICS_DT, actions, np.tile([-1, 1], (12, 1)))
  np.testing.assert_array_equal(commands[0], original[0])
  np.testing.assert_array_equal(commands[:, 0], original[:, 0])
  np.testing.assert_array_equal(commands[:, :, :6], original[:, :, :6])
  np.testing.assert_array_equal(commands[:, :, 9:], original[:, :, 9:])
  np.testing.assert_allclose(commands[1, impact, 6:9], [0.1 + mirror * 0.2, 0.1, 0.1])
  np.testing.assert_allclose(commands[2, impact, 6:9], [0.1, 0.1, 0.1 + mirror * 0.06])


def test_calibration_matches_batch_and_single_observation():
  obs = np.zeros((4, 12))
  anchors = np.zeros((4, 9, 6))
  for n in (1, 9):
    np.testing.assert_allclose(
      context(obs, anchors[:, :n])[1], context(obs[1], anchors[1, :n])
    )


def test_offline_returns_prefer_legal_on_target_actual_touchdowns():
  targets = torch.tensor([[2.0, 1.0], [5.0, -1.0]])
  outcomes = torch.tensor(
    [[[1, 1, 2, 1, 0.2, 2], [1, 1, 5, -1, 0.2, 3], [1, 0, 2, 1, 0.2, 2]]],
    dtype=torch.float32,
  ).expand(2, -1, -1)
  values = reward(outcomes, targets, torch.tensor([False, True]))
  assert values.argmax(1).tolist() == [0, 1]
  assert values.argmin(1).tolist() == [2, 2]
  np.testing.assert_array_equal(bank(7)[0], np.zeros(6))
