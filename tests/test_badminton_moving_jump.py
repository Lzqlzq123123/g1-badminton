import numpy as np

from supermimic.badminton.moving_jump_skill import MovingJumpSkill


def test_jump_residual_reaches_only_the_selected_robots_legs_during_its_motor_phase():
  policy = MovingJumpSkill(np.arange(15) / 20, 0.0005)
  command = np.linspace(-0.5, 0.5, 60)
  original = command.copy()
  actuators = np.arange(31, 46)
  policy.apply(actuators, command, 0.675)
  indices = set(np.flatnonzero(command != original))
  assert indices == {31, 32, 34, 35, 36, 37, 38, 40, 41, 42}
  np.testing.assert_allclose((command - original)[31:37], (command - original)[37:43])
  policy.apply(actuators, original, 2.0)
  np.testing.assert_array_equal(original, np.linspace(-0.5, 0.5, 60))
