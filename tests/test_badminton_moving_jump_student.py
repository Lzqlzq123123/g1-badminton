import numpy as np

from supermimic.badminton.moving_jump_student import jump_features


def test_batched_training_uses_the_same_backward_differences_as_live_inference():
  rng = np.random.default_rng(12)
  pose = rng.uniform(-0.2, 0.2, (3, 4, 36))
  pose[..., 3:7] = [1, 0, 0, 0]
  previous = np.concatenate([pose[:, :1], pose[:, :-1]], axis=1)
  gaps = rng.uniform(0, 0.12, (3, 4, 2))
  launch = rng.uniform(-0.1, 0.1, (3, 4, 15))
  elapsed = np.array([1.0 / 30, 0.0335, 0.033, 0.0335])
  times = np.broadcast_to(elapsed.cumsum() - elapsed[0], (3, 4))
  offline = jump_features(pose, previous, gaps, launch, times, elapsed[None, :, None])
  for i in range(3):
    for j in range(4):
      online = jump_features(
        pose[i, j], previous[i, j], gaps[i, j], launch[i, j], times[i, j], elapsed[j]
      )
      np.testing.assert_allclose(online, offline[i, j])
  shifted = pose.copy()
  shifted[..., :2] += (4, -2)
  shifted_previous = previous.copy()
  shifted_previous[..., :2] += (4, -2)
  np.testing.assert_allclose(
    jump_features(
      shifted, shifted_previous, gaps, launch, times, elapsed[None, :, None]
    ),
    offline,
    atol=2e-14,
  )
