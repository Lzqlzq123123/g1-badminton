import numpy as np
import torch

from supermimic.badminton.motion_reward import MotionReward, pose_features


def test_projected_coco_limbs_keep_racket_hand_and_anatomical_knees():
  # Both projected shoulders are at height 1 and both hips at height 0.
  p = torch.tensor(
    [
      [-0.2, 1.0],
      [0.2, 1.0],
      [-0.5, 1.0],
      [0.4, 1.0],
      [-0.8, 1.0],
      [0.4, 1.3],
      [-0.15, 0],
      [0.15, 0],
      [-0.15, -0.4],
      [0.15, -0.4],
      [-0.15, -0.8],
      [0.45, -0.4],
    ]
  )
  x = pose_features(p.expand(2, -1, -1), torch.tensor([0, 1]))
  assert x[0, 0] < 0.02 and abs(x[1, 0] - np.pi / 2) < 0.02
  torch.testing.assert_close(x[0, :2], x[1, :2].flip(0))
  torch.testing.assert_close(x[0, 2:4], x[1, 2:4])
  assert x[0, 2] < 0.02 and abs(x[0, 3] - np.pi / 2) < 0.02
  torch.testing.assert_close(x[:, 4], torch.tensor([0.0, 0.3]))


def test_reward_masks_missing_limbs_and_inactive_time():
  m = MotionReward(torch.zeros(2, 2, 8, 4, 5), torch.ones(2, 2, 8, 4, 5), 12.3)
  x = torch.zeros(5, 5)
  x[0, 0] = torch.nan
  x[0, 1] = torch.inf
  x[1, :3] = torch.nan
  y = m.style_reward(
    x,
    torch.tensor([0, 1, 0, 1, 0]),
    torch.tensor([0, 1, 0, 1, 6]),
    torch.tensor([0.0, 0.0, 0.3, float("nan"), -0.065]),
  )
  torch.testing.assert_close(y, torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0]))
