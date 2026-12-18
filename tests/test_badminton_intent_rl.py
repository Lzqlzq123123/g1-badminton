import numpy as np
import torch

from supermimic.badminton.intent_rl import IntentPolicy, features


def test_batched_intent_coordinates_and_actions_match_scalar_policy():
  knots = np.column_stack([np.linspace(-1.7, 1.7, 10), np.linspace(0.9, 5.9, 10)])
  policy = IntentPolicy("lin_dan", knots, np.full(7, 1 / 7))
  own = torch.tensor([[-2.4, 0.35], [0.0, 3.4], [2.1, 6.3]])
  opp = torch.tensor([[1.6, 5.7], [-0.5, 3.8], [0.9, 2.1]])
  previous = torch.tensor([-1, 7, 1])
  contact = torch.tensor([-1, 0, 2])
  batched = policy.encode_batch(own, opp, previous, contact)
  scalar = np.stack(
    [
      policy.context(a.numpy(), b.numpy(), p, c)
      for a, b, p, c in zip(
        own, opp, [None, "service", "smash"], [None, "fh", "ath"], strict=True
      )
    ]
  )
  np.testing.assert_allclose(batched.numpy(), scalar, atol=2e-7)
  assert not batched[0, 5:].any() and batched[1, 12] and batched[1, 13]
  family, grid, line = policy(batched)
  assert family.shape == (3, 7) and grid.shape == (3, 7, 9) and line.shape == (3, 7, 3)
  (family.sum() + grid.sum() + line.sum()).backward()
  assert (
    policy.family.weight.grad.abs().sum() > 0
    and policy.zone.weight.grad.abs().sum() > 0
  )
  np.testing.assert_array_equal(
    features(previous="serve"), features(previous="service")
  )
