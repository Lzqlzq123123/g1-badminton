"""Check the boundaries between distinct courts, policy owners and points."""

from types import SimpleNamespace

import torch
from torch import nn

from supermimic.badminton.league_ppo import compete, competitive_reward, sliced
from supermimic.badminton.power_rl import PlayerController, update


def test_auto_reset_preserves_sampled_tactics_in_rollout_views():
  # The controller takes ownership of these very tensors in drive(). The league
  # keeps slice views for training, exactly as shown here, until the PPO update.
  families = torch.tensor([1, 2, 3, 5])
  zones = torch.tensor([3, 8, 1, 7])
  saved = sliced((families, zones), slice(0, 2))
  ctl = SimpleNamespace(
    env=SimpleNamespace(step_dt=0.02),
    fam=families,
    zone=zones,
    history=torch.ones(4, 2, 3),
    previous=torch.ones(4, 2),
    last_action=torch.ones(4, 32),
    jump=torch.ones(4),
    swing=torch.ones(4),
    ground_lock=torch.ones(4, dtype=torch.bool),
    last_hits=torch.ones(4),
    closest=torch.ones(4),
    last_cross=torch.ones(4),
    turn=torch.ones(4, dtype=torch.long),
    prev_family=torch.zeros(4, dtype=torch.long),
    option=torch.ones(4, 6),
  )
  PlayerController.after(ctl, torch.tensor([True, False]))
  assert torch.equal(saved[0], torch.tensor([1, 2]))
  assert torch.equal(saved[1], torch.tensor([3, 8]))
  assert ctl.fam.tolist() == [4, 2, 4, 5]
  assert ctl.zone.tolist() == [4, 8, 4, 7]
  assert ctl.history[:, 0, 0].tolist() == [0, 1, 0, 1]
  assert ctl.prev_family.tolist() == [-1, 0, -1, 0]


def test_compete_preserves_court_order_and_owns_only_live_rows():
  class Actor:
    def __init__(self, label):
      self.label = label

    def decide(self, state, **kwargs):
      return state, torch.full_like(state, self.label)

  n = 8
  ids, policy = compete(
    [Actor(0), Actor(1)], [Actor(2), Actor(3)], (torch.arange(2 * n),), n
  )
  assert torch.equal(ids, torch.arange(2 * n))
  assert policy.tolist() == [0] * 6 + [2] * 2 + [3] * 2 + [1] * 6
  rewards = torch.stack((ids[:n], -ids[:n]), dim=1).T.reshape(-1)
  assert rewards[:6].tolist() == list(range(6))
  assert rewards[10:].tolist() == [-k for k in range(2, 8)]


def test_missing_external_feed_never_pays_idle_opponent():
  metrics = dict(
    legal_returns=torch.zeros(1, 2),
    rack_distance=torch.ones(1, 2),
    hits=torch.zeros(1, 2),
    fallen=torch.zeros(1, 2),
  )
  sensor = SimpleNamespace(last_metrics=metrics, last_court=torch.zeros(1, 16))
  sensor.last_court[:, 12] = 7  # unplayed_feed
  stats = dict(
    receiving=torch.tensor([[True, False]]),
    new_turn=torch.tensor([[False, False]]),
    nearest=torch.ones(1, 2),
  )
  reward, won = competitive_reward(
    sensor, stats, torch.zeros(1, 2), torch.tensor([True]), torch.tensor([False])
  )
  assert won.item() == -1
  assert reward[0, 1].item() == 0
  assert reward[0, 0].item() < 0


def test_gae_never_propagates_the_next_points_score(monkeypatch):
  # Each lane terminates on a different tick. Capture the target values fed to
  # the actual critic loss despite the random order of the training minibatch.
  class Critic(nn.Module):
    def __init__(self):
      super().__init__()
      self.bias = nn.Parameter(torch.tensor(0.0))

    def decide(self, x, *args):
      marker = x.reshape(-1) + self.bias
      zero = marker * 0
      return None, None, None, zero, marker, zero

  model = Critic()
  batch = []
  for tick, (reward, done) in enumerate((([6, -6], [1, 0]), ([100, -100], [0, 1]))):
    ids = torch.arange(2, dtype=torch.float32) + 2 * tick
    zeros = torch.zeros(2)
    batch.append(
      (
        ids,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        torch.tensor(reward).float(),
        torch.tensor(done).float(),
      )
    )
  targets = {}
  actual_loss = nn.functional.smooth_l1_loss

  def capture(val, ret):
    targets.update(zip(val.detach().tolist(), ret.tolist(), strict=True))
    return actual_loss(val, ret)

  monkeypatch.setattr(nn.functional, "smooth_l1_loss", capture)
  update(
    model,
    torch.optim.SGD(model.parameters(), lr=0),
    batch,
    torch.tensor([2.0, 3.0]),
    SimpleNamespace(epochs=1, minibatch=4),
  )
  expected = [6.0, -6.0 - 0.99 * 0.95 * 100, 100 + 0.99 * 2, -100.0]
  torch.testing.assert_close(
    torch.tensor([targets[i] for i in range(4)]), torch.tensor(expected)
  )
