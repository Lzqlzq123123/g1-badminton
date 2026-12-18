from types import SimpleNamespace

import torch
from torch import nn

from supermimic.badminton.league_ppo import (
  NAMES,
  archive_generation,
  atomic_save,
  sliced,
)
from supermimic.badminton.mixed_court import DUEL, PLACEMENT, RUN, court_assignments
from supermimic.badminton.power_rl import update
from supermimic.badminton.reply_curriculum import ReplyCounts, reply_weights


def test_reply_quota_preserves_policy_ownership_and_reset_subsets():
  ids = torch.arange(1024)
  base = court_assignments(ids)
  more = court_assignments(ids, reply_courts=1024)
  assert torch.bincount(base).tolist() == [384, 384, 256]
  for quarter in more.chunk(4):
    assert torch.bincount(quarter).tolist() == [48, 48, 160]
  selected = torch.tensor([800, 212, 599, 19])
  assert torch.equal(more[selected], court_assignments(selected, reply_courts=1024))


def test_stage_latches_use_current_receivers_and_never_cross_auto_reset():
  court = torch.zeros(10, 17)
  court[:, 0] = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])
  court[:, 8] = torch.tensor([0, 1, 1, 2, 2, 3, 2, 1, 1, 1])
  court[1, 6] = 1
  court[3, 6] = 1
  court[6, 1] = 1
  court[7, 12] = 1
  crosses = torch.tensor(
    [[0, 0], [0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [1, 1], [1, 0], [1, 0], [0, 1]]
  )
  modes = torch.tensor([DUEL] * 8 + [RUN, PLACEMENT])
  weight = reply_weights(modes, court, crosses)
  court.zero_()
  crosses.zero_()
  assert torch.equal(reply_weights(modes, court, crosses), torch.ones_like(weight))
  assert weight.tolist() == [
    [1, 1],
    [1, 1],
    [2, 1],
    [1, 1],
    [1, 4],
    [4, 1],
    [1, 1],
    [1, 1],
    [1, 1],
    [1, 1],
  ]
  flat = weight.T.reshape(-1)
  assert sliced((flat,), slice(0, 7))[0].tolist() == [1, 1, 2, 1, 1, 4, 1]
  assert sliced((flat,), slice(12, 20))[0].tolist() == [1, 1, 4, 1, 1, 1, 1, 1]


def test_terminal_telemetry_counts_ordinals_once_and_excludes_irrelevant_rows():
  c = ReplyCounts("cpu")
  mode = torch.tensor([DUEL, DUEL, DUEL, RUN, DUEL])
  m = {
    "hits": torch.tensor([[1, 1], [2, 1], [0, 0], [2, 1], [2, 1]]),
    "legal_returns": torch.tensor([[1, 0], [2, 1], [0, 0], [2, 1], [2, 1]]),
  }
  done = torch.tensor([1, 1, 1, 1, 1], dtype=torch.bool)
  invalid = torch.tensor([0, 0, 0, 0, 1], dtype=torch.bool)
  c.finish(mode, m, done, invalid, torch.tensor([0, 1, -1, 0, 0]))
  c.finish(mode, m, ~done, invalid, torch.tensor([0, 1, -1, 0, 0]))
  sample = [[(torch.tensor([w, 1.0]),)] for w in (2.0, 4.0)]
  r = c.report(sample)
  assert r["completed_points_with_hit_1_2_3"] == [2, 2, 1]
  assert r["completed_points_with_legal_cross_1_2_3"] == [2, 1, 1]
  assert r["near_far_losses_by_final_crosses_0_1_2plus"] == [[0, 0], [0, 1], [1, 0]]
  assert r["live_ppo"]["near"]["raw_rows_by_weight"] == [1, 1, 0]
  assert r["live_ppo"]["far"] == dict(
    raw_rows_by_weight=[1, 0, 1], total_live_rows=2, objective_weight_sum=5
  )


def test_actor_gradient_only_uses_weight_of_original_action_after_shuffle(monkeypatch):
  class Policy(nn.Module):
    def __init__(self):
      super().__init__()
      self.logratio = nn.Parameter(torch.zeros(3))

    def decide(self, x, fp, zp, de, hf, hz, saved):
      i = x.long()
      assert torch.equal(saved[2], 3 * x)
      base = x * 0.11
      return None, None, None, self.logratio[i] + base, 0 * x, 0 * x

  model = Policy()
  x = torch.arange(3).float()
  z = torch.zeros(3)
  r = torch.tensor([-1.0, 0.0, 1.0])
  w = torch.tensor([1.0, 2.0, 4.0])
  batch = [(x, z, z, z, z, z, 3 * x, z, z, 0.11 * x, z, r, torch.ones_like(z), w)]
  targets = []
  value_loss = nn.functional.smooth_l1_loss

  def capture(v, y):
    targets.extend(y.tolist())
    return value_loss(v, y)

  monkeypatch.setattr(nn.functional, "smooth_l1_loss", capture)
  update(
    model,
    torch.optim.SGD(model.parameters(), lr=0),
    batch,
    z,
    SimpleNamespace(epochs=1, minibatch=3),
  )
  expected_grad = -w * (r - r.mean()) / (r.std() + 1e-6) / w.sum()
  torch.testing.assert_close(model.logratio.grad, expected_grad)
  assert sorted(targets) == [-1.0, 0.0, 1.0]


def test_completed_generation_is_immutable_after_later_atomic_saves(tmp_path):
  names = [*(n + ".pt" for n in NAMES), "resume.pt"]
  for name in names:
    atomic_save(tmp_path / name, dict(iteration=408))
  first = archive_generation(tmp_path, 408)
  assert all((first / n).stat().st_ino == (tmp_path / n).stat().st_ino for n in names)
  for name in names:
    atomic_save(tmp_path / name, dict(iteration=416))
  assert archive_generation(tmp_path, 408) == first
  next_archive = archive_generation(tmp_path, 416)
  for name in names:
    assert torch.load(first / name, weights_only=True)["iteration"] == 408
    assert torch.load(next_archive / name, weights_only=True)["iteration"] == 416
