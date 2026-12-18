import torch

from supermimic.badminton.league_memory import StrokeCredit, WinningStrokes
from supermimic.badminton.power_rl import PlayerNetwork


def inputs(starts):
  n = len(starts)
  return (
    torch.arange(n).float()[:, None].expand(n, 124),
    torch.zeros(n, 7),
    torch.zeros(n, 7, 9),
    torch.tensor(starts),
    torch.full((n,), 4),
    torch.full((n,), 4),
  )


def test_only_crossed_winner_own_policy_enters_long_term_memory():
  inp = inputs([True] * 5)
  action = torch.zeros(5, 38)
  f, z = inp[4:]
  mem = WinningStrokes(inp, action, torch.tensor([True, True, True, False, True]))
  mem.collect(
    inp,
    action,
    f,
    z,
    torch.tensor([1, 1, 0, 1, 1]),
    torch.zeros(5),
    torch.zeros(5, dtype=torch.bool),
    torch.zeros(5, dtype=torch.bool),
  )
  mem.collect(
    inputs([False] * 5),
    action,
    f,
    z,
    torch.tensor([1, 1, 0, 1, 1]),
    torch.tensor([1, 0, 0, 1, 1]),
    torch.tensor([True, True, True, True, False]),
    torch.ones(5, dtype=torch.bool),
  )
  assert mem.insertions == mem.size == 1
  assert mem.pool[0][0][0, 0] == 0
  assert not mem.valid.any()
  saved = mem.state_dict()
  restored = WinningStrokes(inp, action, mem.eligible)
  restored.load_state_dict(saved)
  assert restored.size == restored.insertions == 1
  torch.testing.assert_close(restored.pool[1][3][0], mem.pool[1][3][0])


def test_stroke_credit_pays_once_at_next_turn_excludes_frozen_and_invalid():
  inp = inputs([True] * 4)
  action = torch.zeros(4, 38)
  f, z = inp[4:]
  logp = torch.randn(4)
  done = torch.zeros(4, dtype=torch.bool)
  strokes = StrokeCredit(inp, action, torch.tensor([True, True, True, False]))
  strokes.step(inp, action, f, z, logp, torch.tensor([1.0, 1.0, 1.0, 1.0]), done, done)
  strokes.step(
    inputs([True, False, False, False]),
    action,
    f,
    z,
    logp,
    torch.tensor([-6.0, 6.0, 1.0, 6.0]),
    torch.ones_like(done),
    torch.tensor([False, False, True, False]),
  )
  actual = torch.cat([x[-1] for x in strokes.complete]).tolist()
  assert actual == [1.0, -6.0, 7.0]
  assert not strokes.active.any()


def test_option_probability_excludes_impact_motor_sampling():
  torch.manual_seed(55)
  params = inputs([True] * 5)
  policy = PlayerNetwork(124)
  act, f, z, _, _, _, lp = policy.decide(*params, option_logp=True)
  changed = act.clone()
  changed[:, :32] += 0.45
  replay = policy.decide(*params, fixed=(f, z, changed), option_logp=True)
  torch.testing.assert_close(replay[-1], lp)
  changed[:, 32:] += 0.45
  other = policy.decide(*params, fixed=(f, z, changed), option_logp=True)
  assert not torch.allclose(other[-1], lp)
