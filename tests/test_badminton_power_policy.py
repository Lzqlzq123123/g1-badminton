import torch

from supermimic.badminton.power_rl import PlayerNetwork


def test_replayed_log_likelihood_includes_the_once_per_turn_option():
  torch.manual_seed(1437)
  model = PlayerNetwork(124)
  n = 12
  x = torch.randn(n, 124)
  f = torch.randn(n, 7)
  z = torch.randn(n, 7, 9)
  decision = torch.arange(n) % 2 == 0
  held_family = torch.randint(7, (n,))
  held_zone = torch.randint(9, (n,))
  args = (x, f, z, decision, held_family, held_zone)
  act, family, zone, old_logp, _, _ = model.decide(*args)
  replay = model.decide(*args, fixed=(family, zone, act))
  torch.testing.assert_close(replay[3], old_logp)
  assert torch.equal(family[~decision], held_family[~decision])
  assert torch.equal(zone[~decision], held_zone[~decision])
  changed = act.clone()
  changed[:, 32:] += 1.0
  new_logp = model.decide(*args, fixed=(family, zone, changed))[3]
  torch.testing.assert_close(new_logp[~decision], old_logp[~decision])
  assert not torch.allclose(new_logp[decision], old_logp[decision])
