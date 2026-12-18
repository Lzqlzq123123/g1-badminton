from types import SimpleNamespace

import torch

from supermimic.badminton.mixed_court import (
  DUEL,
  PLACEMENT,
  RUN,
  MixedCounts,
  MixedCourt,
  court_assignments,
  local_corners,
  target_inputs,
)


def test_simultaneous_task_quota_is_independent_of_episode_duration_and_players():
  modes = court_assignments(torch.arange(1024))
  assert torch.bincount(modes).tolist() == [384, 384, 256]
  for chunk in modes.chunk(4):
    assert torch.bincount(chunk).tolist() == [96, 96, 64]
  corners = local_corners(torch.arange(4))
  torch.testing.assert_close(corners[:, 0], -corners[:, 1])
  assert len(corners[:, 0].unique(dim=0)) == 4


def test_assigned_landing_is_encoded_only_for_the_instructed_hitter():
  mode = torch.tensor([PLACEMENT, PLACEMENT, DUEL, RUN])
  a = torch.ones(4, 124)
  b = target_inputs(
    a.clone(),
    mode,
    torch.tensor([[5.0, -2.0]] * 4),
    torch.tensor([0, 0, 0, 0]),
    torch.tensor([0, 1, 0, 0]),
  )
  assert (a[0] != b[0]).nonzero().flatten().tolist() == [94, 100]
  torch.testing.assert_close(a[1:], b[1:])
  c = target_inputs(
    a.clone(), mode, torch.tensor([[2.0, 1.0]] * 4), torch.zeros(4), torch.zeros(4)
  )
  assert c[0, -30] != b[0, -30] and c[0, -24] != b[0, -24]


def test_run_arrival_requires_five_stable_ticks_then_ground_support_and_pays_once():
  mix = MixedCourt(2, "cpu")
  mix.mode[:] = torch.tensor([RUN, DUEL])
  m = {k: torch.zeros(2, 2) for k in ("fallen", "left_contact", "right_contact")}
  m["upright"] = torch.ones(2, 2)
  s = SimpleNamespace(metrics=m, rootq=[0, 2], rootv=[0, 2], court=torch.zeros(2, 17))
  s.court[:, 12] = 7
  sim = SimpleNamespace(
    data=SimpleNamespace(qpos=torch.zeros(2, 4), qvel=torch.zeros(2, 4))
  )
  env = SimpleNamespace(
    scene={"power": SimpleNamespace(data=s)},
    sim=sim,
    episode_length_buf=torch.zeros(2),
    step_dt=0.02,
  )
  for _ in range(5):
    assert mix.finish(env).tolist() == [False, True]
  m["right_contact"][:] = 1
  assert mix.finish(env).tolist() == [True, True]
  assert mix.just_arrived[0].tolist() == [True, True]
  mix.finish(env)
  assert not mix.just_arrived.any()


def test_only_physical_first_shot_own_legal_landing_counts():
  mix = MixedCourt(5, "cpu")
  mix.last_mode[:] = torch.tensor([PLACEMENT, PLACEMENT, PLACEMENT, PLACEMENT, DUEL])
  done = torch.ones(5, dtype=torch.bool)
  s = SimpleNamespace(
    last_court=torch.zeros(5, 17),
    last_metrics={"hits": torch.tensor([[1, 0], [0, 0], [1, 1], [1, 0], [1, 0]])},
  )
  s.last_court[:, 12] = torch.tensor([1, 1, 1, 2, 1])
  s.last_court[:, 13:15] = torch.tensor([3.0, 4.0])
  actual, error = mix.first_shot_landing(s, done, ~done)
  assert actual.tolist() == [True, False, False, False, False]
  assert error.tolist() == [5.0] * 5


def test_revisiting_ground_cannot_repeat_run_pace_or_foot_exchange_bonuses():
  mix = MixedCourt(1, "cpu")
  mix.run_goal[:, :, 0] = 2.0
  mix.best_gap[:] = 2.0
  metrics = {
    k: torch.zeros(1, 2)
    for k in (
      "fallen",
      "left_contact",
      "right_contact",
      "hits",
      "legal_returns",
      "last_root_x",
      "last_root_y",
    )
  }
  metrics["upright"] = torch.ones(1, 2)
  sensor = SimpleNamespace(
    metrics=metrics,
    last_metrics=metrics,
    rootq=[0, 2],
    rootv=[0, 2],
    court=torch.zeros(1, 17),
    last_court=torch.zeros(1, 17),
  )
  qpos = torch.zeros(1, 4)
  env = SimpleNamespace(
    scene={"power": SimpleNamespace(data=sensor)},
    sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos, qvel=torch.zeros_like(qpos))),
    episode_length_buf=torch.zeros(1),
    step_dt=0.02,
  )
  done = torch.zeros(1, dtype=torch.bool)
  zeros = torch.zeros(1, 2)

  def move(x):
    previous = qpos.reshape(1, 2, 2).clone()
    qpos[:, ::2] = x
    metrics["last_root_x"][:] = x
    mix.finish(env)
    return mix.rewards(
      sensor, zeros, previous, zeros, done, done, exchange=torch.ones_like(zeros)
    )

  first = move(0.04)
  backward = move(0.0)
  revisited = move(0.04)
  # The first approach earns speed and a physical exchange. The exact same
  # exchange on an already covered stretch earns only signed distance and time.
  torch.testing.assert_close(
    first, torch.full_like(zeros, 0.088 + 0.064 + 0.18 - 0.008)
  )
  torch.testing.assert_close(revisited, torch.full_like(zeros, 0.088 - 0.008))
  torch.testing.assert_close(backward + revisited, torch.full_like(zeros, -0.016))
  assert (move(0.08) > revisited).all()


def test_numerical_terminations_are_counted_separately_for_each_mode():
  mix = MixedCourt(6, "cpu")
  mix.last_mode[:] = torch.tensor([RUN, PLACEMENT, PLACEMENT, DUEL, DUEL, DUEL])
  done = torch.tensor([True, True, True, True, True, False])
  bad = torch.tensor([True, True, False, False, True, False])
  sensor = SimpleNamespace(
    last_court=torch.zeros(6, 17),
    last_metrics={k: torch.zeros(6, 2) for k in ("hits", "legal_returns", "fallen")},
  )
  counts = MixedCounts("cpu")
  counts.add(mix, sensor, done, bad)
  report = counts.report()
  for mode, valid in (("run", 0), ("placement", 1), ("duel", 1)):
    assert report[mode]["numerical_failures"] == 1
    assert report[mode]["episodes"] == valid
