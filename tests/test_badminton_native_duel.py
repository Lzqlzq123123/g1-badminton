import numpy as np

from supermimic.badminton.native_duel import (
  N_FEATURES,
  WEIGHT_SHAPE,
  distribution,
  update,
)


def test_live_winner_gains_probability_and_frozen_loser_receives_no_update():
  actors = np.zeros(WEIGHT_SHAPE)
  obs = [1.0, *([0.0] * (N_FEATURES - 1))]
  turns = [dict(side=s, time_s=0.5 * s, obs=obs, action=2) for s in range(2)]
  point = dict(
    decisions=turns,
    strokes=[dict(side="near", time=0.22)],
    crossings=[dict(time=0.4, cork_clearance_m=0.18, within_singles=True)],
    winner=0,
    trainable=[True, False],
  )
  before = distribution(actors[0], obs)[2]
  n = update(actors, np.zeros((2, *WEIGHT_SHAPE)), np.zeros(2), [point], 1, 0.04)
  assert n == [1, 0]
  assert distribution(actors[0], obs)[2] > before
  np.testing.assert_array_equal(actors[1], 0)
  actors.fill(0)
  point["trainable"][1] = True
  update(actors, np.zeros((2, *WEIGHT_SHAPE)), np.zeros(2), [point], 1, 0.04)
  assert distribution(actors[1], obs)[2] < before


def test_timeout_without_legal_return_does_not_update():
  obs = [1.0, *([0.0] * (N_FEATURES - 1))]
  point = dict(
    decisions=[dict(side=0, time_s=0, obs=obs, action=0)],
    strokes=[],
    crossings=[],
    winner=None,
    trainable=[True, True],
  )
  actors = np.zeros(WEIGHT_SHAPE)
  assert update(actors, np.zeros((2, *WEIGHT_SHAPE)), np.zeros(2), [point], 1, 0.1) == [
    0,
    0,
  ]
  np.testing.assert_array_equal(actors, 0)


def test_reception_reward_credits_actual_legal_return_and_skips_opening_service():
  from supermimic.badminton.native_duel_receive import credits

  row = dict(
    winner=0,
    reception_decisions=[
      dict(side=1, obs=[1], action=0, time_s=0.1),
      dict(side=0, obs=[1], action=1, time_s=1.2),
    ],
    strokes=[
      dict(side="near", time=0.05),
      dict(side="far", time=1.15),
    ],
    crossings=[
      dict(time=0.60, cork_clearance_m=0.2, within_singles=True),
      dict(time=1.55, cork_clearance_m=0.1, within_singles=True),
    ],
    miss_diagnostics=[],
  )
  first, second = credits(row)
  # The losing receiver still earned observed contact and net-crossing credit.
  assert np.isclose(first[-1], -0.15)
  # The server's initial contact precedes this retrieval decision.
  assert second[-1] == 1.0


def test_open_court_wrist_repair_prefers_predicted_clearance_then_native_cost(
  monkeypatch,
):
  from types import SimpleNamespace

  from supermimic.badminton.native_duel import DuelPlanner, RoleMatchPlanner

  planner = object.__new__(DuelPlanner)
  planner.court = SimpleNamespace(duel_repair_face=True)
  flight = np.array(
    [
      [1, 0, 0, 0, 0, 0, 1.1, 0.9],  # Tracks the desired depth but hits the net.
      [1, 1, 0, 0, 0, 0, 1.7, 1.0],  # High miss distance from requested landing.
      [1, 1, 0, 0, 0, 0, 1.7, 2.0],  # Better of the two successful returns.
      [0, 0, 0, 0, 0, 0, 1.8, 1.0],  # A missed swing cannot receive return credit.
    ]
  )
  cost = np.array([0.01, 22, 15, 50])
  monkeypatch.setattr(RoleMatchPlanner, "predict", lambda *args: (cost, flight))
  r, _ = planner.predict(None, 0, None, None, 0)
  assert r.argsort().tolist() == [2, 1, 0, 3]
  planner.court.duel_repair_face = False
  np.testing.assert_array_equal(planner.predict(None, 0, None, None, 0)[0], cost)
