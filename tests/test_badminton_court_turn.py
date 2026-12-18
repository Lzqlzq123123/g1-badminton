from types import SimpleNamespace

import numpy as np

from supermimic.badminton.court_turn import (
  CourtTurnActor,
  CourtTurnPolicy,
  rotate,
  wrap,
)


def court_state():
  court = SimpleNamespace(
    pelves=[0, 1],
    heading=(0, np.pi),
    turn_live=True,
    active_receiver=0,
    arrival_time=1.1,
    goals=np.array([[-2.0, 1.8], [2.5, 0.0]]),
    walkers=[SimpleNamespace(angular=3), SimpleNamespace(angular=9)],
    point_start_time=0.0,
  )
  court.planner = SimpleNamespace(
    interception=np.array([-1.9, 1.85, 1.15]),
    arms=[SimpleNamespace(handed=-1), SimpleNamespace(handed=1)],
    _pelvis_offset=lambda side: (
      np.array([0.4, 0.34]) if side == 0 else np.array([-0.4, 0.34])
    ),
    time_origin=0.0,
  )
  data = SimpleNamespace(
    time=0.0,
    xpos=np.array([[-2.5, 0.0, 0.75], [2.5, 0.0, 0.75]]),
    xmat=np.array([np.eye(3).ravel(), np.diag([-1.0, -1.0, 1.0]).ravel()]),
    qvel=np.zeros(12),
  )
  return court, data


def test_chase_switches_strike_heading_and_stops_turning_after_recovery():
  court, data = court_state()
  p = CourtTurnPolicy()
  heading, rate = p.command(court, data, 0)
  assert heading > 1.15 and rate > 0.95
  data.time = 1.1
  assert 0.4 < p.command(court, data, 0)[0] < heading
  assert abs(wrap(p.command(court, data, 1)[0] - np.pi)) < 1e-8
  nominal = court.planner._pelvis_offset(0)
  np.testing.assert_allclose(
    p.intercept_offset(court, data, 0, court.planner.interception, 0.0, nominal),
    nominal,
  )
  assert not np.allclose(
    p.intercept_offset(court, data, 0, court.planner.interception, 0.85, nominal),
    nominal,
  )
  court.turn_live = False
  assert p.command(court, data, 0) == (0.0, 0.95)


def test_online_policy_replay_same_seed_and_serialization(tmp_path):
  theta = np.zeros((2, CourtTurnActor.nfeatures, len(CourtTurnActor.policies)))
  theta[0, 1] = [-0.2, 0.1, 1.1]
  actor = CourtTurnActor(theta)
  court, data = court_state()
  actor.reset(61)
  target = court.planner.interception.copy()
  actor.begin(court, data, 0, target, 0.8, court.planner._pelvis_offset(0))
  path = tmp_path / "turn.json"
  actor.save(path)
  revived = CourtTurnPolicy.load(path)
  revived.reset(61)
  revived.begin(court, data, 0, target, 0.8, court.planner._pelvis_offset(0))
  assert revived.decisions == actor.decisions
  original = list(revived.decisions)
  for _ in range(5):
    revived.command(court, data, 0)
    revived.command(court, data, 1)
  assert original == revived.decisions
  np.testing.assert_allclose(rotate(rotate(target[:2], 0.55), -0.55), target[:2])
