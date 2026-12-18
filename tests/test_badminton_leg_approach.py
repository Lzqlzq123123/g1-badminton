from types import SimpleNamespace

import numpy as np
import pytest

from supermimic.badminton.placement_match import PlacementCourt


def test_timed_leg_gain_preserves_off_ball_recovery_and_tapers_before_contact():
  court = SimpleNamespace(
    leg_phase="timed",
    arrival_time=1.0,
    active_receiver=0,
    pelves=[0, 1],
    goals=np.array([[1.0, 0.0], [-1.0, 0.0]]),
  )
  data = SimpleNamespace(time=0.5, xpos=np.zeros((2, 3)))
  assert PlacementCourt.leg_gain(court, data, 0) == 1.0
  data.time = 0.65
  assert PlacementCourt.leg_gain(court, data, 0) == pytest.approx(0.5)
  data.time = 0.82
  assert PlacementCourt.leg_gain(court, data, 0) == 0.0
  assert PlacementCourt.leg_gain(court, data, 1) == 1.0
  court.leg_phase = "travel"
  court.goals[1] = [-0.1, 0]
  assert PlacementCourt.leg_gain(court, data, 1) == 0.0
