import numpy as np
import pytest

from supermimic.badminton.game import (
  SinglesScore,
  floor_winner,
  score_physical_point,
  service_court,
)


def test_best_of_three_deuce_cap_service_and_end_changes():
  s = SinglesScore()
  s.points = [20, 20]
  s.point(0)
  assert s.games == [0, 0] and s.points == [21, 20]
  s.point(0)
  assert s.games == [1, 0] and s.ends == [1, 0] and s.points == [0, 0] and s.server == 0
  s.points = [29, 29]
  s.point(1)
  assert s.games == [1, 1] and s.ends == [0, 1] and s.server == 1
  s.points = [10, 9]
  s.point(0)
  assert s.ends == [1, 0]
  s.point(1)
  s.point(1)
  assert s.ends == [1, 0] and s.server == 1
  s.points = [21, 20]
  s.point(0)
  assert s.winner == 0 and s.game_scores == [[22, 20], [29, 30], [22, 20]]
  with pytest.raises(ValueError):
    s.point(1)


@pytest.mark.parametrize("server,score", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_diagonal_singles_services_and_boundary_lines(server, score):
  receiver = 1 - server
  sign = 2 * receiver - 1
  xy = np.array([sign * 1.98, sign * (1 if score % 2 == 0 else -1) * 2.59])
  assert service_court(xy, receiver, score)
  assert not service_court(xy, receiver, score, strict=True)
  assert floor_winner(server, xy, True, True, score) == server
  assert floor_winner(server, xy * [1, -1], True, True, score) == receiver
  assert floor_winner(server, xy * 0.9, True, True, score) == receiver
  assert floor_winner(server, xy * 0.9, True, False, score) == server
  assert floor_winner(server, xy, False, True, score) == receiver
  assert floor_winner(server, xy * [1, 1.01], True, True, score) == receiver


def test_undecided_does_not_award_point():
  result = dict(
    initial_serve=dict(server="near", server_score=0),
    reason="fall",
    strokes=[dict(side="near", time=0.16)],
    crossings=[],
  )
  assert score_physical_point(result) is None
  result.update(
    reason="illegal_contact_or_crossing",
    terminal_contact_geoms=["far/pelvis_collision"],
  )
  assert score_physical_point(result) == 0
  result["strokes"][0]["all_feet_supported_to_contact"] = False
  assert score_physical_point(result) == 1
  result["strokes"][0]["all_feet_supported_to_contact"] = True
  result.update(
    reason="floor",
    terminal_shuttle_position=[2.7, 0.5, 0.01],
    crossings=[dict(time=0.67)],
  )
  assert score_physical_point(result) == 0
