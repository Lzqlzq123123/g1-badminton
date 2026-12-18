from supermimic.badminton.duel_coverage import service_exchange, summarize


def test_opening_spread_is_not_credited_as_in_point_return_movement():
  def point(contacts):
    return dict(contacts=contacts, seconds=2.0, path_m=[1.0, 2.0], winner=-1)

  result, first, _ = summarize(
    [
      point([[0, -1.0, -2.0, 1.0], [1, 2.0, 0.0, 1.0], [0, -2.0, -2.0, 1.0]]),
      point([[1, 5.0, 2.0, 1.0], [0, -2.0, -2.0, 1.0]]),
      point([]),
    ]
  )
  assert len(first) == 2 and result["points_with_opponent_reply"] == 2
  near = result["sides"]["near"]
  assert near["real_reply_contacts"] == 2 and near["span_depth_width_m"] == [0, 0]
  assert near["same_player_successive_contact_distance_m"] == dict(
    count=1, median=1.0, p90=1.0, max=1.0
  )
  assert (
    result["sides"]["far"]["same_player_successive_contact_distance_m"]["count"] == 0
  )


def test_third_shot_requires_a_physical_serve_and_its_own_legal_crossing():
  point = dict(
    initial_serve={"type": "native_racket_service", "server": "near"},
    strokes=[
      {"kind": "service", "time": 1, "side": "near"},
      {"time": 2, "side": "far"},
      {"time": 3, "side": "near"},
      {"time": 4, "side": "far"},
    ],
    crossings=[dict(time=4.5, within_singles=True, cork_clearance_m=0.10)],
  )
  stats = service_exchange([point, {**point, "initial_serve": {"type": "feed"}}])
  assert (
    stats["physical_service_points"] == stats["points_with_server_third_contact"] == 1
  )
  assert stats["points_with_legal_third_crossing"] == 0
  point["crossings"].append(dict(time=3.5, within_singles=True, cork_clearance_m=0.1))
  assert service_exchange([point])["points_with_legal_third_crossing"] == 1
