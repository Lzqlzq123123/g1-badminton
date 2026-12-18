import pytest

from supermimic.badminton.game import score_physical_point, summarize_singles


@pytest.mark.parametrize(
  ("reason", "geoms", "crossings", "winner", "counts"),
  [
    ("illegal_contact_or_crossing", ["net"], [], 1, (0, 1, 0)),
    (
      "illegal_contact_or_crossing",
      ["far/pelvis_collision"],
      [{"time": 0.50}],
      0,
      (1, 0, 0),
    ),
    ("time_limit", [], [], None, (0, 0, 1)),
  ],
)
def test_unreturned_service_uses_observed_outcome(
  reason, geoms, crossings, winner, counts
):
  point = dict(
    initial_serve=dict(server="near", server_score=0, feet_inside_diagonal_boxes=True),
    reason=reason,
    terminal_contact_geoms=geoms,
    strokes=[
      dict(
        side="near",
        time=0.11,
        all_feet_supported_to_contact=True,
        whole_shuttle_top_m=0.99,
        outgoing_velocity=[5, 0, 3],
      )
    ],
    crossings=crossings,
  )
  assert score_physical_point(point) == winner
  tally = summarize_singles([point])
  assert (
    tally["legal_serves"],
    tally["service_faults"],
    tally["undetermined_serves"],
  ) == counts
  assert tally["racket_serves"] == 1
  assert tally["actual_receiver_contacts"] == 0
