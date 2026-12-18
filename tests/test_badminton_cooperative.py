import mujoco
import numpy as np


def test_both_free_standing_players_stay_upright_without_external_forces():
  from supermimic.badminton.cooperative import CooperativeCourt

  court = CooperativeCourt()
  data = court.new_data()
  for _ in range(100):
    mujoco.mj_step(court.model, data, nstep=100)
    for side in ("near", "far"):
      pelvis = data.body(side + "/pelvis")
      assert pelvis.xpos[2] > 0.68
      assert pelvis.xmat[8] > 0.95
  assert not np.any(data.xfrc_applied)
  assert not np.any(data.qfrc_applied)


def test_continuous_match_uses_one_shuttle_and_alternating_physical_returns():
  from supermimic.badminton.cooperative import CooperativeCourt
  from supermimic.badminton.match import play_match
  from supermimic.badminton.stroke import StrokePlanner

  court = CooperativeCourt()
  with StrokePlanner(court) as planner:
    result = play_match(court, planner, seed=19, seconds=4)
  assert result["returns"] >= 3
  assert result["reason"] == "time_limit"
  assert result["serves"] == 1
  hitters = [h["side"] for h in result["strokes"]]
  assert all(a != b for a, b in zip(hitters, hitters[1:], strict=False))


def test_fitted_stroke_prior_changes_with_incoming_velocity_and_round_trips(tmp_path):
  from supermimic.badminton.stroke_model import StrokeModel

  features = np.linspace(-2, 2, 15)[:, None]
  actions = np.column_stack([0.05 * features[:, 0]] * 6)
  learned = StrokeModel.fit(features, actions)
  path = tmp_path / "model.npz"
  learned.save(path)
  loaded = StrokeModel.load(path)
  assert loaded.predict(np.array([1.3]))[2] - loaded.predict(np.array([-1.3]))[2] > 0.1


def test_left_handed_player_uses_the_left_arm_and_opponents_real_forehand():
  from supermimic.badminton.cooperative import CooperativeCourt
  from supermimic.badminton.stroke import StrokePlanner

  court = CooperativeCourt(hands=("left", "right"))
  model = court.model
  assert (
    model.body_parentid[model.body("near/racket").id]
    == model.body("near/left_wrist_yaw_link").id
  )
  with StrokePlanner(court, workers=1) as planner:
    assert all("near/left_" in model.actuator(int(i)).name for i in planner.arms[0].a)
    assert planner.receiver_y(0) > 0 and planner.receiver_y(1) > 0


def test_video_policy_conditions_on_reachable_side_and_motor_observations():
  from supermimic.badminton.athletes import PlayerStyle

  counts = np.ones((3, 7, 3))
  counts[0, 0, 0] = 2000
  counts[1, 1, 2] = 2000
  motor = {"travel": 0.5, "peak_speed": 4.2, "elbow_flexion": 1.25, "wrist_height": 0.1}
  player = PlayerStyle("test", counts, np.ones((7, 7)), {"high": motor, "low": motor})
  rng = np.random.default_rng(1)
  fore = player.decide(-0.5, 1.25, 3, None, rng)
  back = player.decide(0.45, 1.22, 3, None, rng)
  assert fore.family == "lift" and back.family == "smash"
  assert fore.crossing_height > back.crossing_height
  assert fore.elbow_bias > 0


def test_response_distillation_preserves_opponents_last_stroke_and_line():
  from supermimic.badminton.athletes import PlayerStyle, TacticalStudent
  from supermimic.scripts.train_badminton_styles import distill

  counts = np.ones((3, 7, 3))
  responses = np.zeros((3, 7, 3, 7, 3))
  responses[0, 1, 0, 3, 2] = 28
  responses[0, 1, 2, 6, 0] = 26
  teacher = PlayerStyle(
    "test", counts, np.ones((7, 7)), {}, responses, np.zeros((4, 7))
  )
  student, kl = distill(teacher)
  assert isinstance(student, TacticalStudent)
  assert kl < 0.02
  assert student.probabilities(0, 1, ("smash", "straight"))[3, 2] > 0.5
  assert student.probabilities(0, 1, ("smash", "cross"))[6, 0] > 0.5


def test_straight_and_cross_choose_opposite_lanes_for_either_incoming_wing():
  from supermimic.badminton.stroke import receiving_lanes

  inner, middle, outer = receiving_lanes(-0.4)
  assert outer - inner > 0.20
  np.testing.assert_allclose(receiving_lanes(0.9), [outer, middle, inner])
  np.testing.assert_allclose(receiving_lanes(middle), [middle, middle, middle])


def test_overlapping_video_motifs_count_distinct_timestamps_once():
  from supermimic.scripts.train_badminton_styles import match_counts

  pair = "A1|fh|smash|straight>B1|bh|block|cross"
  occurrences = [dict(rallyId="r1", timestampSeconds=t) for t in (12.0, 15.0)]
  match = dict(
    sideA=[],
    sideB=[dict(slug="lin-dan", label="B1", drilldowns={"used": {}})],
    shotPatterns=dict(
      three=[dict(key=pair + ">A1|fh|net|middle", occurrences=occurrences)],
      five=[
        dict(
          key=pair + ">A1|fh|net|middle>B1|bh|lift|straight>A1|fh|clear|middle",
          occurrences=occurrences[:1],
        )
      ],
    ),
  )
  _, responses, _ = match_counts(match, "lin_dan")
  assert responses[1, 1, 0, 3, 2] == 2
  assert responses.sum() == 3


def test_extra_family_only_annotations_update_choices_without_inventing_line_labels():
  from supermimic.badminton.athletes import FAMILIES, PlayerStyle

  counts = np.ones((3, 7, 3)) * np.array([2.0, 3.0, 5.0])
  pairs = np.ones((7, 7))
  smash, block = FAMILIES.index("smash"), FAMILIES.index("block")
  pairs[smash, block] = 100
  profile = PlayerStyle("player", counts, np.ones((7, 7)), {}, extra_family_pairs=pairs)
  base = profile.probabilities(0)
  result = profile.probabilities(0, ("smash", "straight"))
  assert result[block].sum() > base[block].sum()
  np.testing.assert_allclose(result[block] / result[block].sum(), [0.2, 0.3, 0.5])


def test_rearcourt_counts_only_reweight_observed_subset_and_keep_conditional_lines():
  from supermimic.badminton.athletes import FAMILIES, PlayerStyle

  counts = np.arange(1, 64).reshape(3, 7, 3).astype(float)
  rear = np.array([[6, 90, 4], [12, 2, 7], [5, 11, 3]])
  style = PlayerStyle("test", counts, np.zeros((7, 7)), {}, rear_counts=rear)
  base = style.action_probabilities(0, 2, None)
  actual = style.action_probabilities(0, 2, None, rear_court=True)
  observed = [FAMILIES.index(k) for k in ("clear", "smash", "drop")]
  np.testing.assert_allclose(actual.sum(), 1)
  np.testing.assert_allclose(actual[observed].sum(), base[observed].sum())
  np.testing.assert_allclose(
    actual / actual.sum(axis=1)[:, None], base / base.sum(axis=1)[:, None]
  )
  other = [k for k in range(len(FAMILIES)) if k not in observed]
  np.testing.assert_allclose(actual[other], base[other])
  assert actual[FAMILIES.index("smash")].sum() > base[FAMILIES.index("smash")].sum()


def test_mobile_prior_roundtrip_keeps_motion_context_distinct_from_planted_state(
  tmp_path,
):
  from supermimic.badminton.stroke_model import StrokeModel
  from supermimic.scripts.train_mobile_badminton import MobilePrior

  rng = np.random.default_rng(338)
  xy = rng.normal(size=(15, 12))
  base = StrokeModel.fit(xy, rng.normal(size=(15, 6)))
  mobile = np.column_stack([xy, rng.normal(size=(15, 9))])
  y = np.array([base.predict(q) for q in xy]) + mobile[:, -1, None]
  model = MobilePrior(base).fit(mobile, y)
  path = tmp_path / "moving.npz"
  model.save(path)
  restored = MobilePrior.load(path)
  np.testing.assert_allclose(restored.predict(mobile[3]), model.predict(mobile[3]))
  remote = mobile[3].copy()
  remote[-9:] += 100
  np.testing.assert_allclose(restored.predict(remote), base.predict(xy[3]))
