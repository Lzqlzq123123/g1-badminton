import numpy as np
import pytest

from supermimic.badminton.mixed_report import COL, FIELDS, compare, point_row, summarize


def opening(mode="placement"):
  return dict(
    mode=mode,
    seed=11,
    court=1,
    receiver=0,
    fingerprint="abc",
    root_xy=[[-3, 0], [3, 0]],
    yaw=[0, np.pi],
    run_goal=[[-1, -1], [1, 1]],
    landing_goal=[5, 1],
    receive_target=[-2.5, 1],
  )


def frames(n):
  arr = np.zeros((n, 2, len(FIELDS)))
  arr[:, :, COL["upright"]] = 1
  arr[:, :, COL["last_root_x"]] = [-3, 3]
  return arr


def test_ground_contact_restores_per_variant_and_allows_explicit_comparison(tmp_path):
  import torch

  from supermimic.badminton.league_ppo import NAMES
  from supermimic.badminton.mixed_eval import ground_contact, load_players
  from supermimic.badminton.power_rl import PlayerNetwork

  ck = dict(input_dim=124, network=PlayerNetwork(124).state_dict(), iteration=401)
  for name in NAMES:
    torch.save(ck, tmp_path / (name + ".pt"))
  _, older = load_players(tmp_path, "cpu")
  assert ground_contact(older) == "direct"
  for side, name in enumerate(NAMES):
    setting = {"ground_contact": "geometric"}
    fields = setting if side == 0 else {"config": setting}
    torch.save(dict(ck, **fields), tmp_path / (name + ".pt"))
  _, newer = load_players(tmp_path, "cpu")
  assert ground_contact(newer) == "geometric"
  assert ground_contact(newer, "direct") == "direct"
  with pytest.raises(ValueError, match="disagree"):
    ground_contact([older[0], newer[1]])


def strike(a, t, side, cross=None):
  a[t:, side, COL["hits"]] += 1
  a[t:, side, COL["hit_x"]] = 3 if side else -3
  if cross is not None:
    a[cross:, side, COL["legal_returns"]] += 1


def test_physical_landing_only_and_first_episode_prefix():
  a = frames(9)
  strike(a, 0, 0, 1)
  strike(a, 5, 1, 6)  # an unrelated auto-reset opening
  r = point_row(opening(), a, 4, dict(reason="landed_in", winner=0, xy=[5, 1]), 0.02)
  assert r["first_hit"] and r["first_crossed"] and r["first_legal_floor"]
  assert len(r["shots"]) == 1 and not r["first_intercepted"]
  assert r["first_floor_error_m"] == 0
  report = summarize([r])
  assert report["within_0p75m_of_goal_and_legal"] == 1
  assert report["whole_body"]["fallen_athletes"] == 0


def test_repeated_hitter_cannot_receive_credit_for_first_landing():
  a = frames(9)
  strike(a, 0, 0, 1)
  strike(a, 3, 1, 4)
  strike(a, 6, 0, 7)
  r = point_row(opening(), a, 9, dict(reason="landed_in", winner=0, xy=[5, 1]), 0.02)
  assert r["legal_floor"] == [5, 1] and r["first_intercepted"]
  assert not r["first_floor"] and not r["first_legal_floor"]
  assert summarize([r])["first_floor_error_m_legal_only"]["n"] == 0


def test_unplayed_feed_no_point_no_target_credit_and_invalid_cross_rejected():
  a = frames(2)
  r = point_row(
    opening(), a, 2, dict(reason="unplayed_feed", winner=None, xy=[5, 1]), 0.02
  )
  assert r["winner"] is None and not r["first_hit"] and not r["first_floor"]
  a[1, 0, COL["legal_returns"]] = 1
  with pytest.raises(ValueError, match="crossing without"):
    point_row(opening(), a, 2, dict(reason="landed_in", winner=0, xy=[5, 1]), 0.02)


def test_stability_gate_and_paired_fingerprints():
  a = frames(9)
  a[:, :, COL["last_root_x"]] = [-1, 1]
  a[:, :, COL["last_root_y"]] = [-1, 1]
  a[:, :, COL["left_contact"]] = 1
  a[:5, 1, COL["vx"]] = 1.4
  a[4, 0, COL["upright"]] = 0.6
  a[8, 1, COL["fallen"]] = 1
  terminal = dict(reason="run_end", winner=None, xy=[0, 0])
  r = point_row(opening("run"), a, 9, terminal, 0.02)
  assert [p["entered_radius"] for p in r["movement"]] == [True, True]
  assert [p["settled"] for p in r["movement"]] == [False, False]
  a[4, 0, COL["upright"]] = 1
  s = point_row(opening("run"), a, 9, terminal, 0.02)
  assert s["movement"][0]["settled_s"] == 0.1
  assert (
    compare([r], [s])["after_minus_before"]["settled_athlete_fraction"]["mean_change"]
    == 0.5
  )
  with pytest.raises(ValueError, match="different initial"):
    compare([r], [dict(s, fingerprint="different")])


def test_running_flight_requires_alternating_actual_feet_while_fast():
  a = frames(5)
  a[:, :, COL["vx"]] = 1.6
  a[:, 0, COL["left_contact"]] = [1, 0, 0, 0, 1]
  a[:, 0, COL["right_contact"]] = [0, 0, 1, 0, 0]
  a[:, :, COL["left_clearance"] : COL["right_clearance"] + 1] = 0.03
  r = point_row(
    opening("run"), a, 5, dict(reason="run_end", winner=None, xy=[0, 0]), 0.02
  )
  assert r["movement"][0]["consecutive_fast_flight_exchanges"] == 2
  assert r["movement"][1]["consecutive_fast_flight_exchanges"] == 0


def test_running_thresholds_apply_to_same_forward_bout():
  a = frames(12)
  a[:, 0, COL["vx"]] = 1.6
  a[:, 0, COL["left_contact"]] = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
  a[:, 0, COL["right_contact"]] = [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
  a[:, :, COL["left_clearance"] : COL["right_clearance"] + 1] = 0.03
  terminal = dict(reason="run_end", winner=None, xy=[0, 0])
  assert point_row(opening("run"), a, 12, terminal, 0.02)["movement"][0][
    "sampled_forward_run"
  ]
  a[:, 0, COL["vx"]] = 1.3
  a[:, 0, COL["vy"]] = 1.1
  p = point_row(opening("run"), a, 12, terminal, 0.02)["movement"][0]
  assert p["consecutive_fast_flight_exchanges"] == 2 and not p["sampled_forward_run"]


def test_unloaded_feet_cannot_settle():
  a = frames(8)
  a[:, :, COL["last_root_x"]] = [-1, 1]
  a[:, :, COL["last_root_y"]] = [-1, 1]
  terminal = dict(reason="run_end", winner=None, xy=[0, 0])
  assert not point_row(opening("run"), a, 8, terminal, 0.02)["movement"][0]["settled"]
  a[7, 0, COL["right_contact"]] = 1
  assert (
    point_row(opening("run"), a, 8, terminal, 0.02)["movement"][0]["settled_s"] == 0.16
  )


def test_video_slip_rejects_a_fast_sliding_exchange_pair():
  from supermimic.badminton.mixed_video import check_fast_bouts

  v = np.full(12, 1.6)
  up = np.ones(12, dtype=bool)
  left = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
  right = [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
  contact = np.column_stack((left, right)).astype(bool)
  gap = np.full((12, 2), 0.03)
  slip = np.full((12, 2), 0.05)
  clean = check_fast_bouts(v, up, contact, gap, slip)
  assert clean["pairs_with_all_measured_stances_below_0p25_m_s"] == 1
  slip[3, 1] = 0.90
  slipping = check_fast_bouts(v, up, contact, gap, slip)
  assert slipping["adjacent_transfer_pairs"] == 1
  assert slipping["pairs_with_all_measured_stances_below_0p25_m_s"] == 0


def test_numerical_failure_never_gives_a_new_point_or_a_zeroed_measurement():
  a = frames(2)
  a[0, 0, COL["last_root_x"]] = np.nan
  r = point_row(opening(), a, 2, dict(reason="numerical", winner=None, xy=[0, 0]), 0.02)
  assert r["movement"] == [None, None] and r["winner"] is None and r["shots"] == []
  assert summarize([r])["athletes_without_valid_samples"] == 2


def test_walking_change_between_flown_left_to_right_transfers_breaks_streak():
  from supermimic.badminton.mixed_report import exchange_counts
  from supermimic.badminton.mixed_video import check_fast_bouts

  left = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], bool)
  right = np.array([0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1], bool)
  up = np.ones(12, bool)
  assert exchange_counts(up, left, right, ~left & ~right, 0.02) == (2, 1)
  video = check_fast_bouts(
    np.full(12, 1.6),
    up,
    np.stack((left, right), 1),
    np.full((12, 2), 0.03),
    np.zeros((12, 2)),
  )
  assert video["adjacent_transfer_pairs"] == 0
