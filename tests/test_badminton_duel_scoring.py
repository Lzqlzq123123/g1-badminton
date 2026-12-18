import numpy as np
import pytest
import torch
import warp as wp

from supermimic.badminton.duel_scoring import (
  native_outcome,
  point_rewards,
  power_reasons,
  power_winners,
)
from supermimic.badminton.power_task import _COURT_SIZE, FIELDS, IDX, _measure


@pytest.mark.parametrize("hitter", [0, 1])
def test_native_floor_and_fault_attribution(hitter):
  sides = ("near", "far")
  sign = 1 - 2 * hitter
  shot = {"side": sides[hitter], "time": 0.6}
  log = dict(
    reason="floor",
    strokes=[shot],
    crossings=[{"time": 0.8}],
    terminal_floor_contact_xyz=[4 * sign, 2.59, 0],
  )
  assert native_outcome(log)["winner"] == hitter
  log["terminal_floor_contact_xyz"][1] += 0.001
  assert native_outcome(log)["winner"] == 1 - hitter
  log.update(
    reason="illegal_contact_or_crossing",
    terminal_contact_geoms=[sides[1 - hitter] + "/foot_collision"],
  )
  assert native_outcome(log)["winner"] == hitter
  log["terminal_contact_geoms"] = [sides[hitter] + "/strings"]
  assert native_outcome(log)["winner"] == 1 - hitter
  log.update(terminal_contact_geoms=[], terminal_failed_crossing=True)
  assert native_outcome(log)["winner"] == 1 - hitter
  log.update(reason="fall", fallen_sides=[sides[hitter]])
  assert native_outcome(log)["winner"] == 1 - hitter
  for unscored in [
    dict(reason="fall", fallen_sides=list(sides)),
    dict(reason="time_limit"),
    dict(strokes=[]),
  ]:
    assert native_outcome(log | unscored)["winner"] is None


def test_physical_service_fault_and_supplied_feed_have_different_credit():
  log = dict(strokes=[], reason="no_racket_contact")
  assert native_outcome(log)["winner"] is None
  log["initial_serve"] = dict(
    type="native_racket_service", server="far", server_score=0
  )
  assert native_outcome(log)["winner"] == 0
  log.update(
    strokes=[dict(side="far", time=0.1)],
    reason="floor",
    crossings=[dict(time=0.4)],
    terminal_floor_contact_xyz=[-0.8, -0.3, 0.01],
  )
  assert native_outcome(log)["winner"] == 0


def test_solver_step_winners_are_symmetric_latched_and_auditable():
  # A batch at 0.5ms resolution with controlled sensor signals, both court ends.
  cases = (
    "in",
    "out",
    "under",
    "body",
    "double_hit",
    "fall",
    "both_fall",
    "tape_then_air",
    "missing_feed",
    "hit",
    "floor_at_fall",
    "unidentified_contact",
  )
  count = len(cases) * 2
  q = np.zeros((count, 21), np.float32)
  q[:, [5, 6, 12, 13]] = [0.76, 1, 0.76, 1]
  q[:, 7:10] = 0
  q[:, 14:17] = 0
  v = np.zeros_like(q)
  state = np.zeros((count, _COURT_SIZE), np.float32)
  s = np.zeros((count, 2, len(FIELDS)), np.float32)
  sig = np.zeros((count, 11), np.float32)
  table = np.zeros((2, 22), np.int32)
  for i in (0, 1):
    table[i, [0, 1, 2, 3, 4, 5, 20, 21]] = [
      3 + i * 7,
      3 + i * 7,
      0,
      3 + i,
      5 + i,
      7 + i,
      1,
      9 + i,
    ]
  expected = []
  reasons = []
  for owner in (0, 1):
    for k, case in enumerate(cases):
      j = owner * len(cases) + k
      sign = 1 - 2 * owner
      q[j, :3] = [2 * sign, 0.15, 1.1]
      state[j, 0] = 1 - owner
      state[j, 3:6] = q[j, :3]
      state[j, 8:10] = [1, owner]
      who = -1
      code = 0
      if case in ("in", "out", "missing_feed", "floor_at_fall"):
        sig[j, [0, 2]] = 1
        who, code = owner, 1
        if case == "out":
          q[j, 1] = 2.60
          who, code = 1 - owner, 2
        if case == "floor_at_fall":
          q[j, 5 + 7 * owner] = 0.3
        if case == "missing_feed":
          state[j, 8:10] = [0, -1]
          who, code = -1, 7
      elif case == "under":
        state[j, 6] = 1
        state[j, 3] = -sign * 0.01
        q[j, :3] = [sign * 0.01, 0.1, 1.2]
        who, code = 1 - owner, 3
      elif case == "double_hit":
        sig[j, [0, 3 + owner, 9 + owner]] = 1
        who, code = 1 - owner, 4
      elif case == "body":
        sig[j, [0, 9 + 1 - owner]] = 1
        who, code = owner, 5
      elif case in ("fall", "both_fall"):
        q[j, 5 + 7 * owner] = 0.34
        who, code = 1 - owner, 6
        if case == "both_fall":
          q[j, 5 + 7 * (1 - owner)] = 0.30
          who, code = -1, 8
      elif case == "tape_then_air":
        sig[j, [0, 1]] = 1
      elif case == "hit":
        sig[j, [0, 3 + 1 - owner, 9 + 1 - owner]] = 1
      elif case == "unidentified_contact":
        sig[j, 0] = 1
        code = 8
      expected.append(who)
      reasons.append(code)

  def array(data, dtype=float):
    return wp.array(data, dtype=dtype, device="cpu")

  vel, signals = array(v), array(sig)
  court, metrics = array(state), array(s)
  xyz = array(np.zeros((count, 1, 3), np.float32), wp.vec3)
  mat = array(np.zeros((count, 1, 3, 3), np.float32), wp.mat33)
  inputs = [
    array(q),
    vel,
    signals,
    xyz,
    mat,
    xyz,
    array(table, int),
    array(np.zeros((2, 14, 2), np.float32), wp.vec2),
    0,
    0,
    0,
    1,
    2,
    2,
    1,
    0.0005,
    1.524,
    0.026,
    3.05,
    2.59,
    6.7,
    court,
    metrics,
  ]
  wp.launch(_measure, count, inputs=inputs, device="cpu")
  observed = wp.to_torch(court)
  expected = torch.tensor(expected)
  assert torch.equal(power_winners(observed), expected)
  assert torch.equal(power_reasons(observed), torch.tensor(reasons))
  assert not point_rewards(expected).sum(-1).any()
  for owner in (0, 1):
    idx = owner * len(cases) + cases.index("hit")
    assert wp.to_torch(metrics)[idx, 1 - owner, IDX["hits"]] == 1
    np.testing.assert_allclose(
      wp.to_torch(metrics)[idx, 1 - owner, IDX["hit_x"] : IDX["hit_z"] + 1], q[idx, :3]
    )
  # Later physics can produce floor and falls in rows that already ended.
  old = observed.clone()
  inputs[2] = array(np.ones_like(sig))
  wp.launch(_measure, count, inputs=inputs, device="cpu")
  ended = power_reasons(old) != 0
  assert torch.equal(observed[ended, 11:16], old[ended, 11:16])
