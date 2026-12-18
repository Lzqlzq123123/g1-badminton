from types import SimpleNamespace

import mujoco
import numpy as np
import pytest


def test_free_g1_uses_limited_leg_motors_to_take_off_and_land():
  from supermimic.badminton.cooperative import CooperativeCourt
  from supermimic.badminton.jump import JumpPrimitive

  court = CooperativeCourt(hands=("left", "right"))
  model = court.model
  for side in (0, 1):
    jump = JumpPrimitive(court, side)
    data = court.new_data()
    mujoco.mj_step(model, data, nstep=1000)
    standing = data.xpos[jump.pelvis, 2]
    root = model.joint(jump.side + "/floating_base_joint")
    assert root.type[0] == mujoco.mjtJoint.mjJNT_FREE
    mask = np.ones(model.nu, dtype=bool)
    mask[jump.legs] = False
    times = np.arange(540) * 0.005
    controls = jump.controls(court.ready, times)
    np.testing.assert_array_equal(
      controls[:, mask], np.broadcast_to(court.ready[mask], (len(times), mask.sum()))
    )
    max_clearance = max_pelvis_rise = longest = consecutive = 0.0
    for ctrl in controls:
      data.ctrl[:] = ctrl
      mujoco.mj_step(model, data, nstep=10)
      if not jump.feet_on_floor(data).any():
        consecutive += 0.005
        longest = max(longest, consecutive)
        max_clearance = max(max_clearance, jump.sole_clearance(data).min())
        max_pelvis_rise = max(max_pelvis_rise, data.xpos[jump.pelvis, 2] - standing)
      else:
        consecutive = 0.0
      assert np.all(data.actuator_force >= model.actuator_forcerange[:, 0] - 1e-7)
      assert np.all(data.actuator_force <= model.actuator_forcerange[:, 1] + 1e-7)
    assert max_clearance > 0.10
    assert max_pelvis_rise > 0.07
    assert longest > 0.25
    assert jump.feet_on_floor(data).all()
    assert data.xmat[jump.pelvis, 8] > 0.995
    assert abs(data.xpos[jump.pelvis, 2] - standing) < 0.02
    assert not np.any(data.xfrc_applied) and not np.any(data.qfrc_applied)


@pytest.mark.parametrize("side", [0, 1])
def test_prescribed_attack_leaves_all_of_the_defenders_motors_under_live_control(side):
  from supermimic.badminton.attack_search import FrontStrike
  from supermimic.badminton.front_defense import FrontCourt, LiveMatch
  from supermimic.badminton.scene import SIDES
  from supermimic.badminton.smash_rl import StrikeActor, attack_position

  court = FrontCourt(hands=("left", "right"))
  court.seed = 78856
  court.shift = attack_position(court, 1.6)
  court.attack = FrontStrike(court, side, StrikeActor(), np.zeros((2, 7)))
  try:
    env = LiveMatch(court, court.seed, 2)
    assert int(env.judge.receiver.item()) == side
    assert env.foot.side == SIDES[1 - side]
    ctrl = court.ready + 0.02
    expected = ctrl.copy()
    for i in range(court.model.nu):
      if court.model.actuator(i).name.startswith(SIDES[side] + "/"):
        expected[i] = env.commands[0, i]
    env.step(ctrl)
    np.testing.assert_array_equal(env.data.ctrl, expected)
  finally:
    court.attack.close()


def test_counter_arm_preserves_extended_landing_commands():
  from supermimic.badminton.body_smash import BodySmash

  swing_steps, landing_steps = 2240, 2720
  dt = 0.0005
  servo = SimpleNamespace(
    dt=dt,
    time=np.arange(swing_steps) * dt,
    horizon=0.655,
    body_mirror=1,
    body_a=np.arange(5),
    model=SimpleNamespace(actuator_ctrlrange=np.tile([-3.0, 3.0], (6, 1))),
  )
  base = np.zeros((landing_steps, 6))
  base[swing_steps:, :] = 0.12
  branch = BodySmash.body_commands(
    servo, base, np.array([[0.65, 0.14, 0.3, 0.45, 0.35, 0.0]])
  )[0]
  np.testing.assert_array_equal(branch[swing_steps:], base[swing_steps:])
  np.testing.assert_array_equal(branch[:, -1], base[:, -1])
  assert np.max(np.abs(branch[:swing_steps, 0])) > 0.5
