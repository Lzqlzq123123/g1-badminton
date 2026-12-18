import copy
import json
from types import SimpleNamespace

import numpy as np

from supermimic.badminton.leg_control import StrideWeights, install_leg_control


class TestCourt:
  __test__ = False

  def __init__(self):
    self.model = SimpleNamespace(actuator_ctrlrange=np.tile([-4, 4], (30, 1)))
    self.walkers = self.new_walkers()

  @staticmethod
  def new_walkers():
    result = []
    for i in range(2):
      observations = np.zeros((6, 86))
      observations[-1, 1] = 1.25
      observations[-1, 12] = -1
      result.append(
        SimpleNamespace(
          action=np.zeros(15),
          history=observations,
          actuators=np.arange(15 * i, 15 * i + 15),
        )
      )
    return result

  def drive(self, data, ctrl):
    ctrl[:] = 0.1


def test_shadow_drives_only_its_walkers_and_motor_controls():
  live = TestCourt()
  install_leg_control(live, weights=StrideWeights())
  shadow = copy.copy(live)
  shadow.walkers = shadow.new_walkers()
  ctrl = np.zeros(30)
  shadow.drive(None, ctrl)
  assert not hasattr(live.walkers[0], "stride_input")
  assert not np.allclose(ctrl[:12], 0.1)
  np.testing.assert_array_equal(ctrl[[12, 13, 14, 27, 28, 29]], 0.1)
  next_ctrl = np.zeros_like(ctrl)
  live.drive(None, next_ctrl)
  np.testing.assert_array_equal(next_ctrl, ctrl)
  live.drive(None, next_ctrl)
  np.testing.assert_array_equal(next_ctrl, ctrl)


def test_settling_jump_and_disabled_side_pass_through():
  court = TestCourt()
  install_leg_control(court, weights=StrideWeights())
  ctrl = np.zeros(30)
  court.settling = True
  court.drive(None, ctrl)
  np.testing.assert_array_equal(ctrl, 0.1)
  court.settling = False
  court.leg_gain = lambda d, side: float(side == 0)
  court.drive(None, ctrl)
  assert not np.allclose(ctrl[:12], 0.1)
  np.testing.assert_array_equal(ctrl[15:], 0.1)
  court.jump_side = 0
  court.drive(None, ctrl)
  np.testing.assert_array_equal(ctrl, 0.1)


def test_legacy_file_keeps_locomotion_input_unchanged(tmp_path):
  path = tmp_path / "policy.json"
  gains = dict(crouch=0.01, swing_flex=0.09, hip_separation=0.11, side_reach=0.04)
  path.write_text(json.dumps({"weights": gains}))
  legacy = StrideWeights.load(path)
  assert legacy.legacy_flex
  assert (legacy.lower_height, legacy.speed_boost, legacy.knee_contrast) == (
    0.0,
    0.0,
    0.0,
  )
  gains.update(lower_height=0.0573, speed_boost=0.306)
  path.write_text(json.dumps({"weights": gains}))
  deployed = StrideWeights.load(path)
  training = StrideWeights(**{k: np.float64(v) for k, v in gains.items()})
  assert not deployed.legacy_flex
  assert type(training.speed_boost) is float
  assert training == deployed


def test_support_protects_the_loaded_foot_and_survives_mid_tick_branch():
  import mujoco

  from supermimic.badminton.footwork import G1Footwork
  from supermimic.badminton.jump import JumpPrimitive
  from supermimic.badminton.leg_control import residual, swing_leg_weight
  from supermimic.badminton.leg_training import ProbeCourt

  court = ProbeCourt()
  model = court.model
  weights = StrideWeights()
  install_leg_control(court, weights=weights)
  court.protect_support = True
  data = court.new_data()
  walker = court.walkers[0]
  native_feet = JumpPrimitive(court, 0)
  np.testing.assert_allclose(
    swing_leg_weight([-0.01, 0.003, 0.0205, 0.038, 0.08]), [0, 0, 0.5, 1, 1]
  )
  for tick in range(150):
    court.commands[:, 1] = 0 if tick < 25 else 0.65
    court.drive(data, data.ctrl)
    np.testing.assert_array_equal(
      walker.last_sole_clearance, native_feet.sole_clearance(data)
    )
    gate = swing_leg_weight(walker.last_sole_clearance)
    if tick > 25 and np.min(gate) == 0 and np.max(gate) == 1:
      raw = residual(walker.history, 1.0, weights).reshape(2, 6)
      actual = (data.ctrl[walker.actuators[:12]] - walker.targets[:12]).reshape(2, 6)
      np.testing.assert_array_equal(actual[gate == 0], 0)
      np.testing.assert_allclose(actual[gate == 1], raw[gate == 1], atol=1e-12)
      assert np.linalg.norm(actual[gate == 1]) > 0.01
      break
    mujoco.mj_step(model, data, nstep=40)
  else:
    raise AssertionError("Expected a supported foot opposite a raised foot")
  # Fork inside the 20 ms hold, after the physical soles have already moved.
  mujoco.mj_step(model, data, nstep=10)
  shadow = copy.copy(court)
  shadow.walkers = [G1Footwork(model, s) for s in ("near", "far")]
  for dst, src in zip(shadow.walkers, court.walkers, strict=True):
    dst.restore(src.snapshot())
    assert not np.shares_memory(dst.last_sole_clearance, src.last_sole_clearance)
  branched = mujoco.MjData(model)
  mujoco.mj_copyData(branched, model, data)
  for _ in range(121):
    court.drive(data, data.ctrl)
    shadow.drive(branched, branched.ctrl)
    np.testing.assert_array_equal(data.ctrl, branched.ctrl)
    mujoco.mj_step(model, data)
    mujoco.mj_step(model, branched)
  np.testing.assert_array_equal(data.qpos, branched.qpos)
