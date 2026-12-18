import numpy as np

from supermimic.badminton.expressive_swing import ExpressiveSwing, weights


def test_predicted_and_live_motor_offsets_match_without_touching_impact_targets():
  pl = object.__new__(ExpressiveSwing)
  pl.swing_guard = 0.22
  pl.swing_start = np.array([0.0, -10.0])
  pl.swing_eta = np.array([1.0, -10.0])
  pl.swing_contact = np.array([-10.0, 0.5])
  pl.swing_scale = 1.0
  pl.swing_shape = np.array([[[0.4, -0.3], [-0.2, 0.6]], [[0.3, -0.2], [-0.4, 0.5]]])
  pl.swing_axes = [np.array([0, 1]), np.array([2, 3])]
  pl.swing_bounds = [np.array([[-0.8, -0.8], [0.8, 0.8]])] * 2
  clock = np.linspace(0.45, 1.22, 100)
  batch = np.full((2, len(clock), 5), 0.08)
  pl.add_swing(batch, clock, 0, clock - 1.0)
  live = []
  for t in clock:
    cmd = np.full(5, 0.08)
    pl.add_swing(cmd, t, 0)
    live.append(cmd)
  np.testing.assert_allclose(batch[0], live)
  np.testing.assert_allclose(batch[1], live)
  assert np.all(batch[:, :, -1] == 0.08)
  assert np.all(batch[:, (clock >= 0.78) & (clock <= 1.033), :2] == 0.08)
  assert batch[0, :, 0].max() > 0.40 and batch[0, :, 0].min() < -0.10
  assert batch[0, :, 3].max() > 0.50


def test_phase_envelopes_have_continuous_edges_and_contact_recovery():
  time = np.linspace(-1, 1, 20001)
  back, follow = weights(time, np.ones_like(time), guard=0.22)
  assert np.max(np.abs(np.diff(back))) < 0.002
  assert np.max(np.abs(np.diff(follow))) < 0.002
  assert (back[(time >= -0.22)] == 0).all()
  assert (follow[time <= 0.033] == 0).all()
  assert (follow[time >= 0.356] == 0).all()
