import mujoco
import numpy as np
import pytest

from supermimic.badminton.scene import _court, shuttle_spec


@pytest.fixture(scope="module")
def court():
  spec = mujoco.MjSpec()
  spec.attach(shuttle_spec(), prefix="shuttle/", frame=spec.worldbody.add_frame())
  _court(spec)
  return spec.compile()


@pytest.mark.parametrize(
  "name,axis,minimum,maximum",
  [
    ("far_back", 0, 6.66, 6.70),
    ("near_back", 0, -6.70, -6.66),
    ("singles_positive", 1, 2.55, 2.59),
    ("singles_negative", 1, -2.59, -2.55),
    ("doubles_positive", 1, 3.01, 3.05),
    ("doubles_negative", 1, -3.05, -3.01),
    ("far_short_service", 0, 1.98, 2.02),
    ("near_short_service", 0, -2.02, -1.98),
    ("far_long_doubles", 0, 5.90, 5.94),
    ("near_long_doubles", 0, -5.94, -5.90),
    ("far_centre", 1, -0.02, 0.02),
    ("near_centre", 1, -0.02, 0.02),
  ],
)
def test_compiled_line_edges_include_the_full_stripe(
  court, name, axis, minimum, maximum
):
  name = "mark/" + name
  if mujoco.mj_name2id(court, mujoco.mjtObj.mjOBJ_SITE, name) >= 0:
    mark = court.site(name)
  else:
    mark = court.geom(name)
    assert mark.contype[0] == mark.conaffinity[0] == 0
  np.testing.assert_allclose(
    mark.pos[axis] + np.array([-1, 1]) * mark.size[axis], [minimum, maximum], atol=1e-12
  )


def test_centre_stripes_stop_at_service_lines(court):
  for side, endpoints in (("near", [-6.70, -1.98]), ("far", [1.98, 6.70])):
    mark = court.site("mark/" + side + "_centre")
    np.testing.assert_allclose(
      mark.pos[0] + np.array([-1, 1]) * mark.size[0], endpoints
    )


def test_default_net_keeps_frozen_physical_height(court):
  net = court.geom("net")
  assert net.pos[2] + net.size[2] == pytest.approx(1.524)
  assert 2 * net.size[2] == pytest.approx(0.760)
  assert 2 * net.size[1] == pytest.approx(6.10)


@pytest.mark.parametrize(
  "y, height, touches",
  [
    (0.0, 1.545, False),
    (2.59, 1.545, True),
    (-2.59, 1.545, True),
    (2.59, 1.571, False),
  ],
)
def test_optional_panels_have_real_height_at_the_wings(y, height, touches):
  from supermimic.badminton.curved_net import add_panels, curved_model, net_top

  spec = mujoco.MjSpec()
  spec.attach(shuttle_spec(), prefix="shuttle/", frame=spec.worldbody.add_frame())
  _court(spec)
  add_panels(spec)
  model = spec.compile()
  assert curved_model(model)
  assert net_top(y, True) == pytest.approx(1.524 if y == 0 else 1.543137705)
  d = mujoco.MjData(model)
  d.qpos[:3] = [-0.10, y, height]
  d.qpos[3:] = [2**-0.5, 0, -(2**-0.5), 0]
  d.qvel[:3] = [8.0, 0.0, 0.08]
  mujoco.mj_forward(model, d)
  touched = False
  for _ in range(55):
    mujoco.mj_step(model, d)
    touched |= bool(d.sensor("net_contact").data[0] > 0)
  assert touched == touches


def test_shadow_court_keeps_the_live_net_even_when_default_is_flat(monkeypatch):
  from supermimic.badminton.curved_net import ENV, add_panels, curved_model
  from supermimic.badminton.placement_match import UninterceptedFlight

  monkeypatch.setenv(ENV, "flat")
  spec = mujoco.MjSpec()
  spec.attach(shuttle_spec(), prefix="shuttle/", frame=spec.worldbody.add_frame())
  _court(spec)
  add_panels(spec)
  assert curved_model(UninterceptedFlight(spec.compile()).model)


def test_cli_net_override_is_local_and_does_not_leak_between_threads(monkeypatch):
  import os
  from concurrent.futures import ThreadPoolExecutor
  from threading import Barrier

  from supermimic.badminton import placement_match
  from supermimic.badminton.curved_net import (
    ENV,
    curved_model,
    field_profile,
    select_net,
  )
  from supermimic.badminton.scene import make_scene_cfg

  def configured_net():
    spec = mujoco.MjSpec()
    spec.attach(shuttle_spec(), prefix="shuttle/", frame=spec.worldbody.add_frame())
    field_profile(make_scene_cfg(1)).spec_fn(spec)
    return curved_model(spec.compile())

  choices = []
  monkeypatch.setattr(
    placement_match, "run", lambda args: choices.append(configured_net())
  )
  monkeypatch.delenv(ENV, raising=False)
  argv = ["--mode", "reference", "--seed", "1", "--out", "/tmp"]
  placement_match.main([*argv, "--net-profile", "bwf"])
  placement_match.main(argv)
  assert choices == [True, False]
  assert ENV not in os.environ
  monkeypatch.setenv(ENV, "bwf")
  placement_match.main([*argv, "--net-profile", "flat"])
  placement_match.main(argv)
  assert choices == [True, False, False, True]
  barrier = Barrier(2)

  def inspect(profile):
    with select_net(profile):
      barrier.wait()
      return configured_net()

  with ThreadPoolExecutor(max_workers=2) as pool:
    assert list(pool.map(inspect, ["flat", "bwf"])) == [False, True]
  assert os.environ[ENV] == "bwf"
