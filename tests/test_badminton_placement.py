"""Copying a spinning shuttle out of an intercepted rally preserves its real landing."""

import mujoco
import numpy as np
import pytest

from supermimic.badminton.cooperative import CooperativeCourt
from supermimic.badminton.placement_match import UninterceptedFlight


@pytest.fixture(scope="module")
def empty_and_robot_courts():
  court = CooperativeCourt(hands=("left", "right"))
  return UninterceptedFlight(court.model), court


@pytest.mark.parametrize(
  "position, velocity, spin, touches_net",
  [
    ([-2, 0.2, 1.25], [10, 1.3, 6], [4, -7, 18], False),
    ([-2, -1.2, 1.3], [14, 2.5, 4], [30, 3, -10], False),
    ([-0.5, 0, 1.35], [5, 0, 0], [-12, 4, -20], True),
  ],
)
def test_unintercepted_landing_matches_original_scene(
  empty_and_robot_courts, position, velocity, spin, touches_net
):
  empty, court = empty_and_robot_courts
  model = court.model
  data = court.new_data()
  # Keep both articulated robots in the original model but outside this flight.
  for side, lateral in (("near", 20), ("far", -20)):
    root = model.joint(side + "/floating_base_joint").qposadr[0]
    data.qpos[root + 1] = lateral
  ball = model.joint("shuttle/root")
  q, v = ball.qposadr[0], ball.dofadr[0]
  data.qpos[q : q + 7] = [*position, 0.5, 0.5, 0.5, 0.5]
  data.qvel[v : v + 6] = [*velocity, *spin]
  mujoco.mj_forward(model, data)
  clone = empty.trace(data.qpos[q : q + 7], data.qvel[v : v + 6])
  assert clone["net_contact"] == touches_net
  floor_and_cork = {model.geom("floor").id, model.geom("shuttle/cork").id}
  steps = round(3.0 / model.opt.timestep)
  for _ in range(steps):
    mujoco.mj_step(model, data)
    for contact in data.contact:
      if {contact.geom1, contact.geom2} == floor_and_cork:
        np.testing.assert_allclose(contact.pos, clone["first_floor_xyz"], atol=1e-8)
        np.testing.assert_allclose(
          data.qpos[q : q + 3], clone["cork_center_xyz"], atol=1e-8
        )
        return
  pytest.fail("Shuttle did not land in the full scene")
