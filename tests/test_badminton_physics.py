"""Physical acceptance tests using the same model that the policy controls."""

import mujoco
import numpy as np
import pytest
from mjlab.scene import Scene


@pytest.fixture(scope="module")
def court():
  from supermimic.badminton.scene import make_scene_cfg

  return Scene(make_scene_cfg(players=2), device="cpu").compile()


def launch(model, position, velocity, tail):
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  joint = model.joint("shuttle/root")
  q, v = joint.qposadr[0], joint.dofadr[0]
  data.qpos[q : q + 3] = position
  mujoco.mju_quatZ2Vec(data.qpos[q + 3 : q + 7], np.asarray(tail, dtype=float))
  data.qvel[v : v + 3] = velocity
  mujoco.mj_forward(model, data)
  return data, slice(v, v + 3)


def test_free_fall_agrees_with_measured_terminal_speed(court):
  data, velocity = launch(court, [4, 1, 30], [0, 0, 0], [0, 0, 1])
  mujoco.mj_step(court, data, nstep=round(3.0 / court.opt.timestep))
  # Cohen et al., New Journal of Physics 17 (2015), figure 10.
  assert -data.qvel[velocity][2] == pytest.approx(6.7, abs=0.2)


def test_horizontal_launch_has_the_measured_drag_length(court):
  data, velocity = launch(court, [-5, 2, 3], [15, 0, 0], [-1, 0, 0])
  mujoco.mj_step(court, data, nstep=round(0.075 / court.opt.timestep))
  distance = data.joint("shuttle/root").qpos[0] + 5
  # At level launch the short horizontal segment gives v(x) ~ v0*exp(-x/L).
  length = -distance / np.log(data.qvel[velocity][0] / 15)
  assert length == pytest.approx(4.6, abs=0.15)


@pytest.mark.parametrize(
  "speed, spin, settled_after", [(18.6, 206, 0.16), (10.4, 28, 0.22)]
)
def test_skirt_stabilises_behind_the_cork_after_reversal(
  court, speed, spin, settled_after
):
  # Figure 3 of Cohen et al. gives these two translational and pitch speeds.
  # The initial free-joint velocity is for the cork; correct it for the COM offset.
  data, velocity = launch(court, [-5, 1.6, 4], [speed, 0, 0.014 * spin], [1, 0, 0])
  data.qvel[velocity.stop + 1] = spin
  body = court.body("shuttle/shuttlecock").id
  jac = np.zeros((3, court.nv))
  mujoco.mj_step(court, data, nstep=round(settled_after / court.opt.timestep))
  for _ in range(20):
    mujoco.mj_forward(court, data)
    mujoco.mj_jacBodyCom(court, data, jac, None, body)
    com_velocity = jac @ data.qvel
    tail = data.xmat[body].reshape(3, 3)[:, 2]
    assert -np.dot(tail, com_velocity) / np.linalg.norm(com_velocity) > np.cos(
      np.deg2rad(20)
    )
    mujoco.mj_step(court, data, nstep=round(0.005 / court.opt.timestep))


def test_forward_swing_changes_the_exit_speed_for_the_same_incoming_shot(court):
  ready = mujoco.MjData(court)
  mujoco.mj_resetDataKeyframe(court, ready, 0)
  mujoco.mj_forward(court, ready)
  face = ready.geom("near/strings")
  normal = face.xmat.reshape(3, 3)[:, 2]
  jac = np.zeros((3, court.nv))
  mujoco.mj_jacGeom(court, ready, jac, None, face.id)
  arm = [
    court.joint("near/right_" + name + "_joint").dofadr[0]
    for name in ("shoulder_pitch", "shoulder_roll", "elbow", "wrist_pitch")
  ]
  normal_jac = normal @ jac[:, arm]
  speeds = []
  for swing_speed in (0, 3):
    data, velocity = launch(court, face.xpos + 0.032 * normal, -8 * normal, normal)
    data.qvel[arm] = swing_speed * normal_jac / (normal_jac @ normal_jac)
    mujoco.mj_step(court, data, nstep=round(0.012 / court.opt.timestep))
    speeds.append(data.qvel[velocity] @ normal)
  assert speeds[0] > 0
  assert speeds[1] - speeds[0] > 2


@pytest.mark.parametrize("side", ["near", "far"])
@pytest.mark.parametrize(
  "speed, offset, expect_hit", [(8, 0, True), (28, 0, True), (16, 0.20, False)]
)
def test_cork_must_meet_the_finite_string_bed(court, side, speed, offset, expect_hit):
  ready = mujoco.MjData(court)
  mujoco.mj_resetDataKeyframe(court, ready, 0)
  mujoco.mj_forward(court, ready)
  face = ready.geom(f"{side}/strings")
  axes = face.xmat.reshape(3, 3)
  normal = axes[:, 2]
  start = face.xpos + 0.075 * normal + offset * axes[:, 1]
  data, velocity = launch(court, start, -speed * normal, normal)
  hit = False
  for _ in range(round(0.025 / court.opt.timestep)):
    mujoco.mj_step(court, data)
    hit |= data.sensor(f"{side}_contact").data[0] > 0
  assert bool(hit) is expect_hit
  signed_speed = data.qvel[velocity] @ normal
  if expect_hit:
    assert signed_speed > 0.2 * speed
  else:
    assert signed_speed < -0.6 * speed
