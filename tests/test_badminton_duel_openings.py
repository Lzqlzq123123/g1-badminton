import mujoco
import numpy as np
import torch

from supermimic.badminton.duel_openings import (
  ExchangeOpenings,
  launch_profiles,
  sample_openings,
)
from supermimic.badminton.scene import (
  HALF_LENGTH,
  HALF_WIDTH,
  PHYSICS_DT,
  POST_HEIGHT,
  shuttle_spec,
)


def test_varied_openings_clear_net_and_land_inside_from_both_ends():
  gen = torch.Generator().manual_seed(72419)
  draws = torch.rand(256, 5, generator=gen)
  sides = torch.arange(len(draws)) % 2
  p, v, goals, times = sample_openings(
    draws, sides, torch.tensor(launch_profiles(), dtype=torch.float)
  )
  spec = shuttle_spec()
  spec.option.timestep = PHYSICS_DT
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.density = 1.2
  model = spec.compile()
  assert goals[:, 0].abs().max() > 5 and goals[:, 0].abs().min() < 1.3
  assert goals[:, 1].min() < -1.9 and goals[:, 1].max() > 1.9
  for idx in range(0, len(goals), 7):
    origin, velocity = p[idx].numpy(), v[idx].numpy()
    sign = 2 * int(sides[idx]) - 1
    data = mujoco.MjData(model)
    data.qpos[:3] = origin
    assert -HALF_LENGTH < sign * origin[0] < 0
    mujoco.mju_quatZ2Vec(data.qpos[3:7], -velocity / np.linalg.norm(velocity))
    data.qvel[:3] = velocity
    crossed = False
    while data.qpos[2] > 0.013 and data.time < 3.0:
      old = data.qpos[:3].copy()
      mujoco.mj_step(model, data, nstep=4)
      if old[0] * sign < 0 <= data.qpos[0] * sign:
        assert min(old[2], data.qpos[2]) > POST_HEIGHT + 0.013
        crossed = True
      if data.time >= times[idx] > data.time - 4 * PHYSICS_DT:
        np.testing.assert_allclose(data.qpos[:2], goals[idx], atol=0.025)
    assert crossed and data.time < 3
    assert 0 < sign * data.qpos[0] < HALF_LENGTH and abs(data.qpos[1]) < HALF_WIDTH


def test_opening_replay_uses_completed_points_not_the_auto_reset_state():
  pool = ExchangeOpenings(3, "cpu", capacity=4, fraction=1.0)
  ids = torch.arange(3)
  first = torch.arange(15).float().reshape(3, 5) / 20
  receivers = torch.tensor([0, 1, 0])
  pool.sample(ids, first, receivers)
  # Courts 0 and 2 ended together. The metrics still refer to the first opening.
  pool.sample(ids[[0, 2]], torch.ones(2, 5) * 0.9, receivers[[0, 2]])
  pool.record(torch.tensor([True, False, True]), torch.tensor([[3, 2], [2, 1], [1, 0]]))
  assert pool.admitted == 1
  seen, side = pool.sample(ids[[1]], torch.ones(1, 5), receivers[[1]])
  torch.testing.assert_close(seen, first[:1])
  assert side.tolist() == [0]
  resumed = ExchangeOpenings(3, "cpu", capacity=4, fraction=1.0)
  resumed.restore(pool.state_dict())
  assert resumed.admitted == 1 and resumed.reused == 1
