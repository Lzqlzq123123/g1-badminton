from types import SimpleNamespace

import pytest
import torch


def test_shot_feedback_favours_forward_lift_on_either_side():
  from supermimic.badminton.task import outgoing_quality

  velocity = torch.tensor(
    [[8.0, 0.0, 4.0], [-8.0, 0.0, 4.0], [8.0, 0.0, -2.0], [-8.0, 0.0, 4.0]]
  )
  quality = outgoing_quality(velocity, torch.tensor([1, 0, 1, 1]))
  assert quality[0] == quality[1]
  assert quality[0] > quality[2]
  assert quality[0] > quality[3]


def test_partner_proximity_pays_only_new_progress_after_a_legal_crossing():
  from supermimic.badminton.rally import Rally
  from supermimic.badminton.task import ShotReward

  class Court(dict):
    @property
    def entities(self):
      return self

  def player(x):
    return SimpleNamespace(
      data=SimpleNamespace(site_pos_w=torch.tensor([[[x, 0.0, 1.4]]])),
      find_sites=lambda name: ([0], [name]),
    )

  rally = Rally(1, "cpu")
  ball = SimpleNamespace(
    root_link_pos_w=torch.tensor([[1.9, 0, 1.4]]), root_link_lin_vel_w=torch.zeros(1, 3)
  )
  scene = Court(
    near=player(-1.9),
    far=player(1.9),
    rally=SimpleNamespace(data=rally),
    shuttle=SimpleNamespace(data=ball),
  )
  env = SimpleNamespace(num_envs=1, device="cpu", scene=scene)
  reward = ShotReward(None, env)
  assert reward(env).item() == 0  # Initial feed is never rewarded.
  rally.hits[:] = 1
  rally.receiver[:] = 1
  reward(env)
  assert reward(env).item() == 0  # The shot has yet to cross.
  rally.need_cross[:] = False
  ball.root_link_pos_w[:, 0] = 0.8
  reward(env)
  ball.root_link_pos_w[:, 0] = 1.9
  assert reward(env).item() > 0
  assert reward(env).item() == 0
  ball.root_link_pos_w[:, 0] = 0.8
  reward(env)
  ball.root_link_pos_w[:, 0] = 1.9
  assert reward(env).item() == 0  # Revisiting the same point cannot farm reward.
  rally.hits[:] = 2
  rally.receiver[:] = 0
  rally.need_cross[:] = True
  reward(env)
  rally.need_cross[:] = False
  ball.root_link_pos_w[:, 0] = -1.9
  assert reward(env).item() > 0  # The near player's racket is now the target.


def test_waiting_player_is_rewarded_for_recovering_balance_after_the_stroke():
  from supermimic.badminton.task import recovery_cost

  player = SimpleNamespace(
    projected_gravity_b=torch.tensor([[0.6, 0.0, -0.8], [0.6, 0.0, -0.8], [0, 0, -1]]),
    root_link_ang_vel_b=torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0, 0, 0]]),
  )
  scene = {
    "near": SimpleNamespace(data=player),
    "rally": SimpleNamespace(data=SimpleNamespace(receiver=torch.tensor([1, 0, 1]))),
  }
  cost = recovery_cost(SimpleNamespace(scene=scene), SimpleNamespace(name="near"))
  assert cost[0] > 0
  assert cost[1:].tolist() == [0, 0]


def test_rally_requires_alternating_contacts_and_a_clear_net():
  from supermimic.badminton.rally import Rally

  rally = Rally(2, "cpu")
  ids = torch.arange(2)
  low = torch.zeros(2, dtype=torch.bool)

  def point(x, z=1.9):
    return torch.tensor([[x, 0, z], [x, 0, z]])

  def step(x, near=False, far=False, z=1.9):
    face = torch.tensor([[near, far]]).repeat(2, 1)
    rally.advance(point(x, z), face, face.any(dim=1), low, low)

  rally.serve(ids, torch.zeros(2, dtype=torch.long), point(1.0))
  step(-0.3)  # A machine serve crosses the net.
  assert rally.returns.tolist() == [0, 0]
  step(-1.6, near=True)
  step(-1.59, near=True)  # Several solver substeps in a single contact.
  assert rally.hits.tolist() == [1, 1]
  step(0.5)
  assert rally.returns.tolist() == [1, 1]
  step(1.5, far=True)
  step(0.7)
  step(-0.4)
  assert rally.hits.tolist() == [2, 2]
  assert rally.returns.tolist() == [2, 2]
  rally.serve(ids[:1], torch.zeros(1, dtype=torch.long), point(1.0)[:1])
  step(-0.7, z=0.4)  # First court goes under the net. Second stays in play.
  assert rally.done.tolist() == [True, False]
  assert rally.hits.tolist() == [0, 2]


def test_unreturned_serve_or_body_contact_cannot_score():
  from supermimic.badminton.rally import Rally

  rally = Rally(2, "cpu")
  ids = torch.arange(2)
  no_face = torch.zeros(2, 2, dtype=torch.bool)
  low = torch.zeros(2, dtype=torch.bool)
  p = torch.tensor([[1.0, 0, 1.9]]).repeat(2, 1)
  rally.serve(ids, torch.zeros(2, dtype=torch.long), p)
  p[:, 0] = -1.0
  rally.advance(p, no_face, low, low, low)
  # A ground contact in court 0 and contact with a player's leg in court 1.
  rally.advance(p, no_face, ~low, torch.tensor([True, False]), low)
  assert rally.done.all()
  assert rally.returns.sum() == 0
  assert rally.landed_in.sum() == 0


def test_near_feed_can_be_hit_but_only_a_real_return_counts():
  from supermimic.badminton.rally import Rally

  rally = Rally(1, "cpu")
  p = torch.tensor([[-1.7, 0.0, 1.6]])
  one = torch.tensor([True])
  zero = ~one
  rally.serve(torch.tensor([0]), torch.tensor([0]), p)
  rally.advance(p, torch.tensor([[True, False]]), one, zero, zero)
  assert rally.hits.item() == 1
  assert rally.returns.item() == 0
  rally.advance(
    torch.tensor([[0.2, 0.0, 1.7]]), torch.tensor([[False, False]]), zero, zero, zero
  )
  assert rally.returns.item() == 1
  rally.advance(
    torch.tensor([[2.0, 0.0, 0.01]]), torch.tensor([[False, False]]), one, one, zero
  )
  assert rally.landed_in.item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MuJoCo Warp integration")
def test_shared_policy_sees_both_sides_and_live_shuttle_velocity():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.utils.lab_api.math import quat_apply

  from supermimic.badminton.shared_policy import SharedCourt
  from supermimic.badminton.task import make_env_cfg

  cfg = make_env_cfg(players=2)
  cfg.scene.num_envs = 2
  cfg.seed = 10
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  try:
    shared = SharedCourt(RslRlVecEnvWrapper(env))
    before = shared.get_observations()["actor"].clone()
    assert before.shape[0] == 4
    assert shared.num_actions == 29
    ball = env.scene["shuttle"]
    speed = ball.data.root_link_vel_w.clone()
    speed[0, 1] += 2
    ball.write_root_link_velocity_to_sim(speed)
    env.sim.forward()
    env.observation_manager.compute(update_history=True)
    after = shared.get_observations()["actor"]
    changed = (after != before).any(dim=1)
    assert changed.tolist() == [True, True, False, False]
    action = torch.zeros(4, 29, device=env.device)
    action[1, 0] = 0.4
    obs, rewards, done, _ = shared.step(action)
    assert env.action_manager.get_term("far").raw_action[0, 0].item() == pytest.approx(
      0.4
    )
    assert env.action_manager.get_term("near").raw_action[0, 0].item() == 0
    assert torch.isfinite(obs["actor"]).all()
    assert rewards.shape == done.shape == (4,)
    assert torch.equal(rewards[::2], rewards[1::2])

    # Exercise the actual Warp contact kernel and scoring on two live courts.
    env.reset()
    near = env.scene["near"]
    idx = near.find_sites("sweet_spot")[0][0]
    quat = near.data.site_quat_w[:, idx]
    axes = torch.eye(3, device=env.device)
    normal = quat_apply(quat, axes[2].expand(2, -1))
    lateral = quat_apply(quat, axes[1].expand(2, -1))
    state = ball.data.default_root_state.clone()
    state[:, :3] = near.data.site_pos_w[:, idx] + 0.075 * normal
    state[1, :3] += 0.20 * lateral[1]
    state[:, 3:7] = quat
    state[:, 7:10] = -16.0 * normal
    ball.write_root_state_to_sim(state)
    ids = torch.arange(2, device=env.device)
    env.scene["rally"].data.serve(ids, torch.zeros_like(ids), state[:, :3])
    env.sim.forward()
    shared.step(torch.zeros_like(action))
    assert env.scene["rally"].data.hits.tolist() == [1, 0]
    signed = (ball.data.root_link_lin_vel_w * normal).sum(dim=1)
    assert signed[0] > 3 and signed[1] < -8
  finally:
    env.close()
