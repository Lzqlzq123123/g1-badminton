from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.badminton.g1_bridge import Student, features, resample, rotate, train
from supermimic.badminton.g1_bridge_native import BridgeActor


def test_resample_accounts_for_short_control_intervals():
    targets = np.array([[2.0], [4.0], [6.0]])
    out = resample(np.array([0, 10, 20]), targets, np.array([0.0, 0.01]))
    np.testing.assert_allclose(out[:, 0], [3.0, 6.0])


def test_flip_preserves_local_angular_velocity_and_quaternion_sign():
    q = np.zeros((2, 36))
    q[:, 3] = 1.0
    v = np.arange(70.0).reshape(2, 35)
    initial = v.copy()
    rotate(q, v)
    np.testing.assert_array_equal(v[:, 3:], initial[:, 3:])
    rotate(q, v)
    np.testing.assert_array_equal(v, initial)
    a = torch.tensor(q)
    extra = (torch.tensor(v), torch.zeros(2, 6), torch.zeros(2, 3), "right")
    torch.testing.assert_close(features(a, *extra), features(-a, *extra))


@pytest.mark.parametrize("hand", ["left", "right"])
def test_native_command_equals_policy_without_plan_input(hand):
    model = Student(19)
    state = dict(
        config=dict(lead=17, extra=2, scale=[[0.1] * 29, [0.2] * 29]),
        student=model.state_dict(),
        iteration=1,
    )
    p = SimpleNamespace(
        hand=hand,
        step=3,
        d=SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35)),
        u=np.ones((24, 29)),
        K=np.ones((24, 29, 70)),
    )
    p.d.qpos[3] = 1
    actor = BridgeActor(p, state)
    shot = actor.start(3, 20, SimpleNamespace(outgoing=np.ones(3)))
    shot.step(3, np.ones(6))
    q = torch.FloatTensor(p.d.qpos[None])
    v = torch.zeros(1, 35)
    ball = torch.ones(1, 6)
    desired = torch.ones(1, 3)
    base = model.start(q, v, ball, desired, hand)[:, 0]
    command, _ = model.act(
        q, v, ball, desired, hand, base, torch.zeros(1, 29), 17, actor.scale
    )
    np.testing.assert_allclose(p.u[3], command.detach().numpy()[0], atol=1e-6)
    assert not p.K[3].any() and p.K[4].all()
    with pytest.raises(ValueError):
        shot.step(3, np.ones(6))


def test_no_train_validation_overlap(tmp_path):
    with pytest.raises(ValueError, match="Separate"):
        train(SimpleNamespace(sources=[tmp_path], validation=[tmp_path]))
