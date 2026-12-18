import numpy as np
from types import SimpleNamespace
import pytest

from supermimic.badminton.g1_support import CaptureCost, capture_matrix, stop_weights


def test_support_only_activates_for_final_recovery_and_rest():
    w = stop_weights(np.arange(100), 70, 20)
    assert np.all(w[:51] == 0)
    assert np.all(w[70:] == 1)
    assert np.all(np.diff(w) >= 0) and w[60] == pytest.approx(.5)
    assert np.all(stop_weights(np.arange(5), 0, 20) == 1)
    with pytest.raises(ValueError):
        stop_weights(np.arange(5), 1, 0)


def test_capture_ignores_standing_location_but_responds_to_centre_velocity():
    com = np.eye(2,35)
    feet = com.copy()
    feet[1,10] = .32
    C = capture_matrix(com,feet,.7)
    dx = np.zeros(70)
    dx[:2] = [2.1,-.6]
    np.testing.assert_allclose(C@dx,0.)
    dx[35:37] = [-.5,2.]
    dx[10] = .1
    np.testing.assert_allclose(C@dx, np.sqrt(.7/9.81)*dx[35:37]-[0.,.032])
    with pytest.raises(ValueError):
        capture_matrix(com,feet,-1.)


def test_support_cost_has_consistent_batched_value_and_quadratic():
    rng = np.random.default_rng(48)
    anchor = rng.normal(size=70)
    model = SimpleNamespace(diff=lambda a,b:b-a)
    owner = SimpleNamespace(free=12)
    C = rng.normal(size=(2,70))
    cost = CaptureCost(owner,model,anchor,C,88.,8)
    states = rng.normal(size=(2,17,70))
    H = np.zeros((17,99,99))
    g = np.zeros((17,99))
    b = cost(0,states)
    r = cost(0,states[0],H,g)
    np.testing.assert_allclose(b[0],r)
    assert np.all(H[:5] == 0.) and np.all(g[:5] == 0.)
    assert np.all(H[:,70:] == 0.) and np.all(g[:,70:] == 0.)
    np.testing.assert_allclose(np.einsum('nij,nj->ni',H[:,:70,:70],states[0]-anchor),g[:,:70])
    d = rng.normal(size=states.shape[1:])
    delta = (cost(0,states[0]+d*1e-6)-cost(0,states[0]-d*1e-6))/4e-6
    np.testing.assert_allclose(delta,(d*g[:,:70]).sum(1),rtol=5e-6,atol=.003)
    owner.free = 99
    assert np.all(cost(0,states)==0.)

def test_early_booking_does_not_switch_off_the_current_recovery():
    from supermimic.badminton.g1_support import reserve
    owner = SimpleNamespace(support_weights=np.ones(210))
    reserve(owner,20,90,13)
    old = owner.support_weights[:110].copy()
    reserve(owner,110,170,13)
    np.testing.assert_array_equal(owner.support_weights[:110],old)
    assert np.all(old[20:78]==0.) and np.all(old[90:]==1.)
    assert np.all(owner.support_weights[110:158]==0.)
    assert owner.support_weights[169]<1. and owner.support_weights[170]==1.
    reserve(owner,158,210,13)
    assert np.all(owner.support_weights[158:190]==0.)
    with pytest.raises(ValueError):
        reserve(owner,188,211,13)


def test_whistle_replay_cannot_replan_logged_commands():
    from supermimic.badminton.g1_rally import recovery
    players=[SimpleNamespace(dt=.0005)]*2
    with pytest.raises(ValueError, match='feedback'):
        recovery(players,120,.01,commands=np.zeros((20,2,29)),feedback=[object(),object()])
