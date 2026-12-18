"""Place a freestanding offline forecourt skill on the other lane."""
import numpy as np
import pytest

from supermimic.badminton.g1_shift import lane


def stationary():
    q = np.zeros((9,36))
    q[:,:3] = (-2.15,.26,.76)
    hit = np.zeros((9,8))
    hit[4] = [-1.,-1.55,.76,1.2,.8,0.,.6,4.]
    return dict(q=q,hits=hit,ctrl=np.ones((8,29))),dict(
        lead=4,home=[-2.15,.26],point=[-1.55,.76,1.2],incoming=[-4.,.1,-1.])


def test_only_offline_world_coordinates_change():
    plan,m = stationary()
    out,desc = lane(plan,m,-1.52)
    np.testing.assert_allclose(out['q'][:,1],-1.52)
    np.testing.assert_allclose(out['hits'][4,2],-1.02)
    np.testing.assert_allclose(desc['point'],[-1.55,-1.02,1.2])
    assert desc['home']==desc['finish_home']==[-2.15,-1.52]
    assert desc['incoming']==m['incoming']
    assert not out['hits'][[0,3,5]].any()
    np.testing.assert_array_equal(out['ctrl'],plan['ctrl'])
    np.testing.assert_array_equal(out['hits'][:,3:],plan['hits'][:,3:])
    assert m['point'][1]==.76 and plan['q'][0,1]==.26
    back,_ = lane(out,desc,.26)
    for k in plan:
        np.testing.assert_allclose(back[k],plan[k])


def test_does_not_move_transitions_or_create_invalid_hit():
    plan,m = stationary()
    for y in [2.31,-2.62,np.inf,np.nan]:
        with pytest.raises(ValueError):
            lane(plan,m,y)
    for extra in [dict(finish_home=[-3.65,-.48]),dict(lead=5),dict(point=[-1.,.2,1.])]:
        with pytest.raises(ValueError):
            lane(plan,{**m,**extra},-1.52)
