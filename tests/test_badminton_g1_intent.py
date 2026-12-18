import numpy as np
import pytest


def test_court_coordinates_follow_each_players_own_right():
    from supermimic.badminton.g1_intent import court,world
    for side,p in enumerate(([-4.,1.],[4.,-1.])):
        np.testing.assert_allclose(court(p,side),[-1.,4.])
        np.testing.assert_allclose(world(court(p,side),side),p)


def test_direction_is_conditioned_on_state_and_bounded_by_contact_workspace():
    from supermimic.badminton.g1_intent import Placement
    from supermimic.badminton.athletes import FAMILIES
    class Model:
        def probabilities(self,own,opp,previous):
            assert previous=='service'
            np.testing.assert_allclose(own,[-1.,3.])
            np.testing.assert_allclose(opp,[.5,4.])
            a=np.zeros((7,3,3))
            a[:,2,1]=1.
            return np.ones(7)/7.,a
        def receiver_xy_m(self,lane,depth):
            assert (lane,depth)==(2,1)
            return np.array([2.,4.])
    shift=Placement(.04,288,models=[Model(),Model()])
    actors=np.array([[-3.,1.,.76],[4.,.5,.75]])
    e=dict(side=0,time=.57,category='Lift')
    goal=dict(time=1.87,side=1,point=[3.,.5,1.16])
    result,report=shift.propose(e,goal,actors,'Short Serve',[-2.5,.38,.92])
    actual=np.asarray(result['point'])-goal['point']
    assert np.linalg.norm(actual)==pytest.approx(.04)
    assert actual[0]>0. and actual[1]>0. and actual[2]==0.
    assert report['family_probability']==pytest.approx(1./len(FAMILIES))
    assert report['family']=='lift'
    assert goal['point']==[3.,.5,1.16] and result['time']==goal['time']


def test_perturbations_are_reproducible_without_loading_source_or_model():
    from supermimic.badminton.g1_intent import Placement
    e=dict(side=0,time=0.,category='Clear')
    goal=dict(side=1,time=1.42,point=[3.,.5,1.28])
    def sample(seed):
        r=Placement(.06,seed)
        return r.propose(e,goal,np.zeros((2,3)),None,[-3.,0.,1.])[0]['point']
    assert np.array_equal(sample(92),sample(92))
    assert np.linalg.norm(np.subtract(sample(92),sample(13)))>.005
    with pytest.raises(ValueError):
        Placement(-.04,92)
