import numpy as np
import pytest


def sample():
    # Deliberately exclude any information about the outcome of the swing.
    measurements={
        't_1':np.array([.08,.09,.10,.11]),
        'q_1':np.arange(4*36).reshape(4,36),
        'v_1':np.arange(4*35).reshape(4,35),
    }
    shot={'first':10,'last':27,'side':1,'position':[3.,.1,1.],
          'incoming':[4.,0.,-1.],'target':[-3.,1.,1.],'flight':.83}
    decisions=[{'opportunity':.27,'side':0,'decision':'other'},
               {'opportunity':.27,'side':1,'decision':'right_a','begin':.03},
               {'decision':'leave','side':1}]
    return measurements,shot,decisions


def test_select_measured_pre_swing_state_and_requested_goal_only():
    from supermimic.badminton.g1_shotbench import recover
    m,shot,decisions=sample()
    expected=m['q_1'][2].copy()
    case=recover(m,shot,decisions)
    assert case['skill']=='right_a' and case['lead']==24 and case['ticks']==17
    m['q_1'][2:]=0
    assert case['state']==[*expected,*m['v_1'][2]]
    assert case['target']==shot['target']


def test_never_round_to_a_future_timestamp_or_other_side():
    from supermimic.badminton.g1_shotbench import recover
    m,shot,decisions=sample()
    with pytest.raises(ValueError):
        recover(m,shot,decisions[:1])
    m['t_1'][2]+=.001
    with pytest.raises(ValueError):
        recover(m,shot,decisions)


def test_build_candidate_only_uses_the_selected_skill():
    from supermimic.badminton.g1_shotbench import recover,candidate
    m,shot,decisions=sample()
    case=recover(m,shot,decisions)
    sim,aim,first,last=candidate(case,{'right_a':'stub'},make=MockPlayer)
    assert first==7 and last==24
    assert sim.d.qpos[2]==74 and sim.d.qvel[0]==70
    np.testing.assert_allclose(aim.incoming,shot['incoming'])
    assert aim.outgoing[0]<0.
    case['lead']+=1
    with pytest.raises(ValueError):
        candidate(case,{'right_a':'stub'},make=MockPlayer)


class MockPlayer:
    def __init__(self,folder):
        assert folder=='stub'
        from types import SimpleNamespace
        self.d=SimpleNamespace(qpos=np.zeros(36),qvel=np.zeros(35))
        self.index=np.arange(65)*20
        self.plan={'hits':np.zeros((65,8))}
        self.plan['hits'][24,0]=1.


def test_new_preparation_clock_cannot_look_before_actual_receiving_decision():
    from supermimic.badminton.g1_shotbench import recover
    m,shot,decisions=sample()
    decisions[1]['observed']=.02
    case=recover(m,shot,decisions,ticks=19)
    assert case['ticks']==19 and case['state'][:36]==m['q_1'][0].tolist()
    decisions[1]['observed']=.09
    with pytest.raises(ValueError):
        recover(m,shot,decisions,ticks=19)
    with pytest.raises(ValueError):
        recover(m,shot,decisions,ticks=25)
