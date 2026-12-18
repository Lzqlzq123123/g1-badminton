import numpy as np
import pytest


def test_airborne_does_not_imply_a_two_foot_takeoff():
    from supermimic.badminton.g1_audit import propulsion
    t=np.arange(801)*.002
    load=np.zeros((len(t),2))
    load[(t>=.8)&(t<1.),1]=720.
    load[(t>=.3)&(t<.5),0]=860.
    jump=dict(both_feet_airborne=True,flight_s=.38,takeoff_s=1.,peak_low_foot_m=.18)
    got=propulsion(t,load,jump)
    assert got['bilateral'] is False
    assert got['left_ns']==0 and got['right_ns']==pytest.approx(144.)
    assert got['support_s']==0
    load[(t>=.8)&(t<1.),0]=380.
    result=propulsion(t,load,jump)
    assert result['bilateral'] is True
    assert result['left_ns']==pytest.approx(76.)
    assert result['support_s']==pytest.approx(.2)
    # A foot planted early and then lifted before the push is insufficient.
    load[t>=.907,0]=0.
    assert propulsion(t,load,jump)['bilateral'] is False


def test_skip_non_jump_without_assigning_a_fake_single_foot():
    from supermimic.badminton.g1_audit import propulsion
    t=np.arange(80)*.002
    load=np.ones((80,2))*400.
    assert propulsion(t,load,dict(both_feet_airborne=False,takeoff_s=None))['bilateral'] is None
    short=dict(both_feet_airborne=True,flight_s=.25,takeoff_s=.125,peak_low_foot_m=.18)
    assert propulsion(t,load,short)['bilateral'] is None
    with pytest.raises(ValueError):
        propulsion(t,load[:-1],short)
