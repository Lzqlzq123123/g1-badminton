import numpy as np
import torch
import pytest


def test_more_reward_for_catching_balance_on_the_intended_foot():
    from supermimic.badminton.motor_support import credit
    n=6
    q=torch.zeros(n,36)
    v=torch.zeros(n,35)
    ref=q.clone()
    refv=v.clone()
    up=torch.tensor([[0.,0.,1.]]).expand(n,-1).clone()
    trunk=up.clone()
    foot=torch.zeros(n,2,3)
    foot[:,1,0]=.6
    load=torch.tensor([[300.,0.]]).expand(n,-1).clone()
    stance=foot.clone()
    soles=torch.tensor([[.002,.12]]).expand(n,-1).clone()
    soles[1]=soles[1].flip(0)
    foot[2,0,1]=.25
    v[3,0]=2.
    trunk[4]=torch.tensor([0.,1.,0.])
    load[5]=0.
    target=credit(q,v,ref,refv,foot,stance,load,soles,trunk,up)
    assert target.shape==(n,) and torch.isfinite(target).all()
    assert torch.all(target[0]>target[1:5]+.05)
    # The optimizer may select either foot during an actual flight.
    soles[5]=soles[5].flip(0)
    assert credit(q,v,ref,refv,foot,stance,load,soles,trunk,up)[5]==target[5]


def test_presupport_error_uses_only_observations_before_failure_and_weights_loaded_feet():
    from supermimic.badminton.motor_support import summarize
    n=35
    weights=np.zeros((n,2))
    weights[:,0]=320.
    force=weights.copy()
    force[-10:,0]=0.
    up=np.tile([0.,0.,1.],(n,1))
    actual=up.copy()
    actual[-5:]=[1.,0.,0.]
    goals=np.zeros((n,2,3))
    feet=goals.copy()
    feet[:,0,1]=.11
    feet[:,1,1]=1.
    r=summarize(weights,force,up,actual,goals,feet,25,5)
    assert r['support_error_m']==pytest.approx(.11)
    assert r['missed_load']==pytest.approx(.25)
    assert r['trunk_deg']==pytest.approx(0.)
    silent=summarize(weights*0.,force,up,actual,goals,feet,25,0)
    assert silent['support_error_m'] is None and silent['missed_load'] is None
    assert silent['trunk_deg']==pytest.approx(18.)
