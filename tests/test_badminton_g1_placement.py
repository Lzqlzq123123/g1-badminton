import numpy as np
import pytest
import torch


def test_continuous_decisions_are_conditional_and_bounded_with_exact_ppo_ratio():
    from supermimic.badminton.g1_placement import Placement
    torch.manual_seed(29)
    x=torch.randn(24,48)
    side=torch.arange(len(x))%2
    action=torch.arange(len(x))%15
    net=Placement(48,15,.86)
    raw,old=net.sample(x,side,action)
    assert raw.shape==(24,4)
    logp,entropy,reg=net.statistics(x,side,action,raw.detach())
    torch.testing.assert_close(torch.exp(logp-old),torch.ones_like(old))
    assert torch.isfinite(entropy).all() and reg.mean()>=0.
    assert (net.displacement(raw).abs()<=net.bounds).all()
    (-logp[side==0].mean()+.03*reg[side==0].mean()).backward()
    p,q=net.heads
    assert any(w.grad.abs().sum()>0 for w in p.parameters())
    assert all(w.grad.abs().sum()==0 for w in q.parameters())
    with torch.no_grad():
        p[-1].bias[0]+=1.
    fresh=net.statistics(x,side,action,raw)[0]
    assert (fresh[side==0]-old[side==0]).abs().max()>.05
    torch.testing.assert_close(fresh[side==1],old[side==1])
    with pytest.raises(ValueError):
        Placement(48,15,-1.)


def test_endpoint_timing_is_corrected_by_arrival_not_launch_velocity():
    from supermimic.badminton.g1_placement import adjust_velocity
    from supermimic.badminton.video_flight import flight,shoot
    d=np.array([[7.,1.,.21],[-6.,-.13,.1]])
    t=np.array([1.04,.85])
    v=shoot(d,t)
    dv=.00002*np.eye(3)
    end=flight(v,t)[1]
    jac=(flight(v[:,None]+dv,t[:,None])[0]-d[:,None])/.00002
    inv=np.linalg.inv(jac.swapaxes(-1,-2))
    start=np.array([[.003,-.004,.002],[-.004,.006,.001]])
    u=np.array([[.003,.004,.0,.003],[-.001,.005,.003,-.004]])
    pred=adjust_velocity(*map(torch.tensor,(v,inv,end,start,u))).numpy()
    hit=start+flight(pred,t+u[:,3])[0]
    np.testing.assert_allclose(hit,d+u[:,:3],atol=.0005)
    np.testing.assert_allclose(adjust_velocity(*map(torch.tensor,(v,inv,end,start,u*0.))).numpy(),
                               v-np.einsum('nij,nj->ni',inv,start))
