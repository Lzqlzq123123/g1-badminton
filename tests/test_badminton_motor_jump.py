import numpy as np
import pytest
import torch


def arc():
    z=np.full(114,.735)
    soles=np.zeros((114,2))
    wave=np.maximum(0.,.235-4.905*((np.arange(114)-58.)*.02)**2)
    soles[:]=wave[:,None]+.001
    z+=wave
    return z,soles


def test_launch_window_limits_reference_to_sustained_bilateral_air():
    from supermimic.badminton.motor_jump import schedule
    z,sole=arc()
    s=schedule(z,sole)
    assert s.shape==(114,8) and np.isfinite(s).all()
    assert np.max(s[38:54,0])>.8 and s[58,1]>.8
    assert s[58,3]>.9 and s[58,4]==pytest.approx(.97,abs=.028)
    assert 1.45<np.max(s[:,5])<2.7
    assert np.argmax(s[:,5])<58 and s[58,5]==pytest.approx(0.,abs=.12)
    assert s[58,6]>.16 and s[58,7]==pytest.approx(0.,abs=.05)
    assert not s[:11].any() and not s[-9:].any()
    sole[:,0]=0.
    assert not schedule(z,sole).any()
    sole[58:60,0]=.18
    assert not schedule(z,sole).any()
    with pytest.raises(ValueError):
        schedule(z[:-1],sole)


def test_spring_reward_prefers_vertical_impulse_then_real_air_and_stable_return():
    from supermimic.badminton.motor_jump import schedule,credit
    z,sole=arc()
    s=torch.tensor(schedule(z,sole),dtype=torch.float32)
    q=torch.zeros((len(s),36))
    q[:,2]=.735
    v=torch.zeros((len(s),35))
    feet=torch.zeros((len(s),3))
    ref=q.clone()
    idle=credit(q,v,feet,ref,s)
    i=s[:,5].argmax()
    v[i,2]=s[i,5]
    assert credit(q,v,feet,ref,s)[i]>idle[i]+.32
    feet[58,:2]=.225
    knees=credit(q,v,feet,ref,s)
    q[58,2]=.97
    air=credit(q,v,feet,ref,s)
    assert air[58]>knees[58]+.28
    feet[58,0]=0.
    assert air[58]>credit(q,v,feet,ref,s)[58]+.18
    late=s[:,2].argmax()
    v[late,2]=-3.
    assert credit(q,v,feet,ref,s)[late]<idle[late]
    q[:,0]=1.1
    assert credit(q,v,feet,ref,s)[i]<air[i]
    assert torch.isfinite(air).all() and torch.count_nonzero(air[:9])==0


def test_add_launch_inputs_preserves_both_policies_and_optimizer_moments():
    from supermimic.badminton.motor_ppo import Residual,restore_residual
    torch.set_num_threads(1)
    r=Residual(35,boost=True)
    x=torch.randn((18,35))
    opt=torch.optim.Adam(r.parameters(),lr=.002)
    mu,sd,b=r(x)
    (mu.mean()+sd.mean()+b.mean()).backward()
    opt.step()
    cfg=dict(width=35,preview=True,boost=True)
    record=dict(config=cfg,policy=r.state_dict(),optim=opt.state_dict())
    new=Residual(43,boost=True)
    fresh=torch.optim.Adam(new.parameters(),lr=.001)
    restore_residual(new,fresh,record,True,jump=True)
    xx=torch.cat([x,torch.randn((len(x),8))],dim=1)
    torch.testing.assert_close(r.predict(x),new.predict(xx))
    for first,last in zip((r.actor,r.critic,r.drive),(new.actor,new.critic,new.drive),strict=True):
        m=fresh.state[last[0].weight]['exp_avg']
        torch.testing.assert_close(m[:,:35],opt.state[first[0].weight]['exp_avg'])
        assert torch.count_nonzero(m[:,35:])==0
    with pytest.raises(ValueError):
        restore_residual(new,fresh,record,True)
