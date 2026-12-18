"""Movement features must be predictable from the same observations on both courts."""
from types import SimpleNamespace

import pytest
import torch


def court():
    return SimpleNamespace(
        root=torch.tensor([[[-2.,0.],[-5.,.4]],[[2.,0.],[5.,.4]]]),
        dest=torch.tensor([[[0,1,1],[1,0,1]],[[0,1,1],[1,0,1]]]),
        duration=torch.tensor([[[.52,1.44,1.7],[1.52,.53,1.19]]]*2),
        family=torch.tensor([[[2,0,0],[4,2,4]]]*2),
        velocity=torch.ones(2,2,3,3))


def test_route_table_is_based_on_the_public_last_reception_and_not_a_future_choice():
    from supermimic.badminton.g1_routes import table,lookup
    t=table(court())
    assert t.shape==(2,2,3,3,16)
    assert torch.isfinite(t).all()
    x=torch.zeros(4,32)
    x[:,13]=1.
    x[0,15]=1.
    x[1,16]=1.
    x[3,15]=1.
    f=lookup(t,x,torch.tensor([0,0,0,1]))
    assert f[0,1,0]>0.9 and f[0,0,0]==0.
    assert f[1,1,0]==0. and f[1,0,0]>0.9
    assert f[2,:,:5].abs().max()==0.  # An opening has no opponent history.
    torch.testing.assert_close(f[0,:,0],f[3,:,0])
    torch.testing.assert_close(f[0,:,1],-f[3,:,1])
    torch.testing.assert_close(f,t[[0,0,0,1],0,[0,1,2,0]])


def test_actor_checkpoint_roundtrip_and_original_logits_before_learning():
    from supermimic.badminton.g1_routes import table
    from supermimic.badminton.g1_tactics import Rivals
    t=table(court())
    torch.manual_seed(104)
    base=Rivals(32,3)
    torch.manual_seed(104)
    model=Rivals(32,3,t)
    obs=torch.zeros(3,32)
    obs[:,13]=1.
    obs[:2,15]=1.
    side=torch.tensor([1,0,1])
    prior=torch.tensor([[1.,0.,-1.e4]]*3)
    expected=base(obs,side,prior)
    actual=model(obs,side,prior)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    (-actual[0][:,1].mean()).backward()
    optimizer.step()
    p=model(obs,side,prior)[0]
    assert (p[:,1]>expected[0][:,1]).all()
    assert not p[:,2].exp().any()
    assert not torch.equal(p[0],p[2])
    restored=Rivals.restore(32,3,model.state_dict())
    torch.testing.assert_close(restored(obs,side,prior)[0],p)
    torch.testing.assert_close(Rivals.restore(32,3,base.state_dict())(obs,side,prior),expected)
    with pytest.raises(ValueError):
        Rivals(32,3,t[:,:,:,:2])


def test_pressure_is_zero_when_matched_and_rewards_rare_completed_runs():
    from supermimic.badminton.g1_routes import pressure
    goals=torch.full((2,34),1./16)
    actual=goals.clone()
    side=torch.tensor([0,0,1,1,0])
    d=torch.tensor([2.4,.2,2.4,.2,2.4])
    dt=torch.tensor([1.,1.,.5,1.,.5])
    skip=torch.tensor([False,False,False,False,True])
    assert pressure(goals,actual,side,d,dt,skip).abs().max()==0.
    actual[0,3:16:4]=.001
    actual[0,:16:4]=.124
    actual[1,:4]=.001
    actual[1,4:8]=.124
    z=pressure(goals,actual,side,d,dt,skip)
    assert z[0]>z[1] and z[2]>z[3] and z[4]==0.
    assert torch.isfinite(z).all()
    assert z.abs().max()<=3.
    actual.copy_(goals)
    actual[0,3:16:4]=.112
    actual[0,:16:4]=.013
    z=pressure(goals,actual,side,d,dt,skip)
    assert z[0]<z[1] and z[2]==z[3]==0.
