import torch
import pytest


def running():
    n=28
    feet=torch.zeros(n,2,3)
    feet[:,1,1]=.09
    feet[:,0,0]=torch.arange(n)*.06
    feet[:,0,2]=.08
    sole=feet[:,:,2].clone()
    last=torch.full((n,),n-1,dtype=torch.long)
    return feet,sole,last


def test_step_credit_requires_a_moving_foot_and_a_grounded_support():
    from supermimic.badminton.motor_step import goals,credit
    feet,sole,last=running()
    g=goals(feet,sole,last)[[12]]
    q=torch.zeros(1,36)
    def score(z,previous,delta=0):
        return float(credit(q+delta,feet[[12]],previous,z,q,g))
    good=score(sole[[12]],feet[[11]])
    assert good>.4
    assert good>score(sole[[12]],feet[[12]])
    assert good>score(sole[[12]].flip(1),feet[[11]])
    assert good>score(torch.full((1,2),.12),feet[[11]])
    assert good>score(sole[[12]],feet[[11]],.42)
    assert good>score(torch.zeros((1,2)),feet[[11]])
    slide=feet[[11]].clone()
    slide[0,1,0]+=.04
    assert good>score(sole[[12]],slide)


def test_foot_goals_ignore_jumps_standing_and_clip_edges():
    from supermimic.badminton.motor_step import goals
    feet,sole,last=running()
    last[:14]=13
    feet[14:,:,:2]+=10.
    g=goals(feet,sole,last)
    assert not g[[0,13,14,27],:,0].any()
    assert (g[[7,21],0,0]>.7).all() and not g[:,1,0].any()
    assert (g[[7,21],0,1]>=.065).all()
    assert torch.equal(g[7],goals(feet[:14],sole[:14],last[:14])[7])
    assert not goals(feet,torch.full_like(sole,.1),last)[:,:,0].any()
    assert not goals(torch.zeros_like(feet),sole,last)[:,:,0].any()
    with pytest.raises(ValueError):
        goals(feet,sole,last.roll(3))


def test_anchor_is_zero_before_adaptation_and_detaches_the_std():
    from supermimic.badminton.motor_step import Anchor
    from types import SimpleNamespace
    run=torch.nn.Linear(8,29,bias=False)
    run.weight.data.zero_()
    policy=SimpleNamespace(run=run,logstd=torch.full((29,),-1.,requires_grad=True))
    anchor=Anchor(torch.ones(56,8),.002,lambda model:torch.tensor(1.))
    assert anchor(policy).item()==pytest.approx(1.)
    run.weight.data[3,2]=2.*torch.exp(torch.tensor(-1.))
    loss=anchor(policy)
    assert loss.item()==pytest.approx(1.004)
    loss.backward()
    assert policy.logstd.grad is None and run.weight.grad[3,2]>0.
    assert anchor.mean_kl()==pytest.approx(1.)
