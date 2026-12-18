"""Expert expansion, preparation windows and unbiased training telemetry."""
import pytest
import torch


def snapshot(model,experts):
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    x=torch.randn(6,640)
    for _ in range(3):
        opt.zero_grad()
        sum(y.square().mean() for y in model(x)).backward()
        opt.step()
    cfg=dict(width=640,preview=True,boost=True,spring=2.,racket=2.,experts=experts)
    return dict(config=cfg,policy=model.state_dict(),optim=opt.state_dict()),opt


def test_expand_and_continue_gated_motor_preserves_action_critic_and_adam():
    from supermimic.badminton.motor_ppo import Residual,restore_residual
    torch.manual_seed(813)
    x=torch.randn(11,640)
    original=Residual(640,True)
    record,opt=snapshot(original,0)
    model=Residual(640,True,experts=4)
    new=torch.optim.Adam(model.parameters(),lr=.1)
    restore_residual(model,new,record,True,True,True)
    for a,b in zip(model(x),original(x),strict=True):
        torch.testing.assert_close(a,b,atol=0.,rtol=0.)
    old,now=opt.state[original.drive[-1].weight],new.state[model.drive[-1].weight]
    for key in old:
        torch.testing.assert_close(old[key],now[key])
    assert not any(new.state[p]for p in model.specialist.parameters())
    trained,_=snapshot(model,4)
    reload=Residual(640,True,experts=4)
    restore_residual(reload,torch.optim.Adam(reload.parameters()),trained,True,True,True)
    torch.testing.assert_close(model.predict(x),reload.predict(x))
    assert (model.predict(x)-original.predict(x)).abs().max()>.001
    assert model.specialist.router[-1].weight.grad.abs().sum()>0.
    with pytest.raises(ValueError,match='expert'):
        restore_residual(original,opt,trained,True,True,True)
    with pytest.raises(ValueError):
        Residual(640,False,experts=4)


def test_routing_is_batch_independent_and_uses_only_preview():
    from supermimic.badminton.motor_experts import GatedCorrection
    model=GatedCorrection(640,4)
    x=torch.randn(18,640)
    p=model.route(x)
    assert p.shape==(18,4)
    torch.testing.assert_close(p.sum(1),torch.ones(18))
    assert p.std(0).mean()>.001
    x[:,:406]+=5.
    torch.testing.assert_close(model.route(x),p)
    torch.testing.assert_close(model.route(x[0:1]),p[0:1])
    for bad in [1,-1,24]:
        with pytest.raises(ValueError):
            GatedCorrection(640,bad)


def test_focus_rotates_only_chosen_fraction_and_obeys_rollout_boundaries():
    from supermimic.badminton.motor_experts import practice_mask
    age=torch.full((120,),200)
    selected=torch.stack([practice_mask(age,j,.65,3) for j in range(3)])
    assert torch.equal(selected.sum(1),torch.full((3,),26))
    assert selected.any(0).sum()==78 and selected.sum(0).max()==1
    assert not practice_mask(age,1,0.,3).any()
    assert not practice_mask(age*0,0,1.,3).any()
    with pytest.raises(ValueError):
        practice_mask(age,0,1.12,3)
    with pytest.raises(ValueError):
        practice_mask(age,0,.7,0)


def test_focus_reset_after_bootstrap_does_not_poison_advantages():
    from supermimic.badminton.motor_experts import finish_rollout
    class Fake:
        age=torch.ones(12,dtype=torch.long)
        changed=None
        def reset(self,mask,practice=False):
            self.changed=mask
            assert practice
            value.fill_(900.)
    env=Fake()
    value=torch.ones(12)*4.
    r=torch.ones(1,12)
    terminal=r.bool()
    terminal[0,::2]=False
    a=finish_rollout(env,1,.5,3,r,r*0,terminal,value,.9)
    assert env.changed.sum()==2
    assert value[0]==900.
    torch.testing.assert_close(a[0,::2],torch.full((6,),4.6))
    torch.testing.assert_close(a[0,1::2],torch.ones(6))


def test_burst_stats_reject_wrong_direction_and_include_failed_windows():
    from supermimic.badminton.motor_experts import burst_stats,summarize
    target=torch.tensor([[3.,0.,0.],[0.,3.,0.],[-3.,0.,0.],[4.,0.,0.],[1.,0.,0.]])
    measured=torch.tensor([[2.6,1.,0.],[3.,0.,0.],[2.,0.,0.],[4.8,0.,0.],[22.,0.,0.]])
    failed=torch.tensor([0,0,0,1,0],dtype=torch.bool)
    a=burst_stats(measured,target,failed)
    b=burst_stats(measured,target*.1,failed)
    d=summarize(torch.stack([a,b]))
    assert d['fast_frames']==4 and d['training_fast_fraction']==pytest.approx(.4)
    assert d['training_fast_match']==pytest.approx(.25)
    assert d['training_along_ratio']==pytest.approx(.6/13.,abs=1.e-6)
    assert summarize(b[None])['training_fast_match'] is None
