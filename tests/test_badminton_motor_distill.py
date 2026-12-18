from types import SimpleNamespace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch


def test_rotated_pd_feedback_uses_mujoco_local_tangent():
    from supermimic.badminton.motor_distill import perturb
    m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
    q=torch.tensor([[.3,.2,.72,.8,-.2,.1,.1]+[.3]*29],dtype=torch.double)
    q[:,3:7]/=q[:,3:7].norm(dim=1,keepdim=True)
    v=torch.zeros(1,35,dtype=q.dtype)
    u=torch.zeros(1,29,dtype=q.dtype)
    k=torch.randn(1,29,70,dtype=q.dtype)*.3
    delta=torch.randn(1,70,dtype=q.dtype)*.018
    expect=q[0,:7].numpy().copy()
    mujoco.mj_integratePos(m,expect,delta[0,:6].numpy(),1.)
    a,b,c=perturb(q,v,u,k,delta)
    np.testing.assert_allclose(a[0,:7],expect,atol=1e-12)
    torch.testing.assert_close(a[:,7:],q[:,7:]+delta[:,6:35])
    torch.testing.assert_close(b,v+delta[:,35:])
    torch.testing.assert_close(c,u+(k@delta.unsqueeze(2)).squeeze(2))
    eye=perturb(q,v,u,k,torch.zeros_like(delta))
    for old,new in zip((q,v,u),eye):
        torch.testing.assert_close(old,new)


def test_rank_complete_first_and_protect_source_pose(tmp_path):
    from supermimic.badminton.motor_distill import select
    import hashlib,json
    clip=tmp_path/'point_071_near.npz'
    clip.write_bytes(b'known pose')
    info=dict(split='train',stamp=clip.stem,hand='left',clip=71,side='near',
              complete=False,actual=200,planned=300,sha256=hashlib.sha256(clip.read_bytes()).hexdigest())
    a,b=[tmp_path/x for x in ('a','b')]
    for p in (a,b):
        p.mkdir()
        (p/clip.name).write_bytes(b'data')
        (p/(clip.stem+'.json')).write_text(json.dumps(info))
    def rewrite(**kwargs):
        (b/(clip.stem+'.json')).write_text(json.dumps({**info,**kwargs}))
    rewrite(complete=True,actual=300)
    assert select([b,a],clip,'left')==b/clip.name
    assert select([a,b],clip,'left')==b/clip.name
    rewrite(split='validation')
    with pytest.raises(ValueError):
        select([b],clip,'left')
    rewrite(sha256='wrong')
    with pytest.raises(ValueError):
        select([b],clip,'left')


def test_teacher_uses_good_parts_only_and_shifts_the_last_command_per_clip():
    from supermimic.badminton.motor_distill import filter_ticks,history
    q=np.zeros((30,36));q[:,2]=.74;q[:,3]=1.
    ref=q.copy()
    ref[18:,0]=1.5
    keep=filter_ticks(q,ref,complete=False)
    assert len(keep)==29 and keep[:5].all() and not keep[17:].any()
    ref[9,4]=np.nan
    assert not filter_ticks(q,ref,complete=True)[8:10].any()
    a=torch.arange(8).reshape(-1,1).float()+10
    h=history(a,torch.tensor([10,11,12,13,15,95,96,97]),torch.tensor([0,0,0,1,1,2,2,2]))
    torch.testing.assert_close(h[:,0],torch.tensor([0.,10.,11.,0.,0.,0.,15.,16.]))


def test_pd_teaching_under_ppo_changes_the_motor_head():
    from supermimic.badminton.motor_distill import motor_loss
    from supermimic.badminton.motor_ppo import Residual
    from supermimic.badminton.deadline import update,log_probability
    n=18
    model=Residual(12,boost=True)
    x=torch.randn(n,12)
    with torch.no_grad():
        mu,s,v=model(x)
        u=mu+s*torch.randn_like(mu)
        p=log_probability(u,mu,s)
    target=torch.ones(n,29)*.55
    old=model.drive[-1].weight.detach().clone()
    before=motor_loss(model,x,target).item()
    opt=torch.optim.Adam(model.parameters(),lr=.0005)
    update(model,opt,x,u,p,v,torch.zeros(n),epochs=1,batch_size=18,
           auxiliary=lambda m:motor_loss(m,x,target))
    assert not torch.equal(old,model.drive[-1].weight)
    assert motor_loss(model,x,target).item()<before
