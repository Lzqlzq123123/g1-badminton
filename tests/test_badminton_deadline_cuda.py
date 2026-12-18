import pytest
import torch

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA physics")
def test_measured_motor_response_and_asynchronous_reset():
    from supermimic.badminton.deadline_warp import Court
    e=Court(4096, .002)
    e.target[:] = e.q[:,:2]+torch.tensor([.6,.65],device=e.device)
    e.eta[:]=.8
    e.heading.zero_()
    u=torch.zeros(4096,19,device=e.device)
    u[1::2,1]=-1.
    start=e.q.clone()
    for _ in range(6):
        obs,r,terminal,stats=e.advance(u)
    assert e.control_count==4096*6 and e.physics_count==4096*60
    assert (obs.isfinite().all() and r.isfinite().all() and not terminal.any())
    assert (e.q[1::2]-e.q[::2]).abs().max()>.001
    assert (e.q[:,:2]-start[:,:2]).abs().max()>.001
    assert (e.q[:,2]>.6).all() and not e.overflows.item()
    middle=e.q.clone()
    e.restore(torch.arange(e.n,device=e.device)%2==0)
    torch.testing.assert_close(e.q[::2],start[::2])
    torch.testing.assert_close(e.q[1::2],middle[1::2])


def test_ppo_update_changes_policy_and_reports_kl():
    from supermimic.badminton.deadline import Arrival,update,log_probability
    model=Arrival(33)
    x=torch.randn(16,33)
    with torch.no_grad():
        m,std,v=model(x)
        u=m+torch.randn_like(m)*std
        old=log_probability(u,m,std)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    stats=update(model,opt,x,u,old,v,torch.linspace(-1.,1.,16),epochs=2,batch_size=8)
    assert (model(x)[0]-m).abs().max()>1e-5
    assert stats["updates"]==4 and stats["kl"]>=0

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA physics')
def test_stable_physical_foot_load_and_slip_on_standing_court():
    from supermimic.badminton.deadline_warp import Court
    e=Court(64,.002,course="stop")
    e.target[:]=e.q[:,:2]
    e.heading.zero_()
    e.eta.fill_(1.)
    for _ in range(5):
        _,r,_,stats=e.advance(torch.zeros((64,19),device=e.device))
    assert (e.load.sum(1)>120.).all()
    assert (e.load.sum(1)<650.).all()
    assert (stats[:,5]>=0).all() and (stats[:,5]<.3).all()
    assert torch.isfinite(r).all()
