"""Same-court symmetry, timing, control authority and terminal credit."""
import torch
import numpy as np


def test_controller_uses_time_remaining_and_brakes_instead_of_chasing():
    from supermimic.badminton.deadline import commands
    offset = torch.tensor([[0., .42], [0., .42], [0., .05]])
    velocity = torch.tensor([[0., 0.], [0., 0.], [0., 1.5]])
    cmd, _, _ = commands(offset,velocity,torch.zeros(3),torch.tensor([.24,1.30,.28]),torch.zeros((3,19)))
    assert cmd[0,1] > cmd[1,1] and cmd[2,1] < 0
    assert torch.isfinite(cmd).all()


def test_target_features_preserve_half_court_rotation():
    from supermimic.badminton.deadline import body_frame
    error,vel,angle=body_frame(torch.tensor([[.8,-1.],[-.8,1.]]),
        torch.tensor([[-.2,.3],[.2,-.3]]),torch.tensor([.2,np.pi+.2]),torch.tensor([.1,np.pi+.1]))
    for a in [error,vel,angle]:
        torch.testing.assert_close(a[0],a[1],atol=1e-6,rtol=0)


def test_zero_residual_and_bounded_actuator_changes():
    from supermimic.badminton.deadline import commands
    a=torch.tensor([[0.]*19,[100.]*19,[-100.]*19])
    cmd,height,offset=commands(torch.tensor([[1.,-2.]]*3),torch.zeros((3,2)),torch.zeros(3),torch.ones(3),a)
    assert not offset[0].any() and offset.shape==(3,15)
    assert 0.1 < offset.abs().max() < .3
    assert (cmd.abs() <= 3.6).all() and ((.64<=height)&(height<=.81)).all()


def test_return_disallows_credit_from_next_episode():
    from supermimic.badminton.deadline import advantage
    r=torch.tensor([[2.,1.],[10.,-10.]])
    d=torch.tensor([[True,False],[False,True]])
    v=torch.zeros_like(r)
    a=advantage(r,v,d,torch.tensor([1.,1.]),gamma=.9,lam=1.)
    torch.testing.assert_close(a,torch.tensor([[2.,-8.],[10.9,-10.]]))


def test_actor_and_critic_are_separate_and_command_affects_actor():
    from supermimic.badminton.deadline import Arrival
    model=Arrival(13)
    x=torch.randn(8,13)
    mu,std,values=model(x)
    assert values.shape==(8,) and mu.shape==(8,19) and (std>0).all()
    values.sum().backward()
    assert all(p.grad is None for p in model.actor.parameters())


def test_court_runners_change_position_without_external_wrenches():
    from supermimic.badminton.deadline_warp import build_g1
    from supermimic.badminton.footwork import G1Footwork
    import mujoco
    m,d,w,ready=build_g1(.002)
    assert isinstance(w,G1Footwork) and m.nu==29
    assert m.geom("near/strings").id>=0 and m.nq==36
    assert m.jnt_type[0]==mujoco.mjtJoint.mjJNT_FREE
    p0=d.qpos[:2].copy()
    for _ in range(40):
        ctrl=ready.copy()
        w.apply(d,np.array([.9,.1,0]),ctrl)
        d.ctrl[:]=ctrl
        mujoco.mj_step(m,d,nstep=10)
    assert d.qpos[0]-p0[0]>.13 and d.qpos[2]>.56
    assert not d.xfrc_applied.any() and not d.qfrc_applied.any()


def test_training_keeps_optimizer_and_does_not_overwrite_previous_steps(tmp_path):
    from supermimic.badminton.deadline_train import save,restore
    from supermimic.badminton.deadline import Arrival
    model=Arrival(11)
    opt=torch.optim.Adam(model.parameters())
    model(torch.randn(4,11))[0].sum().backward()
    opt.step()
    path=save(tmp_path,model,opt,2,12800,64000,11,{"seed":9})
    recovered=Arrival(11)
    second=torch.optim.Adam(recovered.parameters())
    assert restore(path,recovered,second)==(2,12800,64000)
    assert second.state_dict()["state"]
    for x,y in zip(recovered.parameters(),model.parameters(),strict=True):
        torch.testing.assert_close(x,y)
    import pytest
    with pytest.raises(FileExistsError):
        save(tmp_path,model,opt,2,12800,64000,11,{"seed":9})


def test_native_policy_preserves_dynamics_and_shadow_state():
    from supermimic.badminton.deadline import Arrival,commands,perception
    from supermimic.badminton.deadline_warp import build_g1
    from supermimic.badminton.deadline_native import NativeRunner
    m,d,w,ready=build_g1(.0005)
    goal=d.qpos[:2]+[.6,-1.3]
    inputs=(d.qpos[w.q], d.qvel[w.dq],d.xmat[w.pelvis].reshape(3,3),d.qvel[:6],
        w.sole_clearance(d),d.geom_xpos[w.foot_capsules].mean(1)-d.qpos[:3],np.zeros(19),
        goal-d.qpos[:2],.33,.78)
    args=[torch.tensor(x,dtype=torch.float32)[None] for x in inputs]
    obs,err,vel,angle=perception(*args)
    model=Arrival(obs.shape[1])
    runner=NativeRunner(model)
    cmd,h,delta=commands(err,vel,angle,args[-1],model(obs)[0]*.55)
    q=d.qpos.copy()
    v=d.qvel.copy()
    state=runner.snapshot()
    drive=runner.control(w,d,goal,.33,.78)
    for got,wanted in zip(drive,(cmd,h,delta),strict=True):
        np.testing.assert_allclose(got,wanted.detach().numpy()[0],atol=2e-6)
    runner.restore(state)
    replay=runner.control(w,d,goal,.33,.78)
    for a,b in zip(drive,replay,strict=True):
        np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(d.qpos,q)
    np.testing.assert_array_equal(d.qvel,v)


def test_full_sequence_is_charged_for_a_fall():
    from supermimic.badminton.deadline_native import summarize
    rows=[dict(error=.12,hit=True,reverse=False,span=1.4,fall=False,speed=1.,slip=.02),
          dict(error=2.,hit=False,reverse=True,span=2.4,fall=True,speed=.8,slip=.09)]
    s=summarize(rows)
    assert s["attempts"]==2 and s["arrivals"]==1 and s["falls"]==1
    assert s["reverse"]==1 and s["reverse_ok"]==0

def test_settlement_requires_braking_but_not_standing_still_far_away():
    from supermimic.badminton.deadline import settlement
    goal=torch.tensor([[.1,0.]]*3+[[1.45,0.]]*3)
    v=torch.tensor([[.16,0.],[2.,0.],[-.9,0.],[0.,0.],[1.8,0.],[-1.,0.]])
    eta=torch.tensor([0.,0.,0.,1.,1.,1.])
    r=settlement(goal,v,eta)
    assert r[0]>r[1] and r[0]>r[2]
    assert r[4]>r[3]>r[5]
    torch.testing.assert_close(r,settlement(goal.flip(1),v.flip(1),eta))


def test_alternating_course_keeps_real_turn_and_target_in_bounds():
    from supermimic.badminton.deadline import pursuit
    n=1000
    root=torch.tensor([[-2.65,0.]]).repeat(n,1)
    speed=torch.tensor([[0.,1.25]]).repeat(n,1)
    noise=torch.rand(n,8)
    noise[:,1]=.93
    target,t=pursuit(root,speed,noise,.8)
    assert (target[:,1]<-.13).all()
    assert (target[:,1].abs()<=2.25).all()
    assert t.min()>=.6 and t.max()<=1.86
    target,t=pursuit(root*torch.tensor([2.2,1.]),speed,torch.rand(n,8),1.)
    assert (target[:,0]>=-6.2).all() and (target[:,0]<=-.65).all()
