import numpy as np
from scipy.spatial.transform import Rotation
import torch
import pytest

from supermimic.badminton.motor_drive import (errors,features,effort,agent,
    quality,update,window_indices,Drive,segment_indices)
from supermimic.badminton.motor_reflex import tangent


def batch(n=14):
    r=np.random.default_rng(37)
    xyz=r.uniform(.3,.8,size=(n,3))
    att=Rotation.random(n,random_state=r)
    other=att*Rotation.from_rotvec(r.normal(size=(n,3))*.2)
    a=np.c_[xyz,att.as_quat(scalar_first=True),r.uniform(size=(n,29))]
    b=np.c_[xyz+.01,-other.as_quat(scalar_first=True),.011+a[:,7:]]
    v=r.normal(size=(n,35))
    return tuple(torch.tensor(x,dtype=torch.float32)for x in (a,v,b,v+.108))


def test_torch_control_errors_match_mujoco_and_ignore_quaternion_sign():
    q,v,b,z=batch()
    d=errors(b,z,q,v)
    expected=tangent(q.numpy(),v.numpy(),b.numpy(),z.numpy())
    np.testing.assert_allclose(d.numpy(),expected,atol=2.e-6)
    b[:,3:7]*=-1.
    torch.testing.assert_close(d,errors(b,z,q,v))


def test_support_horizon_cannot_reach_another_rally():
    start,end=segment_indices([10,28,8])
    assert start.tolist()==[0]*10+[10]*28+[38]*8
    assert end.tolist()==[9]*10+[37]*28+[45]*8
    i=window_indices(torch.arange(46),end)
    assert (i<=end[:,None]).all() and (i>=start[:,None]).all()
    assert (i[9]==9).all()
    with pytest.raises(ValueError):
        segment_indices([10,1])


def test_recovery_command_has_bounded_hip_torque_and_full_joint_coverage():
    x=torch.randn(4,26)
    net=Drive(26,64)
    mu,std,v=net(x)
    assert mu.shape==(4,29) and v.shape==(4,) and (std>0).all()
    assert (mu.abs()<.06).all()
    base=torch.randn(4,29)
    span=torch.linspace(.5,1.5,29)
    torch.testing.assert_close(effort(base,torch.zeros(4,29),span,.84),base)
    full=effort(base,torch.full((4,29),1.e5),span,.84)
    torch.testing.assert_close(full-base,.84*span.expand_as(base))


def test_result_prefers_accurate_recovery_over_fall_and_rewards_running():
    q,v,b,z=batch()
    q[:,2]=.73
    v[:,0]=3.
    foot=torch.randn(len(v),2,3)
    hand=torch.randn(len(v),3)
    extra=torch.zeros(len(v),29)
    def metric(b,z):
        return quality(b,z,q,v,foot,foot,hand,hand,hand,hand,extra,extra)
    reward,fall,rows=metric(q,v)
    assert (reward>0.).all() and not fall.any() and torch.isfinite(rows).all()
    z=v.clone()
    z[:,:2]=0.
    assert (metric(q,z)[0]<reward).all()
    bad=q.clone()
    bad[:,2]=.21
    r,f,_=metric(bad,v)
    assert f.all() and (r<0.).all()


def test_actor_update_is_invariant_to_gradient_scale_in_separate_critic():
    import copy
    from supermimic.badminton.deadline import log_probability
    torch.manual_seed(1332)
    first=Drive(11,32)
    second=copy.deepcopy(first)
    x=torch.randn(128,11)
    with torch.no_grad():
        mu,std,v=first(x)
        action=mu+std*torch.randn_like(mu)
        p=log_probability(action,mu,std)
        gae=torch.randn_like(v)
    for net,k in [(first,1.),(second,1000.)]:
        torch.manual_seed(555)
        opt=torch.optim.SGD(net.parameters(),lr=.005)
        update(net,opt,x,action,p,v,gae,1,64,.1,critic_weight=k)
    for u,d in zip(first.actor.parameters(),second.actor.parameters(),strict=True):
        torch.testing.assert_close(u,d)
    assert not torch.equal(first.critic[-1].weight,second.critic[-1].weight)

def test_native_and_training_controller_have_the_same_action_path():
    from supermimic.badminton.motor_drive import Goals
    from supermimic.badminton.motor_drive_eval import native
    from supermimic.badminton.motor_reflex import Reflex,context,plan_features
    from supermimic.badminton.mimic_motor import build
    m,d,w=scene=build('left')
    p=dict(q=np.tile(d.qpos.copy(),(18,1)),v=np.zeros((18,35)),t=np.arange(18)*.02,
           tau=np.zeros((18,35)),load=np.zeros((18,2,4,3)))
    goals=Goals(scene,[p],Reflex(context(plan_features(p,np.ones(29))).shape[1],64,2),
                .8,.6,'cpu')
    k=torch.tensor([0])
    x,b=goals.observe(goals.q[:1],goals.v[:1],k,torch.zeros((1,29)),.42)
    motor=Drive(x.shape[1],64)
    r=native(scene,goals,motor,.42,.69,initial_velocity=(0.,0.))
    u=effort(b,motor.actor(x),goals.span,.69)
    np.testing.assert_allclose(r['ctrl'][0],u.detach().numpy()[0],atol=1.e-5)
    assert len(r['q'])>=5
    r2=native(scene,goals,motor,.42,.69,initial_velocity=(.32,-.31))
    assert np.linalg.norm(r2['ctrl'][0]-r['ctrl'][0])>.001
    coarse=build('left',.02/14.)
    with pytest.raises(ValueError):
        native(coarse,goals,motor,.42,.69)
    sample=native(coarse,goals,motor,.42,.69,substeps=14)
    np.testing.assert_allclose(sample['ctrl'][0],r['ctrl'][0],atol=1.e-5)
    assert coarse[1].time==pytest.approx((len(sample['q'])-1)*.02)
