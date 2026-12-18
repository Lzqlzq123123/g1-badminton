import numpy as np
import pytest
import torch


@pytest.mark.parametrize('hand',['left','right'])
def test_racket_state_matches_mujoco_position_normal_and_jacobian_on_both_hands(hand):
    import mujoco
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.motor_face import Face
    model,data,_=build(hand)
    batch=Face(model,'cpu')
    rng=np.random.default_rng(720)
    q=np.tile(model.qpos0,(24,1))
    q[:,:7]=rng.normal(size=(len(q),7))
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    q[:,7:]=rng.uniform(*model.jnt_range[1:].T,(len(q),29))
    v=rng.normal(size=(len(q),35))*5.
    pos,axis,speed=batch.state(torch.tensor(q).float(),torch.tensor(v).float())
    site=model.site('near/sweet_spot').id
    for j,pose in enumerate(q):
        data.qpos[:]=pose
        mujoco.mj_fwdPosition(model,data)
        jac=np.empty((3,35))
        mujoco.mj_jacSite(model,data,jac,None,site)
        np.testing.assert_allclose(pos[j],data.site_xpos[site],atol=4.e-6)
        np.testing.assert_allclose(axis[j],data.site_xmat[site].reshape(3,3)[:,2],atol=3.e-6)
        np.testing.assert_allclose(speed[j],jac@v[j],atol=6.e-5)


def test_racket_preview_clips_to_current_point_and_is_rotation_equivariant():
    from supermimic.badminton.motor_face import preview,WIDTH,STEPS
    q=torch.zeros(1,36)
    q[:,3]=1.
    frame=torch.tensor([1])
    end=torch.tensor([2,2,2,3])
    obs=[torch.tensor([[.2,1.,.55]]),torch.tensor([[1.,0.,0.]]),torch.tensor([[.2,.52,-.05]])]
    ref=torch.randn(4,10)
    steps=torch.tensor(STEPS)
    seq=preview(q,obs,ref,frame,end,steps)
    assert seq.shape==(1,WIDTH) and seq.isfinite().all()
    ref[3]=float('nan')
    torch.testing.assert_close(preview(q,obs,ref,frame,end,steps),seq)
    q[:,3]=0.
    q[:,6]=1.
    factor=torch.tensor([-1.,-1.,1.])
    ref[:,:9]*=factor.repeat(3)
    rotate=[x*factor for x in obs]
    torch.testing.assert_close(preview(q,rotate,ref,frame,end,steps),seq)


def test_racket_reward_discriminates_near_centre_wrong_face_and_passive_contact():
    from supermimic.badminton.motor_face import credit
    spot=torch.tensor([[1.,.1,1.43]]).repeat(5,1)
    axis=torch.tensor([[1.,0.,0.]]).repeat(5,1)
    target=spot.clone()
    normal=axis.clone()
    speed=axis*16.
    measured=speed.clone()
    spot[1,1]+=.24
    axis[2]=torch.tensor([0.,1.,0.])
    measured[3]*=0.
    measured[4]*=-1.
    scores=credit(spot,axis,measured,target,normal,speed,torch.ones(5))
    assert scores[0]>scores[1] and scores[0]>scores[2]
    assert scores[0]>scores[3]>scores[4]
    assert torch.isfinite(scores).all()


def test_racket_checkpoint_keeps_old_actor_and_critic_and_rejects_dropped_channels():
    from supermimic.badminton.motor_face import WIDTH
    from supermimic.badminton.motor_ppo import Residual,restore_residual
    torch.manual_seed(31)
    old=Residual(540,True)
    optimizer=torch.optim.Adam(old.parameters())
    x=torch.randn(12,540)
    pi,std,critic=old(x)
    (pi.square().mean()+critic.mean()+std.mean()).backward()
    optimizer.step()
    state=dict(config=dict(width=540,preview=True,boost=True,spring=1.1),
               policy=old.state_dict(),optim=optimizer.state_dict())
    model=Residual(540+WIDTH,True)
    optim=torch.optim.Adam(model.parameters())
    restore_residual(model,optim,state,True,jump=True,racket=True)
    obs=torch.cat([x,torch.randn(len(x),WIDTH)],1)
    torch.testing.assert_close(old.predict(x),model.predict(obs),atol=1.e-6,rtol=1.e-5)
    torch.testing.assert_close(old.critic(x),model.critic(obs))
    assert torch.count_nonzero(optim.state[model.drive[0].weight]['exp_avg'][:,-WIDTH:])==0
    updated=dict(config=dict(state['config'],width=540+WIDTH,racket=1.),
                 policy=model.state_dict(),optim=optim.state_dict())
    with pytest.raises(ValueError):
        restore_residual(old,optimizer,updated,True,jump=True)


def test_vectorized_preview_matches_independent_clips_with_different_endpoints():
    from supermimic.badminton.motor_face import preview,STEPS
    q=torch.zeros(5,36)
    q[:,3]=1.
    index=torch.tensor([0,2,5,7,9])
    ends=torch.tensor([2,2,2,8,8,8,8,8,8,11,11,11])
    data=torch.randn(12,10)
    seen=[torch.randn(5,3) for _ in range(3)]
    steps=torch.tensor(STEPS)
    batch=preview(q,seen,data,index,ends,steps)
    solo=torch.cat([preview(q[i:i+1],[x[i:i+1] for x in seen],data,index[i:i+1],ends,steps)
                    for i in range(len(index))])
    torch.testing.assert_close(batch,solo)

@pytest.mark.parametrize('hand',['left','right'])
def test_contact_servo_makes_a_bounded_pd_correction_only_on_the_striking_arm(hand):
    import mujoco
    from supermimic.badminton.motor_face import arm_jacobian, damped_inverse, servo
    from supermimic.badminton.mimic_motor import build
    m,d,_=build(hand)
    d.qpos[7:]=.3*np.sin(np.arange(29))
    mujoco.mj_fwdPosition(m,d)
    jac=arm_jacobian(m,d,hand)
    assert jac.shape==(6,7)
    def reading(q):
        d.qpos[:]=q
        mujoco.mj_fwdPosition(m,d)
        s=d.site('near/sweet_spot')
        return np.r_[s.xpos,s.xmat.reshape(3,3)[:,2]]
    q=d.qpos.copy()
    delta=np.cos(np.arange(7))
    i=15 if hand=='left' else 22
    dq=np.zeros_like(q)
    dq[7+i:14+i]=delta*1.e-6
    np.testing.assert_allclose((reading(q+dq)-reading(q-dq))/2.e-6,jac@delta,atol=1.e-6)
    inv=torch.tensor(damped_inverse(jac[None]),dtype=torch.float32)
    goal=torch.zeros(1,10)
    goal[0,:6]=torch.tensor(reading(q))
    goal[0,9]=1.
    sensed=tuple(goal[:,i:i+3].clone() for i in [0,3,6])
    assert servo(inv,sensed,goal,hand,.6).count_nonzero()==0
    sensed[0][0,0]+=.071
    u=servo(inv,sensed,goal,hand,.6)
    assert u.shape==(1,29)
    assert torch.cat([u[:,:i],u[:,i+7:]],1).count_nonzero()==0
    change=jac@u[0,i:i+7].numpy()
    assert -.12<change[0]<-.0001
    sensed[0].fill_(500.)
    assert servo(inv,sensed,goal,hand,1.).abs().max()<=.33
    assert np.isfinite(damped_inverse(np.zeros((2,6,7)))).all()
    with pytest.raises(ValueError):
        servo(inv,sensed,goal,hand,-.1)
