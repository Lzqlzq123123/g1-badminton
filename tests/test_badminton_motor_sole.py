import numpy as np
import pytest
import torch


@pytest.mark.parametrize('hand',['left','right'])
def test_soles_follow_world_pose_and_velocity_of_six_points(hand):
    from supermimic.badminton.motor_sole import Sole
    from supermimic.badminton.mimic_motor import build
    import mujoco
    m,d,w=build(hand)
    sensor=Sole(m,w.foot_capsules,'cpu')
    rng=np.random.default_rng(324)
    q=rng.normal(size=(8,36))
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    q[:,7:]=rng.uniform(*m.jnt_range[1:].T,size=(8,29))
    v=rng.normal(size=(8,35))*5.
    pred=sensor.state(torch.Tensor(q),torch.Tensor(v))
    assert pred.shape==(8,2,3,6)
    for i,x in enumerate(q):
        d.qpos[:]=x
        d.qvel[:]=v[i]
        mujoco.mj_forward(m,d)
        for j,foot in enumerate(w.foot_capsules):
            for k,g in enumerate(foot[[3,1,5]]):
                point=d.geom_xpos[g]+(1 if not k else -1)*m.geom_size[g,1]*d.geom_xmat[g].reshape(3,3)[:,2]
                jac=np.empty((3,35))
                mujoco.mj_jac(m,d,jac,None,point,m.geom_bodyid[g])
                np.testing.assert_allclose(pred[i,j,k],np.r_[point,jac@v[i]],atol=1.5e-5)


def test_geometry_cues_are_local_and_contact_does_not_cross_clips():
    from supermimic.badminton.motor_sole import features,WIDTH
    q=torch.zeros((1,36))
    q[:,3]=1.
    goals=torch.zeros(10,2,3,6)
    goals[...,2]=.01
    old=goals[:1].clone()
    last=torch.full((10,),3)
    k=torch.tensor([2])
    out=features(q,old,goals,k,last)
    assert out.shape==(1,WIDTH) and torch.isfinite(out).all()
    goals[4:]=50.
    assert torch.equal(features(q,old,goals,k,last),out)
    # Translate the entire court and rotate it about Z. Preserve relative cues.
    old[...,0]=.06
    old[...,3]=1.2
    shifted=features(q,old,goals,k,last)
    assert not torch.equal(shifted,out)
    q[:,3]=0.
    q[:,6]=1.
    for a in [old,goals]:
        a[...,:2]=2.-a[...,:2]
        a[...,3:5]*=-1.
    torch.testing.assert_close(features(q,old,goals,k,last),shifted,atol=2.e-6,rtol=1.e-5)


def test_ground_foot_speed_and_aerial_clearance_are_not_interchangeable():
    from supermimic.badminton.motor_sole import credit
    goals=torch.zeros(2,2,3,6)
    goals[0,...,2]=.01
    goals[1,...,2]=.3
    same=credit(goals,goals)
    broken=goals.clone()
    broken[0,...,3]=1.6
    broken[1,...,2]=.01
    assert torch.all(same>credit(broken,goals))
    lean=goals.clone()
    lean[0,0,0,2]+=.06
    assert same[0]>credit(lean,goals)[0]
    assert torch.isfinite(same).all()


@pytest.mark.parametrize('experts',[0,4])
def test_insert_sole_sensors_without_changing_first_command_or_adam(experts):
    from supermimic.badminton.motor_sole import WIDTH
    from supermimic.badminton.motor_experts import GatedCorrection
    from supermimic.badminton.motor_ppo import Residual,restore_residual
    preview=GatedCorrection.preview
    width=preview+110
    net=Residual(width,True,experts)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    x=torch.randn(6,width)
    mu,std,v=net(x)
    (mu.mean()+std.mean()+v.mean()).backward()
    opt.step()
    record=dict(config=dict(width=width,preview=True,racket=1.,spring=1.,boost=True,experts=experts),
                policy=net.state_dict(),optim=opt.state_dict())
    larger=Residual(width+WIDTH,True,experts)
    new=torch.optim.Adam(larger.parameters(),lr=.001)
    restore_residual(larger,new,record,True,True,True,sole=True)
    y=torch.cat([x[:,:-preview],torch.randn(6,WIDTH),x[:,-preview:]],1)
    torch.testing.assert_close(net.predict(x),larger.predict(y))
    torch.testing.assert_close(net.critic(x),larger.critic(y))
    assert torch.count_nonzero(new.state[larger.actor[0].weight]['exp_avg'][:,110:110+WIDTH])==0
    larger.predict(y).sum().backward()
    new.step()
    with pytest.raises(ValueError):
        restore_residual(larger,new,record,True,True,True)
