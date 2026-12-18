"""Local motor planning compares branches, never changes physical state to a prediction."""
import numpy as np
import pytest
import torch


def test_future_steering_respects_both_edges_of_each_packed_request():
    from supermimic.badminton.motor_horizon import frames
    step=frames(7,torch.tensor([0,3,-2,1]))
    assert step[0].tolist()==[0,10,14,22]
    assert step[6].tolist()==[6,13,18,27]
    with pytest.raises(ValueError):
        frames(7,torch.zeros(3,2))


def test_choose_acts_on_physical_risk_and_permitted_cost_only():
    from supermimic.badminton.motor_horizon import choose
    score=np.array([[1.,1.,1.],[1.,1.,1.],[1.,1.,1.]])
    bad=np.zeros_like(score,dtype=bool)
    assert choose(score,bad,0,.05)==0
    assert choose(score,bad,2,.05)==2
    score[:,1]+=.15
    assert choose(score,bad,1,.05)!=1
    score[:,0]=0.
    bad[-1,0]=True
    assert choose(score,bad,1,.05)==2
    bad[0,1]=True
    bad[1,2]=True
    assert choose(score,bad,1,.05)==0
    score[0,0]=np.nan
    with pytest.raises(ValueError):
        choose(score,bad,1,.05)


def test_orientation_is_quaternion_sign_invariant_and_terminals_are_costly():
    from supermimic.badminton.motor_horizon import loss
    q=np.zeros((2,36))
    q[:,2]=.72
    q[0,3]=1.
    q[1,3]=-1.
    ref=q[0].copy()
    feet=np.array([[.01,.01,.26]]*2)
    u=np.zeros((2,3))
    v=u.copy()
    args=q,v,feet,u,u,ref,v[0],feet[0],u[0],u[0],1.
    score,bad=loss(*args)
    assert score[0]==score[1] and not bad.any()
    q[1,0]=.41
    q[1,2]=.30
    score,bad=loss(*args)
    assert score[0]<score[1] and bad.tolist()==[False,True]


def test_state_copy_and_motor_replay_are_exact():
    import mujoco
    from supermimic.badminton.motor_horizon import clone,step
    from supermimic.badminton.mimic_motor import build
    m,d,body=build('right')
    ctrl=d.qpos[body.q].copy()
    step(m,d,body,ctrl)
    snapshot=d.qpos.copy()
    branch=mujoco.MjData(m)
    clone(m,d,[branch])
    ctrl[3]+=.08
    for _ in range(5):
        step(m,branch,body,ctrl)
    assert np.array_equal(d.qpos,snapshot)
    for _ in range(5):
        step(m,d,body,ctrl)
    assert np.array_equal(d.qpos,branch.qpos)
    assert np.array_equal(d.qacc_warmstart,branch.qacc_warmstart)


def test_drive_is_a_bounded_leg_request_only_close_to_takeoff():
    import mujoco
    from supermimic.badminton.motor_horizon import boost,energy
    from supermimic.badminton.mimic_motor import build
    m,d,body=build('left')
    mujoco.mj_forward(m,d)
    q=d.qpos.copy()
    before=d.ctrl.copy()
    on=boost(m,d,body,1.)
    assert on.shape==(29,) and (on[12:]==0.).all()
    assert np.linalg.norm(on)>0. and np.max(abs(on))<=.62
    np.testing.assert_array_equal(d.qpos,q)
    np.testing.assert_array_equal(d.ctrl,before)
    d.qpos[2]+=1.3
    mujoco.mj_forward(m,d)
    assert not boost(m,d,body,1.).any()
    phase=np.zeros((65,8))
    assert not energy(phase).any()
    phase[18:35,0]=np.linspace(.2,1.,17)
    out=energy(phase)
    assert out[0].max()==0. and out[-1].max()==0.
    assert (np.max(out,axis=0)>.42).all()


def test_athletic_loss_prefers_clearance_at_peak_and_reverts_between_jumps():
    from supermimic.badminton.motor_horizon import aerial
    q=np.zeros((2,36))
    q[:,2]=.94
    v=np.zeros((2,3))
    feet=np.array([[.005,0.,.43],[.123,.16,.46]])
    assert np.all(aerial(q,v,feet,np.zeros(8))==0.)
    phase=np.array([0.,1.,0.,1.,.97,.07,.155,.02])
    good=aerial(q,v,feet,phase)
    assert good[1]<good[0]
    v[1,2]=-3.
    phase[0]=1.
    assert aerial(q,v,feet,phase)[1]>good[1]
