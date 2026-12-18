import numpy as np
import pytest


@pytest.fixture(scope='module')
def robot():
    from supermimic.badminton.g1_fit import Solver
    from supermimic.badminton.mimic_motor import build
    m,d,mot=build('left')
    return Solver(m,mot,threads=2),d.qpos.copy()


def test_inverse_and_loaded_derivatives_match_mujoco(robot):
    import mujoco
    solver,q=robot
    rng=np.random.default_rng(122)
    m=solver.free
    q=q.copy()
    mujoco.mj_integratePos(m,q,rng.normal(size=35),.17)
    v,a=rng.normal(size=(2,35))*3.
    d=mujoco.MjData(m)
    d.qpos[:]=q
    d.qvel[:]=v
    d.qacc[:]=a
    mujoco.mj_inverse(m,d)
    f=np.zeros((2,4,3))
    tau,grad=solver.inverse(q,v,a,f)
    np.testing.assert_allclose(tau,d.qfrc_inverse,atol=1.e-8)
    f=rng.normal(size=f.shape)*10.
    f[:,:,2]+=55.
    tau,grad=solver.inverse(q,v,a,f)
    np.testing.assert_allclose(tau[:3],d.qfrc_inverse[:3]-f.sum((0,1)),atol=1.e-7)
    for _ in range(5):
        dx=rng.normal(size=(3,35))
        def delta(h):
            pos=q.copy()
            mujoco.mj_integratePos(m,pos,dx[0],h)
            return solver.inverse(pos,v+h*dx[1],a+h*dx[2],f)[0]
        observed=(delta(1.e-6)-delta(-1.e-6))/2.e-6
        np.testing.assert_allclose(grad@dx.flatten(),observed,atol=.0015,rtol=.0001)


def test_step_is_descent_for_unsupported_standing_pose(robot):
    from supermimic.badminton.g1_fit import Target
    solver,q=robot
    target=Target.constant(q,17)
    pos=target.q.copy()
    load=np.zeros((len(pos),2,4,3))
    out=solver.evaluate(target,pos,load,improve=True)
    assert out['tau'][7,2]>200.
    trial,f=solver.advance(pos,load,out,.125)
    new=solver.evaluate(target,trial,f)
    assert new['cost'].sum()<out['cost'].sum()
    assert np.median(new['tau'][:,2])<out['tau'][7,2]
    assert np.allclose(np.linalg.norm(trial[:,3:7],axis=1),1.)


def test_contact_seed_preserves_ballistic_flight_and_alternating_steps():
    from supermimic.badminton.g1_fit import support_mask
    t=np.arange(100)/50.
    load=np.zeros((100,2))
    load[:30,0]=330.
    load[29:55,1]=340.
    load[78:,0]=330.
    load[86,0]=0.
    on=support_mask(load,t)
    assert (on[10]==[1,0]).all()
    assert (on[45]==[0,1]).all()
    assert not on[63:70].any()
    assert on[86,0]==1


def test_ready_arm_preserves_exact_strike_and_avoids_body_crossing():
    from supermimic.badminton.g1_fit import guard
    y=np.zeros((201,35))
    t=np.arange(201)*.01
    y[:,21:28]=np.array([.8,.66,.21,.51,1.25,.48,.92])
    x=guard(t,y,np.array([1.]),True)
    np.testing.assert_allclose(x[100],y[100])
    np.testing.assert_allclose(x[:,:21],y[:,:21])
    np.testing.assert_allclose(x[:,28:],y[:,28:])
    assert x[0,21]<-.35 and x[0,22]>.15

def test_footwork_blend_preserves_shot_and_wraps_heading():
    from supermimic.badminton.g1_fit import footwork_bias
    x=np.zeros((3,35))
    x[:,5]=np.pi-.01
    driven=np.ones_like(x)
    driven[:,5]=-np.pi+.07
    bias=footwork_bias(x,driven,.7,.5)
    np.testing.assert_allclose(bias[:,5],.04)
    np.testing.assert_allclose(bias[:,:2],.5)
    np.testing.assert_allclose(bias[:,6:18],.7)
    assert np.max(abs(bias[:,18:]))==0.

def test_balance_arm_seed_excludes_racket_arm_and_other_joints():
    from supermimic.badminton.g1_fit import balance_arm
    x=np.zeros((13,35))
    for left in (True,False):
        y=balance_arm(x,left,1.)
        j=28 if left else 21
        np.testing.assert_array_equal(y[:,:j],0.)
        np.testing.assert_array_equal(y[:,j+7:],0.)
        assert abs(y[0,j+1])>.6
        assert y[0,j+3]>.45

def test_upper_body_prior_differentiates_racket_and_balance_sides():
    from supermimic.badminton.g1_fit import footwork_bias
    x=np.zeros((5,35))
    for left in (True,False):
        b=footwork_bias(x,np.ones_like(x),.8,.45,.7,.2,left)
        np.testing.assert_allclose(b[:,18:21],.7)
        np.testing.assert_allclose(b[:,21:28],.2 if left else .7)
        np.testing.assert_allclose(b[:,28:],.7 if left else .2)

def test_low_fast_sole_penalty_has_no_effect_above_ground(robot):
    from supermimic.badminton.g1_fit import Target
    import mujoco
    solver,q=robot
    m=solver.m
    d=mujoco.MjData(m)
    d.qpos[:]=q
    mujoco.mj_fwdPosition(m,d)
    t=Target.constant(q,5)
    t.q[:,2]-=solver.mot.sole_clearance(d).min()+.0004
    t.q[:,0]+=np.arange(5)*.022
    f=np.zeros((5,2,4,3))
    def loss(w):
        r=solver.evaluate(t,t.q,f,release=w)
        return r['cost'][:,10].sum()
    assert loss(1.)>loss(0.)+2.
    t.q[:,2]+=.04
    assert abs(loss(1.)-loss(0.))<1.e-7

def test_native_camera_cost_agrees_with_human_proportion_projection(robot):
    from supermimic.badminton.g1_fit import Target
    from supermimic.badminton.g1_similarity import limb_pixels
    from supermimic.badminton.video_fit import Rig
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.motor_assay import render_pose
    cam=np.array([[53.,1.4,-2.,320.],[.4,-19.,-61.,156.],[0.,.023,.003,1.]])
    left,q=robot
    m,d,w=build('right')
    rig=Rig(m,w)
    data=Target.constant(q,4)
    data.q[:,7:]+=np.random.default_rng(25).normal(size=(4,29))*.22
    p=limb_pixels(rig,render_pose(data.q),cam)
    f=np.zeros((4,2,4,3))
    base=left.evaluate(data,data.q,f)['cost'][:,0]
    data.camera=cam
    data.marks=np.concatenate([p,np.ones((4,12,1))],axis=2)
    data.visual=1.
    pred=left.evaluate(data,data.q,f,improve=True)['cost'][:,0]
    np.testing.assert_allclose(pred,base,atol=1.e-8)
    data.marks[1,:,0]+=10.
    data.marks[2,:,2]=0.
    data.marks[2,:,0]+=50.
    moved=left.evaluate(data,data.q,f)['cost'][:,0]
    assert moved[1]>base[1]+5.
    np.testing.assert_allclose(moved[2],base[2],atol=1.e-9)


def test_video_tracking_does_not_reward_interpolated_absences():
    from supermimic.badminton.g1_fit import camera_targets
    raw=dict(kp=np.ones((6,2,17,3)),frame=np.arange(6)+95,fps=25.,
             wide=np.array([1,1,0,1,1,1],dtype=bool))
    raw['kp'][:,:,:,0]=np.arange(6)[:,None,None]
    raw['kp'][4,0,5,2]=.12
    t=np.array([0.,.02,.08,.16,.2,.22])
    y=camera_targets(raw,t,0)
    assert y.shape==(6,12,3)
    assert y[1,0,0]==pytest.approx(.5)
    assert not y[2,:,2].any()
    assert y[3,0,2]==0 and y[3,1,2]>0
    assert not y[-1,:,2].any()

def test_jump_support_comes_from_dual_foot_evidence_only():
    from supermimic.badminton.g1_fit import airborne_prior
    t=np.arange(0.,3.,.01)
    soles=np.zeros((len(t),2))
    j=(t>1.21)&(t<1.60)
    soles[j,0]=.26
    assert not airborne_prior(t,soles).any()
    soles[j,1]=.255
    w=airborne_prior(t,soles)
    assert 0.<=w.min()<=w.max()<=1.
    assert w[j].min()>.98 and w[0]==w[-1]==0.
    assert abs(np.diff(w)).max()<.10
    soles[65:68]=.28
    assert airborne_prior(t,soles)[66]==0.


def test_recovery_keeps_earlier_shot_goals_and_returns_to_ready():
    from supermimic.badminton.g1_fit import recover_pose
    t=np.arange(0.,1.5,.01)
    x=np.zeros((len(t),35)); x[:,0]=3.;x[:,2]=.65;x[:,5]=-3.1
    x[:,7]=.3
    v=np.zeros_like(x)
    load=np.tile([0.,301.],(len(x),1))
    y,d,z=recover_pose(t,x,v,load,.66,False)
    np.testing.assert_array_equal(y[t<=.66],x[t<=.66])
    np.testing.assert_array_equal(z[t<=.66],load[t<=.66])
    assert max(abs(y[:,5]+3.1))<.2
    assert y[-1,2]>.7 and (z[-1]>80.).all()
    assert np.max(abs(d[-5:]))<.001
    np.testing.assert_array_equal(x[:,2],.65)

def test_new_motion_can_fit_contact_loads_under_locked_initial_pose(robot):
    from supermimic.badminton.g1_fit import Target
    solver,q=robot
    t=Target.constant(q,24)
    f=np.zeros((24,2,4,3))
    step=solver.evaluate(t,t.q,f,.6,improve=True,pinned=3,fix_load=False)
    assert np.count_nonzero(step['dq'][:3])==0
    assert np.max(step['df'][1,:,:,2])>5.
    fixed=solver.evaluate(t,t.q,f,.6,improve=True,pinned=3)
    assert not fixed['df'][:3].any()

def test_recovering_a_skill_enforces_pose_at_both_boundaries_but_allows_load_transfer(robot):
    from supermimic.badminton.g1_fit import Target
    solver,q=robot
    t=Target.constant(q,28)
    f=np.zeros((28,2,4,3))
    step=solver.evaluate(t,t.q,f,.6,improve=True,pinned=2,terminal=4,fix_load=False)
    assert not step['dq'][:2].any()
    assert not step['dq'][-4:].any()
    assert np.abs(step['dq'][2:-4]).max()>.0001
    assert np.max(step['df'][-2,:,:,2])>5.
    with pytest.raises(ValueError):
        solver.evaluate(t,t.q,f,.6,improve=True,pinned=17,terminal=13)

def test_sprint_fit_penalizes_lag_without_altering_inverse_dynamics(robot):
    from supermimic.badminton.g1_fit import Target,TERMS
    solver,q=robot
    target=Target.constant(q,17)
    pos=target.q.copy()
    target.q[:,0]+=target.t*3.1
    target.v[:,0]=3.1
    loads=np.zeros((len(pos),2,4,3))
    ref=solver.evaluate(target,pos,loads,improve=True)
    target.stride=1.65
    sprint=solver.evaluate(target,pos,loads,improve=True)
    for name in ('pose','rate'):
        j=TERMS.index(name)
        assert sprint['cost'][:,j].sum()>2.*ref['cost'][:,j].sum()
    for k in ('v','a','tau'):
        np.testing.assert_array_equal(sprint[k],ref[k])
    for name in ('floor','com','torque','pressure','slip','self'):
        j=TERMS.index(name)
        np.testing.assert_array_equal(sprint['cost'][:,j],ref['cost'][:,j])
    assert np.max(abs(sprint['dq']-ref['dq']))>1.e-5
    target.stride=-.1
    with pytest.raises(ValueError):
        solver.evaluate(target,pos,loads)


def test_drive_penalty_is_local_symmetric_and_does_not_apply_forces(robot):
    from supermimic.badminton.g1_fit import Target
    solver,q=robot
    ref=Target.constant(q,9)
    ref.on[:]=370.
    load=np.zeros((9,2,4,3))
    load[:,:,:,2]=92.5
    load[3:5,0,:,2]=180.
    load[3:5,1,:,2]=5.
    original=load.copy()
    baseline=solver.evaluate(ref,ref.q,load)
    ref.drive=np.zeros(9)
    blank=solver.evaluate(ref,ref.q,load)
    np.testing.assert_array_equal(blank['cost'],baseline['cost'])
    ref.drive[4:7]=5.
    test=solver.evaluate(ref,ref.q,load,improve=True)
    np.testing.assert_array_equal(test['tau'],baseline['tau'])
    np.testing.assert_array_equal(load,original)
    gap=(test['cost']-baseline['cost']).sum(axis=1)
    assert gap[4]>100.
    np.testing.assert_array_equal(np.delete(gap,4),0.)
    flip=load[:,::-1].copy()
    a=solver.evaluate(ref,ref.q,flip)
    ref.drive[:]=0.
    b=solver.evaluate(ref,ref.q,flip)
    assert abs((a['cost']-b['cost']).sum()-gap[4])<1.e-8
    ref.drive[4]=4.
    ref.on[4,0]=0.
    with pytest.raises(ValueError,match='drive'):
        solver.evaluate(ref,ref.q,load)
    for w in [np.ones(8),np.full(9,np.nan),np.full(9,-1.)]:
        ref.drive=w
        with pytest.raises(ValueError,match='drive'):
            solver.evaluate(ref,ref.q,load)


def test_unloaded_foot_cost_changes_inverse_solution_but_never_applies_forces(robot):
    from supermimic.badminton.g1_fit import Target
    solver,q=robot
    goal=Target.constant(q.copy(),21)
    goal.on[1:-1,0]=0.
    load=np.zeros((len(goal.q),2,4,3))
    load[:,1,:,2]=80.
    x=goal.q.copy()
    x[:,2]=.645
    base=solver.evaluate(goal,x,load,improve=True)
    goal.clearance=np.zeros((len(x),2))
    zero=solver.evaluate(goal,x,load,improve=True)
    for k in ('cost','dq','df'):
        np.testing.assert_array_equal(base[k],zero[k])
    goal.clearance[3:-3,0]=.113
    lift=solver.evaluate(goal,x,load,improve=True)
    assert lift['cost'].sum()>base['cost'].sum()
    assert np.max(abs(lift['dq']-base['dq']))>1.e-5
    np.testing.assert_array_equal(lift['tau'],base['tau'])
    xn,f=solver.advance(x,load,lift,.15)
    assert solver.evaluate(goal,xn,f)['cost'].sum()<lift['cost'].sum()
    goal.clearance[6,1]=.09
    with pytest.raises(ValueError):
        solver.evaluate(goal,x,load)
