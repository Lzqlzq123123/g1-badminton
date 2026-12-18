import numpy as np
import pytest


def test_refit_restores_continuous_shoulder_during_handover_only():
    from supermimic.badminton.g1_retarget import reset_swing
    t=np.linspace(0.,2.,201)
    prior=np.zeros((201,36))
    prior[:,3]=1.
    prior[:,29:]=1.25
    relaxed=reset_swing(t,prior,'right',(.4,1.2),strength=1.,ramp=.2)
    np.testing.assert_array_equal(relaxed[t<=.4],prior[t<=.4])
    np.testing.assert_array_equal(relaxed[t>=1.2],prior[t>=1.2])
    np.testing.assert_array_equal(relaxed[:,:29],prior[:,:29])
    assert np.max(abs(np.diff(relaxed[:,29])))<.2
    assert relaxed[84,29]<-.3
    assert relaxed[84,30]<-.2
    np.testing.assert_array_equal(prior[:,29:],1.25)
    left=reset_swing(t,prior,'left',(.4,1.2),strength=1.,ramp=.2)
    assert left[84,23]>.2
    np.testing.assert_array_equal(left[:,29:],prior[:,29:])
    with pytest.raises(ValueError):
        reset_swing(t,prior,'right',(.4,.4))


def test_refit_does_not_write_to_frozen_prefix():
    from supermimic.badminton.g1_retarget import pinned_update
    from supermimic.badminton.g1_fit import Target,Solver
    from supermimic.badminton.mimic_motor import build
    m,d,w=build('right')
    solver=Solver(m,w,threads=1)
    target=Target.constant(d.qpos,32)
    q=target.q.copy()
    load=np.zeros((len(q),2,4,3))
    traj,_=pinned_update(solver,target,q,load,3,[.3],hold=4)
    np.testing.assert_array_equal(q[:4],traj['q'][:4])
    np.testing.assert_array_equal(load[:4],traj['load'][:4])
    assert abs(traj['load'][5:]).max()>5.
    np.testing.assert_array_equal(q,target.q)
    assert np.isfinite(traj['cost']).all()


def test_fine_clearance_checks_intermediate_sweeps():
    from supermimic.badminton.g1_retarget import densify
    q=np.zeros((3,36))
    q[:,3]=[1.,-1.,1.]
    q[:,0]=[0.,.10,.62]
    t=np.array([0.,.01,.021])
    time,path=densify(t,q,subdivide=6)
    np.testing.assert_allclose(time[::6],t)
    np.testing.assert_allclose(abs(path[::6]),abs(q))
    np.testing.assert_allclose(np.linalg.norm(path[:,3:7],axis=1),1.)
    assert len(time)==13 and abs(path[3,0]-.05)<1.e-9

def test_bilateral_push_keeps_actual_impact_and_earlier_steps_locked():
    import pytest
    from supermimic.badminton.g1_retarget import jump_stance
    t=np.arange(120)*.01
    on=np.zeros((len(t),2))
    on[:52,1]=340.
    h=np.zeros((len(t),8))
    h[69,0]=-1.
    y=jump_stance(t,on,h,.36,.52,.92)
    np.testing.assert_array_equal(y[:36],on[:36])
    assert (y[37:51]>120.).all()
    assert (y[52:92]==0).all()
    np.testing.assert_array_equal(y[93:],on[93:])
    assert on[46,0]==0.
    with pytest.raises(ValueError):
        jump_stance(t,on,h,.32,.41,.66)

def test_takeoff_seed_opens_legs_under_the_body_and_preserves_the_striking_arm():
    from supermimic.badminton.g1_retarget import push_seed
    t=np.arange(200)*.01
    q=np.zeros((len(t),36))
    q[:,3]=1.
    q[:,8]=.95
    q[:,14]=-.56
    q[:,29:]=.85
    h=np.zeros((len(t),8))
    h[98,0]=-1.
    a=push_seed(t,q,h,.49,.76,1.19,.92)
    assert np.abs(a[68,[8,14]]).max()<.35
    assert (a[60,[10,16]]>.7).all()
    assert a[60,10]>a[76,10]
    np.testing.assert_array_equal(a[:8],q[:8])
    np.testing.assert_array_equal(a[165:],q[165:])
    np.testing.assert_array_equal(a[:,22:],q[:,22:])
    np.testing.assert_allclose(np.linalg.norm(a[:,3:7],axis=1),1.)
    np.testing.assert_array_equal(q[:,8],.95)

def test_landing_initialization_does_not_apply_support_during_flight():
    from supermimic.badminton.g1_retarget import landing_stance
    t=np.arange(140)*.01
    on=np.zeros((len(t),2))
    on[80:]=[0.,336.]
    y=landing_stance(t,on,.72,.94)
    assert np.all(y[:72]==0.)
    assert np.all(y[72:94]>140.)
    assert y[72].sum()>y[93].sum()
    assert np.array_equal(y[95:],on[95:])
    with pytest.raises(ValueError):
        landing_stance(t,on,.94,.72)

def test_midflight_camera_can_start_with_a_fresh_arm_and_no_prefix():
    from supermimic.badminton.g1_retarget import fit_start
    t=np.arange(100)*.01
    assert fit_start(t,.24)==(20,4)
    assert fit_start(t,0.)==(0,0)
    for invalid in (-.2,.02,.99):
        with pytest.raises(ValueError):
            fit_start(t,invalid)


def test_change_shot_requests_keeps_clock_sign_and_never_uses_outside_leverage():
    import mujoco
    from supermimic.badminton.g1_retarget import change_shots
    from supermimic.badminton.mimic_motor import build
    m,d,_=build('left')
    t=np.arange(6)*.01
    q=np.tile(m.qpos0,(6,1))
    old=np.zeros((6,8))
    old[3,0]=-1.
    mujoco.mj_fwdPosition(m,d)
    site=m.site('near/sweet_spot').id
    p=d.site_xpos[site]
    n=-d.site_xmat[site].reshape(3,3)[:,2]
    shot=dict(side=0,time=.03012,point=p+.017*n,incoming=-2.*n,outgoing=20.*n,normal=n)
    a=change_shots(m,t,q,old,[shot],0)
    move=dict(shot,point=p+[.25,-.18,.13])
    b=change_shots(m,t,q,old,[move],0)
    assert a[3,0]==b[3,0]==-1.
    np.testing.assert_allclose(a[3,7],b[3,7])
    assert a[3,7]>5.
    np.testing.assert_allclose(b[3,1:4],move['point'])
    np.testing.assert_array_equal(old[:,1:],0.)
    with pytest.raises(ValueError):
        change_shots(m,t,q,old,[dict(move,time=.033)],0)
    with pytest.raises(ValueError):
        change_shots(m,t,q,old,[],0)
    with pytest.raises(ValueError):
        change_shots(m,t,q,old,[dict(move,normal=np.zeros(3))],0)


def test_reseed_scissor_step_keeps_the_root_and_swing_and_returns_to_reference():
    from supermimic.badminton.g1_retarget import step_seed
    t=np.arange(301)/100.
    q=np.random.default_rng(9).normal(size=(len(t),36))
    prev=q.copy()
    result=step_seed(t,q,(1.,1.4,1.72),.94)
    np.testing.assert_array_equal(prev,q)
    np.testing.assert_array_equal(result[:,:7],q[:,:7])
    np.testing.assert_array_equal(result[:,19:],q[:,19:])
    np.testing.assert_array_equal(result[(t<=1.)|(t>=1.72)],q[(t<=1.)|(t>=1.72)])
    assert result[140,8]>0 and result[140,14]<0
    assert abs(result[140,9]-result[140,15])<.32
    with pytest.raises(ValueError):
        step_seed(t,q,(1.,1.4,1.4),.92)


def test_hand_clearance_seed_updates_only_the_free_arm_and_its_velocity():
    from supermimic.badminton.g1_retarget import arm_window
    t=np.arange(101)*.01
    q=np.zeros((101,36))
    v=np.ones((101,35))
    start,new=arm_window(t,q,q.copy(),v,'left',(.2,.8),1.,.62,.15,None,free=True)
    np.testing.assert_array_equal(start[:,:29],0.)
    np.testing.assert_array_equal(new[:,:29],0.)
    np.testing.assert_array_equal(v[:,:28],1.)
    assert np.max(abs(v[:,28:]-1.))>1.
    assert start[40,30]<-.4 and new[40,30]==pytest.approx(start[40,30]*.62)
    np.testing.assert_array_equal(q,0.)


def test_rolling_refit_retains_stride_camera_and_contact_metadata():
    from supermimic.badminton.g1_retarget import restore_target
    t=np.arange(23)*.02
    prior=dict(t=t,desired=np.zeros((23,36)),desired_v=np.ones((23,35)),
               on=np.ones((23,2)),hits=np.zeros((23,8)))
    assert restore_target(prior,slice(3,None)).stride==0.
    prior.update(marks=np.arange(23*6).reshape(23,2,3),camera=np.eye(3,4),
                 visual=np.array(.413),stride=np.array(2.34))
    result=restore_target(prior,slice(3,None))
    assert result.stride==2.34 and result.visual==.413
    np.testing.assert_array_equal(result.camera,prior['camera'])
    np.testing.assert_array_equal(result.marks,prior['marks'][3:])
    np.testing.assert_array_equal(result.v,prior['desired_v'][3:])
    for bad in (np.nan,6.01,-.01):
        with pytest.raises(ValueError,match='stride'):
            restore_target(dict(prior,stride=bad),slice(None))


def test_takeoff_load_prior_peaks_before_liftoff_without_creating_flight_force():
    from supermimic.badminton.g1_retarget import jump_stance
    t=np.arange(150)*.01
    o=np.zeros((len(t),2))
    h=np.zeros((len(t),8))
    h[90,0]=1.
    emphasis=jump_stance(t,o,h,.31,.62,1.21,push=1.)
    assert 425.<emphasis[57,0]<540.
    assert emphasis[40,0]<emphasis[57,0]
    np.testing.assert_array_equal(emphasis[:,0],emphasis[:,1])
    assert not np.any(emphasis[62:])
    with pytest.raises(ValueError):
        jump_stance(t,o,h,.31,.62,1.21,push=-.4)

def test_replan_can_change_only_future_flights_preserving_committed_recoil():
    import numpy as np
    import pytest
    from supermimic.badminton.g1_retarget import fixed_prefix
    def hit(side,t):
        return dict(side=side,time=t,point=[3.,.1,1.],normal=[1.,0.,0.],
                    incoming=[2.,0.,0.],outgoing=[-6.,0.,1.])
    prior=[hit(0,.2),hit(1,.7),hit(0,1.4)]
    new=prior[:2]+[dict(prior[2],point=[3.2,.15,1.])]
    fixed_prefix(prior,new,1.)
    for key,val in [('point',[3.2,.1,1.]),('incoming',[2.,4.,1.]),('normal',[0.,0.,1.]),
                    ('outgoing',[-9.,0.,1.]),('time',.3),('side',1)]:
        with pytest.raises(ValueError):
            fixed_prefix(prior,[dict(prior[0],**{key:val})]+new[1:],1.)
    with pytest.raises(ValueError):
        fixed_prefix(prior,new[1:],1.)
    with pytest.raises(ValueError):
        fixed_prefix(prior,new,1.401)


def test_load_seed_leaves_run_corrections_and_independent_swing_velocity_intact():
    import mujoco
    from supermimic.badminton.g1_retarget import push_velocity
    # A free root and 29 one-axis joints.
    links=''.join('<body><joint/><geom type="sphere" size=".02"/>' for _ in range(29))
    xml=('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".12"/>'+
         links+29*'</body>'+'</body></worldbody></mujoco>')
    m=mujoco.MjModel.from_xml_string(xml)
    x=np.tile(m.qpos0,(11,1))
    x[:,7]=np.arange(len(x))*.01
    ref=np.full((len(x),35),4.3)
    v=push_velocity(m,np.arange(len(x))*.01,x,ref,np.arange(2,7))
    np.testing.assert_allclose(v[2:7,6],1.)
    np.testing.assert_allclose(v[:,18:],4.3)
    np.testing.assert_allclose(v[:,:3],4.3)
    np.testing.assert_allclose(v[:2],4.3)
    np.testing.assert_allclose(v[7:],4.3)
    np.testing.assert_allclose(ref,4.3)


def test_ballistic_jump_seed_preserves_all_prior_cues_outside_the_takeoff():
    from supermimic.badminton.g1_retarget import vertical_seed
    t=np.arange(0.,3.01,.01)
    q=np.zeros((len(t),36))
    q[:,2]=.72
    v=np.full((len(t),35),.32)
    original=q.copy()
    result,speed=vertical_seed(t,q,v,1.,1.25,1.75,1.)
    assert np.array_equal(q,original)
    assert np.array_equal(result[:,3:],q[:,3:])
    assert np.array_equal(result[:,:2],q[:,:2])
    assert np.array_equal(speed[:,3:],v[:,3:])
    outside=(t<=.80)|(t>=2.14)
    assert np.array_equal(result[outside],q[outside])
    assert np.array_equal(speed[outside],v[outside])
    assert result[110,2]<.65
    assert result[150,2]==pytest.approx(.765+9.81*.5**2/8)
    assert speed[150,2]==pytest.approx(0.,abs=.002)
    assert speed[125,2]==pytest.approx(2.4525)
    assert speed[175,2]==pytest.approx(-2.4525)
    assert np.max(np.abs(np.diff(result[:,2])))<.03
    with pytest.raises(ValueError):
        vertical_seed(t,q,v,1.,1.25,1.75,1.1)


def test_double_support_drives_only_the_last_part_of_each_approach():
    from supermimic.badminton.g1_retarget import drive_window,restore_target
    t=np.arange(201)*.01
    w=drive_window(t,.25,.55,4.)
    assert np.all((w==0.)|((t>=.38)&(t<.55)))
    assert np.all(w[(t>=.47)&(t<.55)]==4.)
    assert w[40]<w[42]<w[46]
    assert drive_window(t,.50,.55,4.)[49]==0.
    for bad in [-1.,np.nan,9.]:
        with pytest.raises(ValueError):
            drive_window(t,.25,.55,bad)
    prior=dict(t=t,desired=np.zeros((len(t),36)),desired_v=np.zeros((len(t),35)),
               on=np.ones((len(t),2))*350.,hits=np.zeros((len(t),8)),drive=w)
    part=slice(10,120)
    np.testing.assert_allclose(restore_target(prior,part).drive,w[part])
    del prior['drive']
    assert restore_target(prior,part).drive is None


def test_local_jump_solver_keeps_untouched_future():
    from supermimic.badminton.g1_retarget import fit_finish
    t=np.arange(201)*.01
    assert fit_finish(t,12,None)==(len(t),0)
    assert fit_finish(t,12,1.35)==(139,4)
    for bad in [.12,2.,np.nan]:
        with pytest.raises(ValueError):
            fit_finish(t,12,bad)
