import numpy as np


def test_waypoint_solver_meets_target_from_new_incoming_state():
    from supermimic.badminton.g1_aim import task
    from supermimic.badminton.video_pair import Air
    event={'time':1.,'point':[-3.,.2,1.45]}
    goal={'time':1.92,'point':[3.,-1.3,1.8]}
    a=Air(.41,[2.,.1,1.65],[-17.,.12,3.5])
    b=Air(.41,[2.,.1,1.65],[-17.,.32,3.52])
    A=task(a,event,goal)
    B=task(b,event,goal)
    np.testing.assert_allclose(A.position,a.state(1.)[:3])
    np.testing.assert_allclose(A.incoming,a.state(1.)[3:])
    assert np.linalg.norm(A.normal-B.normal)>.001
    for aim in (A,B):
        ball=Air(1.,aim.position,aim.outgoing)
        np.testing.assert_allclose(ball.state(1.92)[:3],goal['point'],atol=3.e-5)


def test_no_change_to_non_striking_limbs_or_before_the_window():
    from supermimic.badminton.g1_aim import basis
    for hand in ('left','right'):
        a=basis(hand,np.arange(13)*.01,np.ones(29))
        assert a.shape==(14,12,29)
        j=15 if hand=='left' else 22
        assert not np.any(a[:,:,:j])
        assert not np.any(a[:,:,j+7:])
        assert np.linalg.matrix_rank(a.reshape(14,-1))==14
        assert np.max(abs(a))<=1.


def test_damped_correction_for_rank_deficient_face_error():
    from supermimic.badminton.g1_aim import correction
    rng=np.random.default_rng(10)
    A=rng.normal(size=(7,14))
    A[4]=-A[3]
    e=A@rng.normal(size=14)
    u=correction(A,e,0.0001,20.)
    assert np.linalg.norm(e+A@u)<.001
    assert np.linalg.norm(correction(A,e,.01,.16))<=.160000001

def test_retargeting_updates_impulses_each_side_without_changing_timing_or_inputs():
    from supermimic.badminton.g1_goals import goals
    from supermimic.badminton.video_pair import Air
    hits=[dict(time=.1,side=1,point=[3.,0.,1.14]),
          dict(time=1.,side=0,point=[-2.8,-.2,1.05]),
          dict(time=2.2,side=1,point=[4.3,1.3,1.5],outgoing=[-15.,2.,5.])]
    new=goals(hits,{2:[-2.95,.12,1.2]})
    assert hits[1]['point']==[-2.8,-.2,1.05]
    assert new[1]['time']==1. and new[1]['side']==0
    for a,b in zip(new,new[1:]):
        state=Air(a['time'],a['point'],a['outgoing']).state(b['time'])
        np.testing.assert_allclose(state[:3],b['point'],atol=1.e-5)
        np.testing.assert_allclose(state[3:],b['incoming'],atol=1.e-5)
        dv=np.subtract(b['outgoing'],b['incoming'])
        np.testing.assert_allclose(dv/np.linalg.norm(dv),b['normal'])

def test_final_speed_trim_provides_a_separate_short_angular_impulse():
    from supermimic.badminton.g1_aim import final_modes
    for j,hand in [(15,'left'),(22,'right')]:
        modes=final_modes(hand,10,np.ones(29))
        assert not modes[:,:-4].any()
        np.testing.assert_array_equal(modes[:,:,:j],0.)
        np.testing.assert_array_equal(modes[:,:,j+7:],0.)
        assert np.linalg.matrix_rank(modes[:,-1,j:j+7])==7
        assert np.linalg.matrix_rank(modes[:,:,j:j+7].reshape(len(modes),-1))>=14

def test_ellipse_cost_allows_off_axis_hits_but_preserves_contact_depth():
    from supermimic.badminton.g1_aim import string_residual
    from supermimic.badminton.video_pair import RADIUS
    rot=np.eye(3)
    v=np.array([.72*RADIUS[0],0.,.0000003])
    assert np.linalg.norm(string_residual(v,rot,1.,.78))<1.e-10
    # Rotate the two different ellipse radii.
    R=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    assert np.linalg.norm(string_residual(v,R,1.,.78))>.5
    w=v.copy()
    w[2]=.0012003
    np.testing.assert_allclose(string_residual(w,rot,1.,.78),[0.,0.,1.])
    w[2]=-.0012003
    np.testing.assert_allclose(string_residual(w,rot,-1.,.78),[0.,0.,-1.])
    assert np.linalg.norm(string_residual(v,rot,1.,0.))>.2

def test_retry_does_not_accumulate_commands_or_advance_the_plant():
    from supermimic.badminton.g1_aim import Arm
    from types import SimpleNamespace
    arm=Arm.__new__(Arm)
    arm.player=p=SimpleNamespace(u=np.ones((10,29)),step=3)
    base=p.u.copy()
    seen=[]
    def solve(begin,end,aim,loops,trim,variant=0):
        np.testing.assert_array_equal(p.u,base)
        seen.append(variant)
        p.u[begin:end,15:22]=32+variant
        return dict(cost=[9.,[.52,.08,.20][variant]],sec=.1)
    arm.solve=solve
    r=arm.select(3,8,None,4,1,retries=2)
    assert seen==[0,1,2] and r['selected']==1 and r['cost'][-1]==.08
    assert p.step==3
    base[3:8,15:22]=33
    np.testing.assert_array_equal(p.u,base)


def test_delayed_swing_and_extended_modes_are_causal():
    from supermimic.badminton.g1_aim import swing_modes
    for hand,j in [('left',15),('right',22)]:
        for variant in (1,2,3):
            w=swing_modes(hand,np.arange(15),np.ones(29),variant)
            assert w.shape[1:]==(14,29)
            assert not w[:,:,:j].any() and not w[:,:,j+7:].any()
            if variant==1:
                assert not w[:,:2].any()
            if variant==3:
                assert w.shape[0]>=28


def test_joint_penalty_detects_intermediate_peak_even_when_endpoint_is_legal():
    from supermimic.badminton.g1_aim import range_residual
    import numpy as np
    limits=np.array([[-.8,.5],[-.6,.9]])
    paths=np.zeros((3,6,2))
    paths[0,2]=[.54,-.615]
    paths[1,4]=[.49,0.]
    penalty=range_residual(paths,limits,.02)
    assert penalty.shape==(3,2)
    assert penalty[0,0]>penalty[1,0]>0.
    assert penalty[0,1]<0. and penalty[1,1]==0.
    assert not np.any(penalty[-1])

def test_fast_arm_polish_checks_actual_residual_and_resamples_after_non_linearity():
    from supermimic.badminton.g1_aim import iterate
    counts=[]
    def trial(x):
        counts.append(len(x))
        return np.column_stack([x[:,0]+.2*np.sin(5.*x[:,1])-.36,
                                x[:,1]+x[:,0]**2-.42])
    p,c,e=iterate(trial,14,8,6,fast=True)
    np.testing.assert_allclose(e,trial(p[None])[0])
    assert c[-1]<.003 and np.isclose(c[-1],np.linalg.norm(trial(p[None])[0]))
    assert (np.diff(c)<=0).all()
    probes=sum(counts)
    counts.clear()
    _,c,_=iterate(trial,14,8,6,fast=False)
    assert c[-1]<.00046 and probes<sum(counts)


def test_trim_modes_are_used_only_when_the_smooth_swing_is_insufficient():
    from supermimic.badminton.g1_aim import iterate
    def trial(x):
        if x.shape[1]==14:
            return (x[:,0]-1.17)[:,None]
        return (x[:,0]+2.*x[:,14]-1.17)[:,None]
    for fast in (True,False):
        p,c,_=iterate(trial,14,4,4,fast=fast)
        assert p.shape==(28,) and c[-1]<.003
        assert np.linalg.norm(p)<=1.42+1.e-9

def test_bounded_step_turns_at_boundary_instead_of_rescaling_each_component():
    from supermimic.badminton.g1_aim import bounded_step
    # A redundant wrist mode should be released when another joint is needed.
    p=np.array([0.,.98])
    A=np.array([[5.,0.]])
    e=np.array([-4.5])
    plain=np.array([.9,.98])
    plain/=np.linalg.norm(plain)
    dx=bounded_step(A,e,p,.003,2.,1.)
    assert np.linalg.norm(p+dx)<=1.+1.e-10
    # At the boundary the gradient with damping is normal to the sphere.
    g=A.T@(e+A@dx)+.003*dx
    assert g@(p+dx)<0.
    np.testing.assert_allclose(g,(g@(p+dx))*(p+dx),atol=1.e-7)
    assert abs((e+A@dx)[0])<abs((e+A@(plain-p))[0])
    small=bounded_step(A,e,p,.003,.15,1.)
    assert np.linalg.norm(small)<=.15+1.e-10
    assert np.linalg.norm(p+small)<=1.+1.e-10


def test_bounded_step_interior_and_unsatisfiable_residual():
    from supermimic.badminton.g1_aim import bounded_step,correction
    rng=np.random.default_rng(1547)
    A=rng.normal(size=(7,14))
    e=rng.normal(size=7)
    p=np.zeros(14)
    np.testing.assert_allclose(bounded_step(A,e,p,.2,.35,4.),correction(A,e,.2,.35))
    for r in (.14,.46,1.):
        p=rng.normal(size=14)
        p=p/np.linalg.norm(p)*r
        dx=bounded_step(A,e,p,.014,.74,r)
        assert np.linalg.norm(dx)<=.74+1.e-10
        assert np.linalg.norm(p+dx)<=r+1.e-10
        assert np.linalg.norm(e+A@dx)<np.linalg.norm(e)


def test_wider_polish_retains_real_plant_error_and_limits():
    from supermimic.badminton.g1_aim import iterate
    def test_plant(x):
        return np.stack((x[:,0]-1.65,x[:,1]+.1),1)
    p,h,e=iterate(test_plant,14,6,5,fast=True,reach=1.83)
    assert p.shape==(28,) and np.linalg.norm(p)<=1.83
    np.testing.assert_allclose(e,test_plant(p[None])[0])
    assert np.all(np.diff(h)<=0.) and h[-1]<.003

def test_multirate_derivatives_never_decide_whether_a_candidate_is_accepted():
    from supermimic.badminton.g1_aim import iterate
    exact,coarse=[],[]
    def real(x):
        exact.append(len(x))
        return np.stack([x[:,0]-.25,x[:,1]+.09],1)
    def reverse(p,h):
        coarse.append(h)
        return -np.eye(2,len(p))
    x,history,e=iterate(real,14,9,1,fast=True,jacobian=reverse)
    assert coarse and len(exact)>1
    np.testing.assert_array_equal(e,real(x[None])[0])
    assert np.linalg.norm(e)<.003 and np.all(np.diff(history)<=0.)


def test_multirate_resamples_time_locally_and_transfers_only_differences():
    from supermimic.badminton.g1_aim import reduced_clock,anchor
    steps=np.array([20,19,20,21,20,22,18,20])
    ticks=reduced_clock(steps,4)
    assert np.max(abs(ticks.cumsum()*4-steps.cumsum()))<=2
    assert (ticks>0).all() and ticks.sum()==40
    x=np.zeros((9,71))
    x[:,3]=1.
    x[:,2]=.8
    coarse=np.repeat(x[None],4,axis=0)
    coarse[:,:,2]=.74
    coarse[:,:,8]=.22
    coarse[1:,:,8]+=.000001
    coarse[2:,:,4]=.00002
    corrected=anchor(x,coarse)
    assert corrected.shape==(3,9,71)
    np.testing.assert_allclose(corrected[:,:,2],.8)
    np.testing.assert_allclose(corrected[:,:,8],.000001,atol=1.e-11)
    np.testing.assert_allclose(np.linalg.norm(corrected[:,:,3:7],axis=-1),1.)
    assert np.all(x[:,8]==0.) and np.all(coarse[:,:,2]==.74)


def test_kinetic_chain_adds_braking_and_preload_without_overwriting_legs():
    from supermimic.badminton.g1_aim import chain_modes,basis,final_modes
    t=np.arange(18)*20
    for hand,j in [('left',15),('right',22)]:
        span=np.linspace(.35,1.5,29)
        extra=chain_modes(hand,t,span)
        assert extra.shape==(10,17,29)
        forbidden=np.setdiff1d(np.arange(29),np.r_[12:15,j:j+7])
        assert np.all(extra[:,:,forbidden]==0.)
        assert np.all(np.abs(extra[:,:,:15])<=.285*span[:15])
        np.testing.assert_allclose(extra.sum(1),0.,atol=1.e-12)
        modes=np.concatenate([basis(hand,t,span),final_modes(hand,17,span),extra])
        assert np.linalg.matrix_rank(modes.reshape(len(modes),-1))==38


def test_kinetic_chain_corrections_remain_inside_swing_budget():
    from supermimic.badminton.g1_aim import iterate
    seen=set()
    def evaluate(p):
        seen.add(p.shape[1])
        return (p[:,-1:] if p.shape[1]>14 else np.zeros((len(p),1)))-3.
    x,cost,e=iterate(evaluate,14,2,7,True,1.5,polish=24)
    assert seen=={14,38} and cost[-1]<1.501
    assert np.linalg.norm(x)<=1.500001


def test_prepare_stroke_detects_wrist_drift_only_on_the_striking_side():
    from supermimic.badminton.g1_aim import guard_error
    dx=np.zeros(70)
    # Error coordinates are the six floating DOFs followed by 29 joint DOFs.
    dx[21]=.16
    assert guard_error(dx,'left')>.004
    assert guard_error(dx,'right')==0.
    dx[:]=0.
    dx[35+34]=2.
    assert guard_error(dx,'right')>.004
    assert guard_error(dx,'left')==0.
    dx[:]=0.
    dx[18]=.09
    assert guard_error(dx,'left')>.004 and guard_error(dx,'right')>.004


def test_approach_window_excludes_current_hit_and_blocks_double_swings():
    from supermimic.badminton.g1_aim import guard_index
    hits=np.zeros((130,8))
    hits[[32,75],0]=[-1,1]
    assert guard_index(hits,0,30) is None
    assert guard_index(hits,1,31)==32
    assert guard_index(hits,32,35) is None
    assert guard_index(hits,32,50)==75
    assert guard_index(hits,75,300) is None


def test_joint_braking_uses_only_current_and_reserved_positions():
    from supermimic.badminton.g1_aim import brake_risk
    q=np.zeros(71)
    x=np.zeros((13,71))
    bounds=np.array([[-1.,1.]]*29)
    assert brake_risk(q,x,bounds)==0.
    x[-1,7]=1.067
    np.testing.assert_allclose(brake_risk(q,x,bounds),.067)
    assert brake_risk(q,x[:-1],bounds)==0.
    q[35]=-.91
    q[-1]=-10.
    assert brake_risk(q,x[:-1],bounds)>.024
    q[-1]=+10.
    assert brake_risk(q,x[:-1],bounds)==0.
    assert x[-1,7]==1.067 and q[35]==-.91

def test_swing_preview_does_not_move_the_impact_or_rewrite_the_next_stroke():
    from supermimic.badminton.g1_aim import follow_ticks
    hits=np.zeros((21,8))
    hits[[5,11],0]=[-1,1]
    assert follow_ticks(hits,5,3)==3
    assert follow_ticks(hits,5,8)==5
    assert follow_ticks(hits,19,3)==1
    assert follow_ticks(hits,20,3)==0
    assert follow_ticks(hits,5,0)==0
    with np.testing.assert_raises(ValueError):
        follow_ticks(hits,5,-1)

def test_swing_braking_prices_outward_elbow_momentum_without_state_clipping():
    import pytest
    from supermimic.badminton.g1_aim import braking_residual
    raw=np.zeros((3,7))
    raw[:,3]=[1.60,1.60,-.91]
    speed=np.zeros_like(raw)
    speed[:,3]=[61.,-61.,-41.]
    limits=np.tile([-2.,2.],(7,1))
    limits[3]=[-1.0472,2.0944]
    original=raw.copy()
    err=braking_residual(raw,speed,limits,.015,.014)
    assert err[0,3]>8 and err[1,3]==0. and err[2,3]<-3
    assert not err[:,:3].any()
    np.testing.assert_array_equal(raw,original)
    assert not braking_residual(raw,np.zeros_like(raw),limits,.015,.014).any()
    with pytest.raises(ValueError):
        braking_residual(raw,speed,limits,.015,-.014)

def test_brake_trigger_uses_stopping_position_not_speed_alone():
    from supermimic.badminton.g1_aim import stop_excess
    bounds=np.tile([-2.,2.],(7,1))
    q=np.zeros(7)
    v=np.zeros(7)
    q[2]=1.6
    v[2]=-61.
    assert stop_excess(q,v,bounds,.012)==0.
    v[2]=61.
    assert np.isclose(stop_excess(q,v,bounds,.012),.332)
    assert np.isclose(stop_excess(-q,-v,bounds,.012),.332)
    v[2]=26.
    assert stop_excess(q,v,bounds,.012)==0.


def test_warm_start_uses_extra_degrees_of_freedom_and_retains_first_solution():
    from supermimic.badminton.g1_aim import iterate
    initial=np.array([.1,.2,0.,0.])
    saved=initial.copy()
    def goal(x):
        return np.column_stack([x[:,0]+x[:,1]-.3,x[:,2]+x[:,3]-.5])
    p,cost,e=iterate(goal,2,0,6,True,2.07,polish=2,initial=initial)
    assert np.array_equal(initial,saved)
    assert np.isclose(cost[0],.5)
    assert np.allclose(p[:2],saved[:2]) and np.linalg.norm(e)<.0024
    assert np.isclose(p[2]+p[3],.5,atol=.003)


def test_follow_risk_finds_fast_extremum_between_two_in_range_ticks():
    from supermimic.badminton.g1_aim import follow_risk
    # The racket drive reverses between updates. Its quarter-tick maximum
    # is closer to the upper stop than any servo sample or midpoint.
    t=np.arange(3)*.01
    q0=1.022-3900.*(t-.0025)**2
    q=np.array([q0,-q0,np.zeros_like(q0)]).T[None]
    v=np.array([-7800.*(t-.0025),7800.*(t-.0025),np.zeros(3)]).T[None]
    limits=np.tile([-1.,1.],(3,1))
    assert np.max(abs(q))<1.
    risk=follow_risk(q,v,limits,np.diff(t))
    np.testing.assert_allclose(risk,[[.022,-.022,0.]],atol=1e-8)
    np.testing.assert_array_equal(q[0,:,0],q0)


def test_follow_risk_tolerates_linear_limits_and_irregular_control_steps():
    from supermimic.badminton.g1_aim import follow_risk
    import pytest
    q=np.array([[[.5],[.7],[1.1]], [[.2],[.2],[.2]]])
    v=np.array([[[20.],[20.],[20.]], [[0.],[0.],[0.]]])
    lim=np.array([[-1.,1.]])
    np.testing.assert_allclose(follow_risk(q,v,lim,[.01,.02]),[[.1],[0.]],atol=1e-8)
    np.testing.assert_allclose(follow_risk(q,v,lim,[.01,.02],.03),[[.13],[0.]],atol=1e-8)
    with pytest.raises(ValueError):
        follow_risk(q,v,lim,[.01,0.])
    with pytest.raises(ValueError):
        follow_risk(q,v,lim,[.01])


def test_follow_limits_may_not_buy_margin_by_breaking_contact():
    from supermimic.badminton.g1_aim import accept_follow
    perfect=np.zeros(7)
    good=perfect+.003
    assert accept_follow(.077,.015,perfect,good)
    assert not accept_follow(.077,.015,good,perfect+.12)
    assert not accept_follow(.077,.078,perfect,perfect)
    assert not accept_follow(.077,np.nan,perfect,perfect)
    assert not accept_follow(.077,.015,perfect,good*np.nan)


def test_rejected_trials_share_only_identical_central_differences():
    from supermimic.badminton.g1_aim import iterate
    import numpy as np
    probes=[]
    def evaluate(p):
        if len(p)==6:
            probes.append(p.copy())
        return np.ones((len(p),4))
    x,h,e=iterate(evaluate,3,9,0,fast=True)
    np.testing.assert_array_equal(x,0.)
    assert len(h)==10 and h==[2.]*10
    # At the unchanged initial position, the last central step (.000006)
    # only needs to be propagated once, even after several rejections.
    assert len(probes)==3
    np.testing.assert_allclose([v[0,0] for v in probes],[.00009,.000025,.000006])

def test_adaptive_tangent_recovers_from_bad_coarse_direction_with_full_clock_probes():
    from supermimic.badminton.g1_aim import iterate
    sizes=[]
    def evaluate(x):
        sizes.append(len(x))
        return np.stack((x[:,0]-.15,x[:,1]+.23),axis=1)
    def reverse(x,h):
        return -np.eye(2,len(x))
    v,loss,res=iterate(evaluate,13,9,3,True,jacobian=reverse,adaptive=True)
    assert 13 in sizes and 26 not in sizes and np.all(np.diff(loss)<=0.)
    np.testing.assert_array_equal(evaluate(v[None])[0],res)
    assert loss[-1]<.0024


def test_adaptive_tangent_does_not_skip_refinement_after_a_flat_first_stage():
    from supermimic.badminton.g1_aim import iterate
    calls=[]
    def evaluate(x):
        calls.append(len(x))
        r=x[:,-1] if x.shape[1]>14 else np.zeros(len(x))
        return r[:,None]+.15
    v,loss,res=iterate(evaluate,14,9,6,True,adaptive=True)
    assert 28 in calls and loss[-1]<.0024 and len(loss)<15
    np.testing.assert_array_equal(evaluate(v[None])[0],res)
    np.testing.assert_allclose(v[:-1],0.,atol=1.e-9)


def test_longer_overhead_preparation_waits_for_real_incoming_flight():
    from supermimic.badminton.g1_aim import lead_time
    import pytest
    events=[dict(category='High Clear',time=1.),dict(category='Smash(Full-length)',time=1.65),
            dict(category='Short Smash',time=2.),dict(category='Smash(Full-length)',time=2.2)]
    assert lead_time(events,1,.14,0.)==.14
    assert lead_time(events,1,.14,.21)==.21
    assert lead_time(events,2,.14,.21)==.14
    assert lead_time(events,3,.14,.29)==pytest.approx(.18)
    assert lead_time(events,1,.14,.12)==.14
    for x in [float('nan'),-.1,.7]:
        with pytest.raises(ValueError):
            lead_time(events,1,.14,x)


def test_power_windup_is_continuous_and_capped_on_fast_reference_shots():
    from supermimic.badminton.g1_aim import lead_time
    import pytest
    hits=[dict(category='Short Smash',time=i+1.,outgoing=[speed,0.,0.])
          for i,speed in enumerate((29.,45.,55.,65.,80.))]
    np.testing.assert_allclose([lead_time(hits,i,.14,0.,.056) for i in range(5)],
                               [.14,.14,.168,.196,.196])
    hits[3]['time']=3.16
    assert lead_time(hits,3,.14,0.,.056)==pytest.approx(.14)
    with pytest.raises(ValueError):
        lead_time(hits,0,.14,0.,-.1)


def test_net_buffer_estimates_clearance_from_the_actual_racket_response_only():
    from supermimic.badminton.g1_aim import Aim, NetGuard
    from supermimic.badminton.video_pair import Air
    import pytest
    pos=np.array([5.1798895,-1.2679298,2.3245749])
    outgoing=np.array([-54.4637248,21.6487464,-6.9686420])
    incoming=np.array([3.148,.257,-4.441])
    n=outgoing-incoming
    n/=np.linalg.norm(n)
    goal=Aim(pos,incoming,outgoing,n)
    assert NetGuard.prepare(goal,0.) is None
    guard=NetGuard.prepare(goal,.025)
    assert 0.<guard.clearance<.008
    step=np.array([.01,.005,.09])
    trial=Air(0.,pos,outgoing+step)
    x,y,z=trial.state(trial.net())[:3]
    assert guard.height(outgoing+step)==pytest.approx(z-1.537-.026*(y/3.05)**2,abs=1.e-4)
    assert guard.penalty(outgoing-step)>guard.penalty(outgoing)>0.
    assert guard.penalty(outgoing+step*9)==0.
    np.testing.assert_array_equal(goal.outgoing,[-54.4637248,21.6487464,-6.9686420])
    assert NetGuard.prepare(Aim(pos,incoming,outgoing+[0.,0.,8.],n),.025) is None
    with pytest.raises(ValueError):
        NetGuard.prepare(goal,-.02)


def test_floor_warning_uses_current_measurement_and_only_uncommitted_future():
    from supermimic.badminton.g1_aim import ground_warning
    x=np.zeros(71)
    X=np.zeros((21,71))
    X[3,0]=X[4,0]=X[11,0]=1.
    def probe(segment):
        assert segment.ndim==2 and segment.shape[1]==71
        return segment[:,0]**2
    assert not ground_warning(probe,x,X,4,6)
    assert ground_warning(probe,x,X,4,7)
    x[0]=1.
    assert ground_warning(probe,x,X,19,9)
    assert not ground_warning(None,x,X,19,9)
    assert X[19,0]==0.


def test_drive_windup_only_for_long_incoming_flights():
    from supermimic.badminton.g1_aim import lead_time
    import pytest
    events = [dict(category='High Clear', time=1.),
              dict(category='Drive', time=2.39),
              dict(category='Drive', time=3.25),
              dict(category='Short Smash', time=5.)]
    assert lead_time(events, 1, .14, 0.) == .14
    assert lead_time(events, 1, .14, 0., drive=.24) == .24
    assert lead_time(events, 2, .14, 0., drive=.24) == .14
    assert lead_time(events, 3, .14, 0., drive=.24) == .14
    for invalid in (-.001, .37, float('nan')):
        with pytest.raises(ValueError):
            lead_time(events, 1, .14, 0., drive=invalid)

def test_low_lift_preparation_waits_for_opponents_actual_stroke():
    import pytest
    from supermimic.badminton.g1_aim import lead_time
    def shot(t,kind,height):
        return dict(time=t,category=kind,point=[1.,.4,height])
    events=[shot(.16,'Short Serve',.92),shot(.91,'Lift Return of Serve',.63),
            shot(1.09,'Lift',.88),shot(2.,'Net Shot',.69),shot(3.,'Lift',1.46)]
    actual=[lead_time(events,i,.14,0.,lift=.23) for i in range(len(events))]
    assert actual==pytest.approx([.14,.23,.16,.14,.14])
    with pytest.raises(ValueError):
        lead_time(events,1,.14,0.,lift=.5)
