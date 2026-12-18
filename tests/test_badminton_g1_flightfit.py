import numpy as np
import pytest


def test_physics_fit_reduces_true_observation_error_and_preserves_net():
    from supermimic.badminton.g1_flightfit import Geometry,refine
    from supermimic.badminton.video_flight import court_pixel,flight,shoot
    t=np.array([.2,1.32,2.62])
    goal=np.array([[3.6,.44,1.04],[-3.,.62,1.33],[3.2,-.42,1.43]])
    cam=np.array([[65.,0.,0.,320.],[0.,-16.,-54.,200.],[0.,.01,0.,1.]])
    ix=np.repeat([0,1],20)
    dt=np.diff(t)
    ts=np.tile(np.arange(20)/20.,2)*dt[ix]
    v=shoot(np.diff(goal,axis=0),dt)
    pixels=court_pixel(cam,goal[ix]+flight(v[ix],ts)[0])
    init=goal.copy()
    init[1:,1]+=.36
    fit=Geometry(t,cam,ix,ts,pixels,init,goal,goal-[0.,.35,.45])
    before=fit.evaluate(init)[0]
    x,_=refine(fit,visual=1.,iterations=16)
    after=fit.evaluate(x)[0]
    assert np.median(np.linalg.norm(after,axis=1))<np.median(np.linalg.norm(before,axis=1))*.3
    assert not np.any(x[:,0]*goal[:,0]<=0.)
    assert np.min(fit.evaluate(x)[1][:,2])>1.55
    np.testing.assert_allclose(x[0],init[0])


def test_optimal_target_gradient_accounts_for_neighbours_and_arrival_velocity():
    from supermimic.badminton.g1_flightfit import Geometry
    t=np.array([.2,1.32,2.62,3.22])
    x=np.array([[3.6,.44,1.04],[-3.,.62,1.33],[3.2,-.42,1.43],[-3.5,.1,1.1]])
    cam=np.array([[65.,0.,0.,320.],[0.,-16.,-54.,200.],[0.,.01,0.,1.]])
    fit=Geometry(t,cam,np.array([0,1,2]),np.full(3,.18),np.full((3,2),215.),
                 x,x,x-[0.,.35,.45])
    a=fit.jacobian(x,.7)
    d=np.random.default_rng(81).normal(size=x.shape)
    d[0]=0.
    eps=1.e-5
    num=(fit.residual(x+eps*d,.7)-fit.residual(x-eps*d,.7))/(2.*eps)
    np.testing.assert_allclose(a@d[1:].ravel(),num,atol=1.e-3,rtol=.001)


def test_reject_extrapolated_samples():
    from supermimic.badminton.g1_flightfit import Geometry
    t=np.array([0.,.43])
    p=np.array([[-2.,0.,.9],[1.,0.,1.3]])
    with pytest.raises(ValueError):
        Geometry(t,np.eye(3,4),np.zeros(1,dtype=int),np.array([.44]),
                 np.zeros((1,2)),p,p,p)

def test_hardware_reach_trust_region_does_not_raise_a_hard_smash_too_much():
    from supermimic.badminton.g1_flightfit import reachable_box
    points=np.array([[3.,0.,1.],[-4.6,1.,1.86],[3.,-1.6,1.14],[-1.,-.5,.68]])
    radius=reachable_box(points,.32,.07)
    assert radius.shape==points.shape
    assert radius[1,2]==pytest.approx(.07)
    assert radius[2,2]>.07 and radius[3,2]>.07
    assert np.all(radius[:,:2]<=.32)
    with pytest.raises(ValueError):
        reachable_box(points,-.1,.08)

def test_realign_to_motor_contact_respects_sign_and_never_rewrites_serve():
    from supermimic.badminton.g1_flightfit import align_hits
    rows=[dict(time=.1,side=1,point=[3.,.1,1.1]),
          dict(time=1.,side=0,point=[-2.,-.5,1.]),
          dict(time=1.85,side=1,point=[3.,-.8,1.4],outgoing=[-16.,.15,5.])]
    samples=[(0,np.array([3.,.2,1.1])),(1,np.array([-2.,-.4,1.])),
             (2,np.array([2.95,-.8,1.4]))]
    adjusted=align_hits(rows,samples,.7)
    np.testing.assert_allclose(adjusted[0]['point'],rows[0]['point'])
    np.testing.assert_allclose(adjusted[1]['point'],[-2.,-.43,1.])
    np.testing.assert_allclose(rows[2]['point'],[3.,-.8,1.4])
    with pytest.raises(ValueError):
        align_hits(rows,samples[:2],.6)


def test_ground_fit_uses_last_arc_and_keeps_measured_impact_fixed():
    from supermimic.badminton.g1_flightfit import Geometry, refine
    from supermimic.badminton.g1_goals import goals
    from supermimic.badminton.video_pair import Air
    from supermimic.badminton.video_flight import court_pixel,flight,shoot
    t=np.array([.2,1.49,2.69])
    land=np.array([-2.53,1.68,.013,4.01])
    goal=np.array([[3.6,.44,1.04],[-3.,.62,1.33],[3.2,-.42,1.43]])
    cam=np.array([[65.,0.,0.,320.],[0.,-16.,-54.,200.],[0.,.01,0.,1.]])
    arc=np.repeat([0,1,2],13)
    dt=np.diff(np.r_[t,land[3]])
    ts=np.tile(np.arange(13)/13.,3)*dt[arc]
    vel=shoot(np.diff(np.vstack((goal,land[:3])),axis=0),dt)
    pixels=court_pixel(cam,goal[arc]+flight(vel[arc],ts)[0])
    init=goal.copy()
    init[2,1]+=.29
    fit=Geometry(t,cam,arc,ts,pixels,init,goal,goal-[0.,.45,.42],landing=land)
    jac=fit.jacobian(init,1.)
    direction=np.arange(9).reshape(3,3)*.03
    direction[0]=0.
    step=1.e-5
    delta=(fit.residual(init+direction*step,1.)-fit.residual(init-direction*step,1.))/(2.*step)
    np.testing.assert_allclose(jac@direction[1:].ravel(),delta,atol=.002,rtol=1.e-3)
    x,_=refine(fit,iterations=14)
    assert abs(x[2,1]-goal[2,1])<.035
    rows=[dict(time=ti,point=p.tolist(),outgoing=[-10.,0.,2.]) for ti,p in zip(t,init)]
    new=goals(rows,{3:x[2]},landing=land)
    air=Air(t[-1],x[-1],new[-1]['outgoing'])
    np.testing.assert_allclose(air.state(land[3])[:3],land[:3],atol=1.e-5)
    assert air.fault()[1]=='ground' and len(new)==3
    with pytest.raises(ValueError):
        goals(rows,{},landing=[2.,0.,.013,4.01])

def test_accept_a_previously_solved_high_contact_as_feasible_initial_condition():
    from supermimic.badminton.g1_flightfit import Geometry,refine,reachable_box
    t=np.array([0.,1.42,.72+1.42])
    x=np.array([[-3.,.1,1.3],[4.34,-.5,2.52],[-3.3,.2,.83]])
    cam=np.array([[65.,0.,0.,320.],[0.,-16.,-54.,200.],[0.,.01,0.,1.]])
    fit=Geometry(t,cam,np.array([0,1]),np.full(2,.16),np.full((2,2),215.),
                 x,x,x-[0.,.35,.45])
    a,_=refine(fit,reach=reachable_box(x,.22,.09),iterations=3)
    assert 2.43<=a[1,2]<=2.52+1.e-7


def test_pixel_at_refined_impact_boundary_moves_to_the_correct_flight():
    from supermimic.badminton.g1_flightfit import observation_times
    # A turn originally at 18.16 s moved to 18.212 s in the nonlinear fit.
    t=np.array([17.84,18.212,19.12])
    frames=np.array([448,455,461,480])
    labels=np.array([0,1,1,2])
    ids,arc,elapsed=observation_times(frames,labels,25.,t,19.5)
    np.testing.assert_array_equal(ids,frames)
    np.testing.assert_array_equal(arc,[0,0,1,2])
    np.testing.assert_allclose(t[arc]+elapsed,frames/25.)
    np.testing.assert_array_equal(labels,[0,1,1,2])
    with pytest.raises(ValueError):
        observation_times(frames,np.array([1,1,1,2]),25.,t,19.5)
    with pytest.raises(ValueError):
        observation_times(frames,labels,25.,t,None)

def test_own_side_block_ends_the_rally_without_a_fictitious_net_crossing():
    from supermimic.badminton.g1_goals import goals
    from supermimic.badminton.g1_flightfit import Geometry
    from supermimic.badminton.video_pair import Air
    t=np.array([.1,1.29,2.61])
    xyz=np.array([[-3.,.2,1.1],[4.,.4,1.4],[-2.,.4,1.2]])
    # Purely lateral final shot. There is no crossing time to divide by.
    end=[-2.,-.65,.013,3.95]
    rows=[dict(time=u,point=x.tolist()) for u,x in zip(t,xyz,strict=True)]
    shots=goals(rows,{},end,same_side=True)
    final=Air(t[-1],xyz[-1],shots[-1]['outgoing'])
    assert final.net() is None and final.fault()[1]=='ground'
    np.testing.assert_allclose(final.state(end[3])[:3],end[:3],atol=1.e-5)
    with pytest.raises(ValueError):
        goals(rows,{},[2.,0.,.013,4.1],same_side=True)
    with pytest.raises(ValueError):
        goals(rows,{},end)
    fit=Geometry(t,np.array([[35.,0.,0.,320.],[0.,-12.,-43.,180.],[0.,.01,0.,1.]]),
        np.array([0,1,2,2]),np.array([.1,.3,.3,.8]),np.full((4,2),230.),
        xyz,xyz,xyz-[0.,.3,.5],landing=end,same_side=True)
    with np.errstate(divide='raise',invalid='raise'):
        assert fit.evaluate(xyz)[1].shape==(2,3)
        assert np.isfinite(fit.jacobian(xyz,1.)).all()
        dx=np.random.default_rng(22).normal(size=xyz.shape)*.04
        dx[0]=0.
        numerical=(fit.residual(xyz+dx*1.e-5,.8)-fit.residual(xyz-dx*1.e-5,.8))/2.e-5
        np.testing.assert_allclose(fit.jacobian(xyz,.8)@dx[1:].ravel(),numerical,atol=.002)


def test_racket_speed_cost_can_correct_an_unreachable_seed_without_retiming():
    from supermimic.badminton.g1_flightfit import Geometry,refine
    from supermimic.badminton.video_flight import court_pixel,flight,shoot
    t=np.array([.3,1.6,1.94])
    x=np.array([[3.,0.,1.04],[-4.1,.62,2.12],[4.3,-.54,1.34]])
    cam=np.array([[65.,0.,0.,320.],[0.,-16.,-54.,200.],[0.,.01,0.,1.]])
    ix=np.repeat([0,1],10)
    dt=np.diff(t)
    ts=np.tile(np.arange(10)/10.,2)*dt[ix]
    v=shoot(np.diff(x,axis=0),dt)
    pixels=court_pixel(cam,x[ix]+flight(v[ix],ts)[0])
    args=(t,cam,ix,ts,pixels,x,x,x-[0.,.35,.45])
    old=Geometry(*args)
    speed=old.evaluate(x)[-1][-1]
    assert speed>35.
    assert old.limit[-1]>speed
    fit=Geometry(*args,speed_limit=32.)
    assert fit.limit[-1]==32.
    result,_=refine(fit,visual=.8,iterations=28)
    _,plane,_,new=fit.evaluate(result)
    assert new[-1]<33.
    assert np.all(plane[:,2]>1.55)
    np.testing.assert_allclose(fit.dt,dt)
    np.testing.assert_allclose(result[0],x[0])
    for value in (0.,-12.,np.nan,np.inf):
        with pytest.raises(ValueError):
            Geometry(*args,speed_limit=value)


def test_overhead_headroom_only_where_the_body_and_contact_estimates_agree():
    from supermimic.badminton.g1_flightfit import overhead_caps
    p=np.array([[3.,0.,1.],[-5.,.4,2.01],[4.,.2,1.91],[-5.,0.,2.1],[4.,1.,.9]])
    prior=np.array([1.15,2.16,2.1,2.16,2.06])
    centres=p.copy()
    centres[:,2]=[1.0,1.05,.77,1.18,1.05]
    measured=p.copy()
    measured[:,2]=[2.3,2.66,2.7,1.8,2.45]
    v=overhead_caps(p,prior,centres,measured,.32)
    np.testing.assert_allclose(v,[1.15,2.48,2.1,2.16,2.06])
    np.testing.assert_array_equal(overhead_caps(p,prior,centres,measured,0.),prior)
    with pytest.raises(ValueError):
        overhead_caps(p,prior,centres,measured,4.0)


def test_new_height_limit_is_not_a_grant_of_horizontal_reach():
    from supermimic.badminton.g1_flightfit import Geometry
    t=np.array([.10,1.3,1.8])
    p=np.array([[3.,0.,1.02],[-5.,.4,2.01],[3.,1.,.84]])
    body=p.copy()
    body[:,2]=[.77,1.05,.70]
    xyz=p.copy()
    xyz[1,2]=2.66
    cmd=(t,np.eye(3,4),np.array([0,1]),np.full(2,.18),np.full((2,2),215.),p,xyz,body)
    a=Geometry(*cmd)
    b=Geometry(*cmd,overhead=.32,point_weight=1.45)
    np.testing.assert_allclose(b.reach,a.reach)
    assert b.zcap[1]-a.zcap[1]>.31 and b.zcap[0]==a.zcap[0]
    assert np.linalg.norm(b.residual(p,0.))>np.linalg.norm(a.residual(p,0.))
    with pytest.raises(ValueError):
        Geometry(*cmd,point_weight=np.nan)


def test_synchronizing_a_low_net_ball_only_backs_off_the_affected_pair():
    from supermimic.badminton.g1_flightfit import align_hits
    from supermimic.badminton.video_pair import Air
    rows=[dict(time=.1,side=1,point=[3.,.1,1.1]),
          dict(time=1.40,side=0,point=[-2.,-.5,1.4]),
          dict(time=2.05,side=1,point=[2.,-.8,1.4]),
          dict(time=3.40,side=0,point=[-3.,0.,1.4],outgoing=[16.,.15,5.])]
    samples=[(0,[3.,.2,1.1]),(1,[-2.,-.4,.5]),(2,[2.,-.7,.5]),(3,[-3.,.25,1.4])]
    with pytest.raises(ValueError):
        align_hits(rows,samples,.9)
    adjustments={}
    real=align_hits(rows,samples,.9,backoff=adjustments)
    assert set(adjustments)=={2,3} and max(adjustments.values())<.9
    assert real[0]['point']==rows[0]['point']
    np.testing.assert_allclose(real[3]['point'],[-3.,.225,1.4])
    for k,goal in enumerate(real[1:]):
        src=real[k]
        sim=Air(src['time'],src['point'],src['outgoing'])
        assert sim.fault()[0]>goal['time']
        np.testing.assert_allclose(sim.state(goal['time'])[:3],goal['point'],atol=1.e-5)
    assert [h['time'] for h in rows]==[h['time'] for h in real]


def test_robot_final_flight_has_its_own_prediction_and_keeps_the_observed_landing():
    from supermimic.badminton.g1_flightfit import arm_landing
    ref=[-4.011,2.216,.013,27.622]
    pred=[*ref[:3],27.76]
    assert arm_landing(ref,{})==ref
    assert arm_landing(None,{}) is None
    assert arm_landing(ref,{'target_landing':pred})==pred
    for value in (pred[:3],[*pred[:3],27.4],[*pred[:3],28.2],[*pred[:3],np.nan],
                  [-3.1,*pred[1:]]):
        with pytest.raises(ValueError):
            arm_landing(ref,{'target_landing':value})
    assert ref[-1]==27.622


def test_robot_final_flight_length_does_not_shift_any_impact_or_ground_measurement():
    from supermimic.badminton.g1_flightfit import Geometry,refine
    t=np.array([.08,1.4])
    pts=np.array([[-2.,0.,1.02],[5.11,-1.77,2.51]])
    cam=np.array([[51.,10.,-3.,320.],[0.,-8.,-56.,215.],[0.,.038,-.009,1.]])
    floor=np.array([-4.011,2.216,.013,1.885])
    centers=pts.copy()
    centers[:,2]=[.77,1.24]
    fit=Geometry(t,cam,np.array([0,1]),np.array([.25,.1]),np.full((2,2),200.),
                 pts.copy(),pts,centers,landing=floor,overhead=.41)
    raw=fit.dt.copy()
    x,sol=refine(fit,visual=0.,iterations=45,reach=np.full_like(pts,.021),finish_slack=.24)
    assert .06<sol.finish_offset<=.24
    np.testing.assert_array_equal(fit.end,[-4.011,2.216,.013,1.885])
    np.testing.assert_array_equal(floor,fit.end)
    np.testing.assert_array_equal(fit.dt[:-1],raw[:-1])
    assert abs(fit.dt[-1]-raw[-1]-sol.finish_offset)<1.e-9
    assert fit.evaluate(x)[1][-1,2]>1.55
    with pytest.raises(ValueError):
        refine(fit,finish_slack=.35)


@pytest.mark.parametrize('slack',[0.,.08])
def test_only_selected_strikes_move_while_fitting_neighbouring_arcs(slack):
    from supermimic.badminton.g1_flightfit import Geometry,refine
    t=np.array([.2,1.32,2.62,3.75])
    pts=np.array([[3.6,.44,1.04],[-3.,.62,1.33],[3.2,-.42,1.43],[-3.4,.2,1.8]])
    cam=np.array([[65.,0.,0.,320.],[0.,-16.,-54.,200.],[0.,.01,0.,1.]])
    fit=Geometry(t,cam,np.arange(4),np.full(4,.21),np.full((4,2),192.),
                 pts.copy(),pts,pts-[0.,.35,.45],landing=np.array([2.2,.6,.013,4.91]))
    before=np.linalg.norm(fit.residual(pts,.55))
    x,sol=refine(fit,visual=.55,iterations=18,reach=np.full_like(pts,.15),
                 finish_slack=slack,adjust_shots=[4,2])
    assert np.linalg.norm(sol.fun)<before
    np.testing.assert_array_equal(x[::2],pts[::2])
    np.testing.assert_array_equal(fit.prior,pts)
    assert np.all(np.linalg.norm(x[1::2]-pts[1::2],axis=1)>.04)
    assert np.max(np.abs(x-pts))<.150001
    for bad in ([],[1],[2,2],[5],[2.5]):
        with pytest.raises(ValueError):
            refine(fit,adjust_shots=bad)
