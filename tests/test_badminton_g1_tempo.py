import numpy as np
import pytest


def test_interception_clock_preserves_the_contact_and_standing_boundary():
    from supermimic.badminton.g1_tempo import clock
    ix=clock(141,160,117,129)
    assert len(ix)==247
    np.testing.assert_allclose(ix[117-10:117+11],np.arange(141-10,141+11))
    np.testing.assert_allclose(ix[:4],np.arange(4))
    np.testing.assert_allclose(ix[-7:],np.arange(301-6,302))
    assert np.min(np.diff(ix))>0.
    with pytest.raises(ValueError):
        clock(141,160,11,75)


def test_transfer_adjusts_only_the_reference_and_keeps_the_same_impact():
    from supermimic.badminton.g1_tempo import reshape
    import mujoco
    from supermimic.badminton.mimic_motor import build
    m,d,_=build('left')
    q=np.tile(m.qpos0,(221,1))
    q[:,0]=-3.65
    q[100,0]=-2.41
    original=q.copy()
    hits=np.zeros((len(q),8))
    hits[100,0]=1.
    data=dict(q=q,desired=q.copy(),on=np.full((len(q),2),164.),
              load=np.zeros((len(q),2,4,3)),hits=hits)
    target,init=reshape(m,data,95,74,finish=[-2.20,.14])
    assert np.flatnonzero(target.hits[:,0]).tolist()==[95]
    np.testing.assert_array_equal(q,original)
    np.testing.assert_allclose(init['q'][95],q[100])
    np.testing.assert_allclose(target.q[:3],q[:3])
    np.testing.assert_allclose(init['q'][-1],target.q[-1])
    np.testing.assert_allclose(target.q[-7:,:2],np.tile([-2.20,.14],(7,1)))
    np.testing.assert_allclose(target.v[-1],0.)
    np.testing.assert_allclose(np.linalg.norm(target.q[:,3:7],axis=1),1.)
    assert init['load'].shape==(170,2,4,3)
    assert np.all(target.t==np.arange(170)*.01)
    np.testing.assert_allclose(target.q[95],q[100])


def test_stance_filter_does_not_offer_an_unreachable_contact():
    from supermimic.badminton.g1_exchange import contact_grid,requests
    c=np.array([[-2.,0.,1.],[-2.,0.,1.]])
    y=[-2.,0.,1.,-3.,0.,-4.]
    hits=contact_grid(0.,y,c,[0.,0.],0,available=[False,True])
    assert [row[2] for row in hits]==[1]
    assert requests(0.,[.38,.38],c,'Lift',1.3,.47,available=[True,False])==[(0,1.3)]


def test_net_exchange_only_accelerates_after_both_moved_to_the_front():
    from supermimic.badminton.g1_exchange import front_options
    opts=[(0,1.35),(1,1.35)]
    q=np.array([[1.58,.76,1.2],[1.71,.84,1.2]])
    common=(opts,q,[.31,.80],[.52,1.52])
    front=front_options(*common,[1.58,.74,1.2],0.,.594)
    assert front==[(0,.594),(1,.88)]
    late=front_options(*common,[1.58,.74,1.2],.33,.594)
    assert late[0][1]>.66 and late[1][1]>1.16
    assert front_options(*common,[3.1,.1,1.2],0.,.594)==opts
    assert front_options(*common,[1.58,.1,1.2],0.,0.)==opts

def test_offset_uses_offline_target_only_preserving_swing_and_stance():
    from supermimic.badminton.g1_tempo import reshape
    from supermimic.badminton.mimic_motor import build
    m,_,_=build('left')
    q=np.tile(m.qpos0,(230,1))
    q[:,0]=-3.65
    q[:,1]=np.cos(np.arange(230)/28.)
    saved=q.copy()
    hits=np.zeros((len(q),8))
    hits[109,:4]=[1.,-3.,.8,1.]
    data=dict(q=q,desired=q.copy(),on=np.full((len(q),2),164.),
              load=np.zeros((len(q),2,4,3)),hits=hits)
    target,init=reshape(m,data,109,120,offset=[-.27,.36])
    np.testing.assert_array_equal(q,saved)
    np.testing.assert_allclose(target.hits[109,:4],[1.,-3.27,1.16,1.])
    np.testing.assert_allclose(target.q[99:120,:2],saved[99:120,:2]+[-.27,.36])
    np.testing.assert_array_equal(init['q'][:4],saved[:4])
    np.testing.assert_allclose(init['q'][-8:],saved[-8:])
    assert np.max(abs(np.diff(target.q[:,0])))<.008
    np.testing.assert_allclose(target.q[:,2:],saved[:,2:])
    with pytest.raises(ValueError):
        reshape(m,data,109,120,offset=[0.,np.inf])


def test_refinement_returns_to_stance_after_follow_through_with_no_jump_in_quaternion():
    from supermimic.badminton.g1_tempo import terminal_target
    q=np.zeros((110,71))
    q[:,0]=-2.49
    q[:,3]=-1.
    q[:,36]=.16
    u=np.full((109,29),.21)
    stop=np.zeros(71)
    stop[0]=-2.15
    stop[3]=1.
    before=q.copy()
    x,cmd=terminal_target(q,u,58,stop,np.zeros(29),40)
    np.testing.assert_array_equal(q,before)
    np.testing.assert_allclose(x[:70],q[:70])
    np.testing.assert_allclose(cmd[:69],u[:69])
    np.testing.assert_allclose(x[-5:,0],-2.15)
    np.testing.assert_allclose(x[-5:,36:],0.)
    np.testing.assert_allclose(cmd[-5:],0.)
    np.testing.assert_allclose(x[:,3],-1.)
    with pytest.raises(ValueError):
        terminal_target(q,u,105,stop,np.zeros(29),4)


def test_runup_extends_steps_but_preserves_takeoff_forces_and_airborne_poses():
    from supermimic.badminton.g1_tempo import reshape
    from supermimic.badminton.mimic_motor import build
    m,_,_=build('right')
    q=np.tile(m.qpos0,(272,1))
    q[:,0]=3.66+np.clip((np.arange(len(q))-5.)/92.,0.,1.)
    q[93:172,2]+=.42
    q[:,8]+=np.sin(np.arange(len(q))*.08)
    hits=np.zeros((len(q),8))
    hits[122,0]=1.
    on=np.full((len(q),2),164.)
    on[85:93]=605.
    on[93:152]=0.
    force=np.zeros((len(q),2,4,3))
    force[:,:,:,2]=on[:,:,None]/4
    data=dict(q=q,desired=q.copy(),on=on,load=force,hits=hits)
    tar,init=reshape(m,data,166,149,start=[2.2,-.31],offset=[.07,.02],takeoff=56)
    np.testing.assert_allclose(tar.on[110:167],on[66:123],atol=1.e-12)
    np.testing.assert_allclose(init['load'][110:167],force[66:123],atol=1.e-12)
    np.testing.assert_allclose(tar.q[110:167,:2],q[66:123,:2]+[.07,.02])
    np.testing.assert_allclose(tar.q[110:167,2:],q[66:123,2:])
    np.testing.assert_allclose(tar.q[:4,:2],np.tile([2.2,-.31],(4,1)))
    assert np.ptp(tar.q[13:50,8])>.4
    with pytest.raises(ValueError):
        reshape(m,data,166,149,start=[2.2,-.31],takeoff=142)

def test_reflection_exchanges_feet_and_sides_in_the_inverse_problem():
    from supermimic.badminton.g1_tempo import reflect_archive
    from supermimic.badminton.mimic_motor import build
    import mujoco
    rng=np.random.default_rng(82)
    q=rng.normal(0.,.3,(4,36))
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    data=dict(q=q,desired=q.copy(),load=rng.normal(size=(4,2,4,3)),
              on=rng.uniform(size=(4,2)),hits=np.zeros((4,8)))
    data['hits'][2]=[1.,-4.,.4,1.8,1.,0.,0.,7.]
    reflected=reflect_archive(data)
    np.testing.assert_allclose(reflected['load'][:,0,1],data['load'][:,1,0]*[-1.,1.,1.])
    np.testing.assert_allclose(reflected['hits'][2,1:],[4.,.4,1.8,-1.,0.,0.,7.])
    for k,value in reflect_archive(reflected).items():
        np.testing.assert_allclose(value,data[k])
    m,d,_=build('left')
    n,e,_=build('right')
    for x,y in zip(q,reflected['q'],strict=True):
        d.qpos[:]=x
        e.qpos[:]=y
        mujoco.mj_fwdPosition(m,d)
        mujoco.mj_fwdPosition(n,e)
        np.testing.assert_allclose(e.xpos[13],d.xpos[7]*[-1.,1.,1.],atol=2.e-5)
        np.testing.assert_allclose(e.site('near/sweet_spot').xpos,
                                   d.site('near/sweet_spot').xpos*[-1.,1.,1.],atol=2.e-5)


def test_net_contact_height_preserves_the_ground_and_arm_rate_priors():
    from supermimic.badminton.g1_tempo import reshape
    from supermimic.badminton.mimic_motor import build
    m,_,_=build('left')
    q=np.tile(m.qpos0,(140,1))
    hits=np.zeros((len(q),8))
    hits[66]=[1.,-1.48,.54,1.06,1.,0.,0.,4.]
    data=dict(q=q,desired=q.copy(),on=np.ones((len(q),2))*164.,
              load=np.zeros((len(q),2,4,3)),hits=hits)
    baseline,seed=reshape(m,data,66,73,offset=[.41,-.24])
    result,new=reshape(m,data,66,73,offset=[.41,-.24],height=.22,stride=1.6)
    assert result.stride==1.6
    np.testing.assert_allclose(result.hits[66], [1.,-1.07,.3,1.28,1.,0.,0.,4.])
    np.testing.assert_allclose(result.q,baseline.q)
    np.testing.assert_array_equal(result.on,baseline.on)
    np.testing.assert_array_equal(result.v,baseline.v)
    np.testing.assert_array_equal(new['q'],seed['q'])
    with pytest.raises(ValueError):
        reshape(m,data,66,73,height=np.inf)
    with pytest.raises(ValueError):
        reshape(m,data,66,73,height=-3.)
    with pytest.raises(ValueError):
        reshape(m,data,66,73,stride=-.1)

def test_recovery_retiming_leaves_the_jump_and_touchdown_intact():
    from supermimic.badminton.g1_tempo import clock
    original=clock(146,149,146,149)
    compressed=clock(146,149,146,114,landing=36)
    np.testing.assert_allclose(compressed[:146+37],original[:146+37])
    np.testing.assert_allclose(np.diff(compressed[-9:]),1.)
    assert compressed[-1]==pytest.approx(original[-1])
    assert len(compressed)==261 and np.min(np.diff(compressed))>=1.-1.e-10
    assert np.max(np.diff(compressed))<1.65
    for v in [37.2,5,114,110,-3]:
        with pytest.raises(ValueError):
            clock(146,149,146,114,landing=v)

def test_same_intercept_variant_keeps_the_target_home_and_changes_the_route():
    from supermimic.badminton.g1_tempo import variation
    source=dict(hand='left',side='near',home=[-3.65,-.48],point=[-3.12,.31,.76])
    target=dict(source,home=[-2.15,.26],point=[-1.33,.68,.82])
    q=np.zeros((4,36))
    q[:,:2]=source['home']
    hits=np.zeros((4,8))
    hits[2,:4]=[1.,*source['point']]
    data=dict(q=q,desired=q.copy(),hits=hits)
    shifted,delta=variation(source,target,data,.75)
    np.testing.assert_allclose(shifted['q'][0,:2],target['home'])
    np.testing.assert_allclose(shifted['desired'][-1,:2],target['home'])
    np.testing.assert_allclose(shifted['hits'][2,1:3],[-1.62,1.05])
    np.testing.assert_allclose(shifted['hits'][0],0.)
    np.testing.assert_allclose(delta,[.2175,-.2775])
    np.testing.assert_allclose(data['q'][0,:2],source['home'])
    for other in [dict(target,hand='right'),dict(target,finish_home=[-3.5,.26])]:
        with pytest.raises(ValueError):
            variation(source,other,data,.75)

def test_warm_retime_must_preserve_parent_contact_and_stances(tmp_path):
    from supermimic.badminton.g1_tempo import check_warm
    source=tmp_path/'return_right'
    p=dict(side='far',hand='right',home=[2.15,.26],finish_home=[3.65,-.48],
           point=[4.8,.94,1.54],incoming=[3.,-.2,-5.],outgoing=[-23.,2.,9.])
    q=dict(p,parent=str(source),lead=118)
    check_warm(source,p,q)
    for change in (dict(home=[2.,.3]),dict(finish_home=[2.,.3]),
                   dict(point=[4.9,.94,1.54]),dict(parent='other_right'),dict(hand='left')):
        with pytest.raises(ValueError):
            check_warm(source,p,dict(q,**change))


def test_alternate_footwork_can_seed_from_matching_mirrored_task_only():
    from supermimic.badminton.g1_tempo import check_mirror
    base=dict(side='far',hand='right',home=[3.65,-.48],finish_home=[2.15,.26],
              point=[5.6,1.83,1.55],incoming=[2.,.3,-5.],outgoing=[-25.,-.7,21.])
    seed=dict(side='near',hand='left',home=[-3.65,-.48],finish_home=[-2.15,.26],
              point=[-5.6,1.83,1.55],incoming=[-2.,.3,-5.],outgoing=[25.,-.7,21.])
    check_mirror(base,seed)
    for change in (dict(side='far'),dict(hand='right'),dict(point=[-5.6,1.83,1.52]),
                   dict(home=[-3.65,.48]),dict(outgoing=[25.,-.71,21.])):
        with pytest.raises(ValueError):
            check_mirror(base,dict(seed,**change))


def test_replan_from_another_station_keeps_role_exit_and_intercept():
    from supermimic.badminton.g1_tempo import approach_shift
    target=dict(side='near',hand='left',home=[-2.15,.26],point=[-1.58,.76,1.20])
    donor=dict(target,home=[-3.65,-.48],point=[-1.79,.68,1.15],finish_home=target['home'])
    assert np.allclose(approach_shift(target,donor,donor['home'],.5),[.105,.04])
    assert target['point']==[-1.58,.76,1.20]
    for bad in (dict(finish_home=[-3.,.2]),dict(side='far'),dict(hand='right'),
                dict(home=[-3.65,.48]),dict(point=[-7.,.2,1.1])):
        with pytest.raises(ValueError):
            approach_shift(target,dict(donor,**bad),donor['home'],.5)

def test_approach_can_change_running_distance_while_preserving_laterality():
    from supermimic.badminton.g1_tempo import approach_shift
    task=dict(side='far',hand='right',home=[3.65,-.48],point=[5.6,1.83,1.55])
    source=dict(task,home=[2.15,.26],finish_home=task['home'],point=[4.83,.94,1.55])
    np.testing.assert_allclose(approach_shift(task,source,source['home'],.8),[.616,.712])
    with pytest.raises(ValueError):
        approach_shift(task,dict(source,point=[-4.83,.94,1.55]),source['home'],.8)


def test_continuation_retargets_the_same_instant_and_never_interpolates_physics():
    from supermimic.badminton.g1_tempo import bridge_target
    from types import SimpleNamespace
    def make(x,n):
        hits=np.zeros((50,8))
        hits[24]=np.r_[1.,x,1.,1.4,n,7.]
        q=np.zeros((50,36))
        q[:,3]=1.
        q[:,0]=x
        v=np.zeros((50,35))
        v[:,0]=x
        return SimpleNamespace(hits=hits,q=q,v=v,on=np.ones((50,2)),stride=1.)
    a,b=make(4.,[1.,0.,0.]),make(5.5,[.6,0.,.8])
    m=bridge_target(a,b,.5)
    np.testing.assert_allclose(m.q[:,0],4.75)
    np.testing.assert_allclose(m.v[:,0],4.75)
    np.testing.assert_allclose(m.q[:,2:],b.q[:,2:])
    assert m.hits[24,1]==4.75 and np.count_nonzero(m.hits[:,0])==1
    assert np.linalg.norm(m.hits[24,4:7])==pytest.approx(1.)
    assert a.q[0,0]==4. and b.q[0,0]==5.5
    assert a.hits[24,1]==4. and b.hits[24,1]==5.5
    for k in (-.2,float('nan'),1.3):
        with pytest.raises(ValueError):
            bridge_target(a,b,k)
    b.hits=np.roll(b.hits,1,axis=0)
    with pytest.raises(ValueError):
        bridge_target(a,b,.5)
