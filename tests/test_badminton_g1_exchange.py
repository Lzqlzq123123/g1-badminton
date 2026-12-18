"""Unscripted exchanges. There must be no ball or root authority in the controller."""
import numpy as np
import mujoco
import pytest


@pytest.mark.parametrize("hand,home", [('left',(-3.6,-.4)), ('right',(3.6,-.4))])
def test_ready_pose_stands_on_its_own_under_the_29_motors(hand,home):
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_skills import equilibrium
    m,d,w=build(hand)
    q,u=equilibrium(m,w,hand,home)
    assert q.shape==(36,) and u.shape==(29,)
    np.testing.assert_allclose(q[:2],home,atol=1e-12)
    d.qpos[:]=q
    d.qvel[:]=0.
    d.ctrl[w.a]=u
    mujoco.mj_step(m,d,nstep=1000)
    assert np.max(abs(d.qpos-q))<2.e-6
    assert np.max(abs(d.qvel))<2.e-5
    assert np.min(w.loads(d))>100.
    assert np.min(w.sole_clearance(d))>-.003
    assert -np.sign(q[0])*(d.site('near/sweet_spot').xpos[0]-q[0])>.28
    assert not d.xfrc_applied.any() and not d.qfrc_applied.any()

@pytest.mark.parametrize("left", [True,False])
def test_stroke_seed_uses_the_observed_incoming_speed_and_direction(left):
    from supermimic.badminton.g1_skills import equilibrium,swing_seed
    from supermimic.badminton.video_grip import Grip
    from supermimic.badminton.motor_assay import render_pose
    from supermimic.badminton.g1_rally import reaction,required_speed,CORK
    g=Grip(left)
    h=1 if left else -1
    q,_=equilibrium(g.m,g.mot,'left' if left else 'right',[-3.65*h,-.48])
    x=render_pose(q[None])[0]
    point=np.array([-3.1*h,0.,1.3])
    incoming=np.array([-3.4*h,.1,-4.6])
    outgoing=np.array([12.7*h,-.2,7.35])
    y,v,hit=swing_seed(g,x,point,incoming,outgoing)
    pos,n=g.at(y,hit[0])
    assert np.linalg.norm(pos-point)<.002
    np.testing.assert_allclose(n,(outgoing-incoming)/np.linalg.norm(outgoing-incoming),atol=.002)
    J,_,response=reaction(g.m,g.d,g.site,n,pos-CORK*n)
    assert abs(n@J@v-required_speed(incoming,outgoing,n,response))<.035
    np.testing.assert_allclose(y[:18],x[:18])

def test_double_support_swing_starts_and_ends_at_rest_and_only_has_own_event():
    from supermimic.badminton.g1_skills import equilibrium,swing_target
    from supermimic.badminton.video_grip import Grip
    g=Grip(True)
    q,_=equilibrium(g.m,g.mot,'left',[-3.65,-.48])
    p=np.array([-3.1,0.,1.05])
    t=swing_target(g,q,p,np.array([-3.4,0.,-4.6]),np.array([12.7,0.,7.35]))
    np.testing.assert_allclose(t.q[[0,-1]],np.stack([q,q]),atol=1.e-10)
    np.testing.assert_allclose(t.v[[0,-1]],0.,atol=1.e-9)
    i,=np.flatnonzero(t.hits[:,0])
    np.testing.assert_allclose(t.hits[i,1:4],p)
    assert t.on.shape==(len(t.t),2) and np.all(t.on>0.)
    assert np.allclose(np.diff(t.t),.01)
    assert t.t[i]>=.35 and t.t[-1]-t.t[i]>=.4


def test_online_interception_uses_one_measured_state_instead_of_a_timetable():
    from supermimic.badminton.g1_exchange import contact_grid
    from supermimic.badminton.video_flight import shoot
    p=np.array([3.1,0.,1.05])
    target=np.array([-3.1,0.,1.05])
    late=np.r_[p,shoot(target-p,1.24,steps=56)]
    early=np.r_[p,shoot(target-p,.83,steps=56)]
    assert contact_grid(.01,late,[target],[.47],0)[0][1]==125
    assert contact_grid(.01,early,[target],[.47],0)[0][1]==84
    assert contact_grid(.01,late,[target],[.47],130)==[]
    wide=late.copy()
    wide[1]+=1.
    assert contact_grid(.01,wide,[target],[.47],0)==[]
    # An unplayable flight into the net must not plan an interception beyond it.
    low=np.array([3.1,0.,1.05,-15.,0.,.7])
    assert not contact_grid(.01,low,[target],[.47],0)

def test_reoriented_court_copies_have_the_correct_hand_and_world_axis():
    from supermimic.badminton.g1_skills import equilibrium,orient
    from supermimic.badminton.video_grip import Grip
    from supermimic.badminton.motor_assay import render_pose
    a,b=Grip(False),Grip(True)
    q,_=equilibrium(a.m,a.mot,'right',[3.65,-.48])
    x=render_pose(q[None])[0]
    x[21:]+=np.linspace(-.22,.23,14)
    p,n=a.at(x,-1.)
    xx,linear=orient(x[None],1,'right',0,'left')
    p2,n2=b.at(xx[0],-1.)
    np.testing.assert_array_equal(linear,[-1.,1.,1.])
    np.testing.assert_allclose(p2,p*linear,atol=.003)
    np.testing.assert_allclose(n2,n*linear,atol=.001)
    y,_=orient(xx,0,'left',1,'right')
    from supermimic.badminton.video_grip import cartesian
    np.testing.assert_allclose(cartesian(x)[7:],cartesian(y[0])[7:],atol=1.e-10)
    np.testing.assert_allclose(abs(cartesian(x)[3:7]@cartesian(y[0])[3:7]),1.,atol=1.e-10)

def test_stroke_window_keeps_the_launch_and_recovery_local_to_one_return():
    from supermimic.badminton.g1_skills import envelope
    a,b=envelope(110,130,34,46)
    assert a.shape==b.shape==(241,)
    assert np.all(a[:6]==0.) and np.all(a[-8:]==0.)
    assert a[110]==b[110]==1.
    assert a[105]==a[127]==1.
    assert b[70]==b[149]==0.
    assert np.max(abs(np.diff(a)))<.056
    with pytest.raises(ValueError):
        envelope(16,22,34,46)

def test_scheduling_a_recovery_updates_the_solver_and_never_the_robot():
    from supermimic.badminton.g1_exchange import update_balance
    from types import SimpleNamespace as Box
    n=16
    X=np.arange(n*71).reshape(n,71)*.01
    p=Box(nom=X[:,:36],speed=X[:,36:],u=np.ones((n,29)),scale=.5,
          K=np.ones((n,29,70)),d=Box(qpos=np.zeros(36)))
    bal=Box(p=p,obj=Box(X=np.zeros((n,71)),U=np.zeros((n,29))),gain=np.zeros_like(p.K))
    update_balance(bal,3,10)
    np.testing.assert_array_equal(bal.obj.X[3:10],X[3:10])
    assert (bal.gain[3:10]==.5).all() and (bal.obj.U[3:10]==1.).all()
    assert not p.d.qpos.any()
    assert not bal.obj.U[:3].any() and not bal.obj.U[10:].any()

def test_responses_choose_an_available_receiver_without_exceeding_flight_duration():
    from supermimic.badminton.g1_exchange import requests
    import numpy as np
    other=np.array([[3.1,0.,1.05],[1.6,.87,1.12],[4.45,1.07,2.05]])
    # A smash should not request another long approach.
    a=requests(0.,[.47,1.41,1.49],other,'Jump Smash',1.20,.54)
    assert len(a)==1 and a[0][0]==0 and abs(a[0][1]-.54)<1.e-8
    late=requests(.2,[.47,1.41,1.49],other,'Jump Smash',1.20,.54)
    assert len(late)==1 and .67<late[0][1]<.79
    # Slow down when an earlier long movement is still completing.
    b=requests(.74,[.47,1.41,1.49],other,'return',1.20,.54)
    assert len(b)==1 and b[0][1]>=1.22
    c=requests(.0,[.47,1.41,1.49],other,'return',1.20,.54)
    assert all(t>=lead+.01 for (j,t),lead in zip(c,[.47,1.41,1.49],strict=True))
    assert not requests(.68,[.47,1.41,1.49],other,'Jump Smash',1.20,.54)

def test_change_of_plan_is_a_motor_only_search_with_no_knowledge_of_the_result():
    from supermimic.badminton.g1_exchange import select_return
    from types import SimpleNamespace as Box
    player=Box(u=np.zeros((12,29)))
    values=[]
    def choose(start,stop,goal,loops,trim,retries):
        assert not player.u[start:stop].any()
        values.append(goal)
        player.u[start:stop,0]=goal
        return dict(cost=[3.,[2.,.03,.008][goal]],change=.1,sec=.4)
    arm=Box(player=player,select=choose)
    args=Box(loops=8,trim=4,retries=1)
    info,index=select_return(arm,3,9,range(3),args)
    assert values==[0,1,2] and index==2 and info['cost'][-1]==.008
    assert (player.u[3:9,0]==2.).all()
    assert not player.u[:3].any() and not player.u[9:].any()
    assert info['evaluations']==[2.,.03,.008]


def test_stroke_label_requires_velocity_and_actual_clearance_for_a_jump_smash():
    from supermimic.badminton.g1_exchange import classify
    incoming=np.array([-3.,0.,-5.])
    p=np.array([-4.5,.3,2.])
    assert classify(p,incoming,np.array([42.,0.,-3.]),.20)=='Jump Smash'
    assert classify(p,incoming,np.array([42.,0.,-3.]),0.)=='Smash(Full-length)'
    assert classify(p,incoming,np.array([23.,0.,11.]),.16)=='High Clear'
    assert classify(p,incoming,np.array([20.,0.,2.]),.16)=='Drive'
    assert classify(np.array([-1.,0.,1.]),incoming,np.array([4.,0.,3.4]),0.)=='Net Shot'
    assert classify(np.array([-1.,0.,1.]),incoming,np.array([13.,0.,12.]),0.)=='Lift'


def test_stop_request_yields_an_explicitly_interrupted_trace(tmp_path):
    from supermimic.badminton.g1_rally import Player,simulate
    from supermimic.badminton.mimic_motor import build
    from types import SimpleNamespace
    import json
    _,d,_=build('right')
    q=np.tile(d.qpos,(4,1))
    np.savez(tmp_path/'control.npz',q=q,v=np.zeros((4,35)),ctrl=q[:-1,7:],
             t=np.arange(4)*.01,K=np.zeros((3,29,70)))
    (tmp_path/'metrics.json').write_text(json.dumps(dict(hand='right',side='far')))
    players=[Player(tmp_path),Player(tmp_path)]
    trace,log=simulate(players,np.array([-3.,0.,1.1,11.,0.,9.]),
                       save_inputs=True,cancel=SimpleNamespace(requested=True))
    assert log['fault']=='interrupted' and 0<trace['physics_end']<60
    assert len(trace['motor_0'])>0


def test_takeoff_preview_commits_only_the_pre_aim_commands(monkeypatch):
    from types import SimpleNamespace as NS
    from supermimic.badminton import g1_ddp
    from supermimic.badminton.g1_exchange import anticipate
    q=np.arange(36.)
    obj=NS(X=np.zeros((80,71)),racket=0.)
    plant=NS(step=7,u=np.zeros((80,29)),d=NS(qpos=q.copy(),qvel=np.zeros(35),
             qacc_warmstart=np.zeros(35)),cap=.6)
    bal=NS(p=plant,obj=obj,model=NS(span=np.ones(29),diff=lambda a,b:np.zeros((len(a),70))),
           gain=np.zeros((80,29,70)),log=[],next=4)
    def result(o,i,x,w,**kw):
        assert i==7 and o.racket>0. and kw['horizon']>=44
        return dict(X=np.zeros((51,71)),U=np.ones((50,29)),cost=1.),[[50.,0.]]
    monkeypatch.setattr(g1_ddp,'window',result)
    anticipate(bal,31,48,4)
    np.testing.assert_array_equal(plant.d.qpos,q)
    np.testing.assert_array_equal(plant.u[:7],0.)
    np.testing.assert_array_equal(plant.u[7:31],1.)
    np.testing.assert_array_equal(plant.u[31:],0.)
    assert bal.next==31 and obj.racket==0.

def test_retime_short_ball_raises_aim_without_changing_the_target_or_measured_ball():
    from supermimic.badminton.g1_exchange import net_interval
    from supermimic.badminton.video_flight import shoot
    from supermimic.badminton.video_pair import Air
    xyz=np.array([1.819333072,-1.425761691,.936191325])
    goal=np.array([-1.575168922,.756731169,1.201487811])
    before=np.array([xyz,goal])
    def path(t):
        return Air(0.,xyz,shoot(goal-xyz,t,steps=56))
    original=.5916063
    assert path(original).fault()[1]=='net'
    changed=net_interval(xyz,goal,original,.045)
    assert original<changed<.77
    air=path(changed)
    np.testing.assert_allclose(air.state(changed)[:3],goal,atol=1.e-5)
    _,y,z=air.state(air.net())[:3]
    assert z-1.537-.026*(y/3.05)**2>=.045
    np.testing.assert_array_equal(before,[xyz,goal])
    assert net_interval(xyz,goal,1.18,.045)==1.18
    assert net_interval(xyz,goal,original,0.)==original
    with pytest.raises(ValueError):
        net_interval(xyz,xyz,original,.045)
