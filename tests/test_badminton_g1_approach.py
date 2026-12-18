"""Approach corrections may steer only a future reference, never the plant."""
from types import SimpleNamespace

import numpy as np
import pytest

from supermimic.badminton import g1_approach as step


def fake(height):
    n=len(height)
    q=np.zeros((n,36))
    q[:,2]=height
    v=np.zeros((n,35))
    hit=np.zeros((n,8))
    hit[120]=[1,-4.,1.,2.,1.,0.,0.,12.]
    return SimpleNamespace(nom=q,speed=v,plan={'hits':hit},step=5,saved=0,
                           d=SimpleNamespace(qpos=np.arange(36.),qvel=np.arange(35.)))


def test_shift_carries_the_entire_flight_then_brakes_to_the_same_stance():
    p=fake(np.full(260,.74))
    p.nom[91:142,2]=1.01
    q=p.nom.copy()
    amount=step.reach(p,10,120,250,[.08,-.06,.1],.83)
    np.testing.assert_allclose(amount,[.0664,-.0498])
    np.testing.assert_allclose(p.nom[91:142,:2],np.tile(amount,(51,1)))
    np.testing.assert_array_equal(p.speed[91:142],0.)
    np.testing.assert_allclose(p.plan['hits'][120,1:4],[-3.9336,.9502,2.])
    np.testing.assert_array_equal(q[:15],p.nom[:15])
    np.testing.assert_array_equal(q[235:],p.nom[235:])
    np.testing.assert_array_equal(q[:,2:],p.nom[:,2:])
    np.testing.assert_allclose(np.gradient(p.nom[:,:2],.01,axis=0),p.speed[:,:2],atol=.001)
    np.testing.assert_array_equal(p.d.qpos,np.arange(36.))
    np.testing.assert_array_equal(p.d.qvel,np.arange(35.))


def test_short_reaction_preserves_available_balance_ticks_and_caps_acceleration():
    p=fake(np.full(260,.72))
    p.saved=17
    moved=step.reach(p,11,120,230,[.45,.22,.0],1.)
    assert 0.<np.linalg.norm(moved)<.3
    np.testing.assert_allclose(p.speed[:28],0.)
    assert np.linalg.norm(p.speed[:,:2],axis=1).max()<.56
    assert np.linalg.norm(np.diff(p.speed[:,:2],axis=0),axis=1).max()*100<2.45
    np.testing.assert_array_equal(p.speed[:,2:],0.)
    stopped=fake(np.full(260,.72))
    before=stopped.nom.copy()
    np.testing.assert_array_equal(step.reach(stopped,90,120,171,[.15,.15,.0],.9),0.)
    np.testing.assert_array_equal(stopped.nom,before)


def test_invalid_calls_are_rejected_without_any_change_to_the_plan():
    for args in [(1,120,230,[.1,.0,.0],1.),(10,120,270,[.1,.0,.0],.7),
                 (10,120,230,[np.nan,1.,0.],.5),(10,120,230,[.2,.0,.1],1.1),
                 (10,119,230,[.2,.1,.1],.5)]:
        p=fake(np.full(260,.72))
        original=p.nom.copy()
        with pytest.raises(ValueError):
            step.reach(p,*args)
        np.testing.assert_array_equal(p.nom,original)

def test_lqr_matches_global_least_squares_on_a_step_and_a_brake():
    n=12
    # x = (horizontal position, velocity), control = acceleration
    one=np.array([[1.,.1,.005],[0.,1.,.1]])
    dynamics=np.repeat(one[None],n,axis=0)
    target=np.zeros((n+1,3,2))
    target[4:8,0,0]=.2
    target[4:8,0,1]=-.65
    cost=np.tile(np.diag([800.,8.,.02]),(n+1,1,1))
    cost[-1]*=20.
    x,u=step.response(dynamics,cost,target)
    assert x.shape==(n+1,2,2) and u.shape==(n,1,2)
    np.testing.assert_array_equal(x[0],0.)
    a=np.zeros((n+1,3,n))
    a[:-1,2]=np.eye(n)
    for i in range(n):
        a[i+1,:2]=one@a[i]
    w=np.linalg.cholesky(cost).transpose(0,2,1)
    expect=np.linalg.lstsq((w@a).reshape(-1,n),(w@target).reshape(-1,2),rcond=None)[0]
    np.testing.assert_allclose(expect,u[:,0,:],atol=1.e-8)
    np.testing.assert_allclose((a@expect)[:,:2],x,atol=1.e-8)
    with pytest.raises(ValueError):
        step.response(dynamics,cost,target[:-1])


def test_tangent_reference_changes_ankles_but_cannot_change_the_robot_state():
    p=fake(np.full(260,.74))
    p.nom[:,3]=1.
    p.u=np.zeros((259,29))
    n=240
    x=np.zeros((n+1,70,2))
    x[110,0,0]=1.
    x[110,3,1]=1.
    x[110,6,0]=.7
    x[110,41,1]=-.8
    cmd=np.zeros((n,29,2))
    cmd[110,10,0]=.5
    delta=step.reach(p,10,120,250,[.10,.08,.0],1.,(x,cmd))
    np.testing.assert_allclose(delta,[.10,.08])
    np.testing.assert_allclose(p.nom[120,0],.10)
    np.testing.assert_allclose(p.nom[120,3:7],[np.cos(.04),np.sin(.04),0.,0.])
    np.testing.assert_allclose(p.nom[120,7],.07)
    np.testing.assert_allclose(p.speed[120,6],-.064)
    np.testing.assert_allclose(p.u[120,10],.05)
    np.testing.assert_array_equal(p.d.qpos,np.arange(36.))
    np.testing.assert_array_equal(p.d.qvel,np.arange(35.))
    with pytest.raises(ValueError):
        step.reach(p,10,120,250,[.10,.08,.0],1.,(x[:-1],cmd))

def test_steering_preview_rejects_big_misses_and_bad_landings():
    n=240
    reference=np.zeros((n+1,71))
    reference[:,2]=.74
    reference[:,3]=1.
    rollouts=np.repeat(reference[None],5,axis=0)
    tip_error=np.array([.13,.018,.03,.002,.16])
    rollouts[1,180:230,2]=.29
    rollouts[3,-1,36]=2.
    chosen,ok=step.screen(reference,rollouts,tip_error)
    assert chosen==2
    np.testing.assert_array_equal(ok,[True,False,True,False,True])
    rollouts[2,-1,0]=.18
    assert step.screen(reference,rollouts,tip_error)[0]==0
    rollouts[:,120,2]=.16
    pick,stable=step.screen(reference,rollouts,tip_error)
    assert pick==0 and not stable.any()
    with pytest.raises(ValueError):
        step.screen(reference,rollouts,tip_error[:-1])


def test_preview_only_commits_the_chosen_command_plan():
    from supermimic.badminton.g1_ddp import Model
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_skills import equilibrium
    m,d,mot=build('left')
    model=Model(m,mot,2)
    q,u=equilibrium(m,mot,'left',[-3.65,-.48])
    p=fake(np.full(260,.74))
    p.m=m
    p.d=d
    p.d.qpos[:]=q
    p.nom[:]=q
    p.speed[:]=0.
    p.step=0
    p.u=np.tile(u,(259,1))
    p.cap=.6
    p.K=np.zeros((259,29,70))
    p.scale=1.
    # A zero gain cannot translate a real foot. Extra reference motion
    # alone must never earn credit or cause the simulator to move.
    original=p.nom.copy()
    change,record=step.preview(model,p,10,120,250,[.12,.025,0.],.77)
    np.testing.assert_array_equal(change,0.)
    np.testing.assert_array_equal(original,p.nom)
    np.testing.assert_array_equal(p.d.qpos,q)
    assert record['choice']==0 and len(record['errors'])>1
