import numpy as np
import pytest


def test_projected_landing_is_horizontal_bounded_and_fades_to_zero_at_recovery():
    from supermimic.badminton.g1_landing import landing_path
    x,v=landing_path(np.array([.024,-.015]),np.array([.13,-.06]),157,1.,.28)
    assert x.shape==v.shape==(157,2)
    assert .045<x[0,0]<.08
    np.testing.assert_allclose(x[6],x[0])
    np.testing.assert_allclose(v[:7],0.)
    np.testing.assert_allclose(x[-3:],0.)
    np.testing.assert_allclose(v[-3:],0.)
    assert np.max(abs(np.gradient(x,.01,axis=0)-v))<.0005
    assert np.linalg.norm(landing_path(np.ones(2),np.ones(2),151,1.,.4)[0],axis=1).max()<=.140001
    with pytest.raises(ValueError):
        landing_path(np.ones(2),np.ones(2),17,1.,-.3)


def test_reference_shift_has_no_motor_or_state_authority():
    from supermimic.badminton.g1_landing import shift
    from types import SimpleNamespace as NS
    body=NS(step=33,free=177,nom=np.ones((240,36)),speed=np.zeros((240,35)),
            d=NS(qpos=np.arange(36.),qvel=np.arange(35.)),u=np.ones((239,29)))
    X=np.column_stack([body.nom,body.speed])
    bal=NS(p=body,obj=NS(X=X))
    q=body.d.qpos.copy()
    v=body.d.qvel.copy()
    dx=shift(bal,np.array([.066,-.01]),np.array([0.,-.13]),1.,.27)
    assert dx[0]==pytest.approx(.066)
    assert np.linalg.norm(dx)<.14
    np.testing.assert_array_equal(body.d.qpos,q)
    np.testing.assert_array_equal(body.d.qvel,v)
    np.testing.assert_array_equal(body.nom[:33],1.)
    np.testing.assert_array_equal(body.nom[177:],1.)
    np.testing.assert_array_equal(body.nom[:,2:],1.)
    np.testing.assert_array_equal(body.speed[:,2:],0.)
    np.testing.assert_array_equal(body.nom,X[:,:36])
    np.testing.assert_array_equal(body.speed,X[:,36:])
    np.testing.assert_array_equal(body.u,1.)


def test_centre_velocity_matches_constant_drift_and_global_translation():
    from supermimic.badminton.g1_landing import centre
    from supermimic.badminton.mimic_motor import build
    m,d,_=build('right')
    q=d.qpos.copy()
    v=d.qvel.copy()
    u=centre(m,q,v)
    q[0]+=.061
    v[1]-=.13
    np.testing.assert_allclose(centre(m,q,v)-u,[.061,0.,0.,-.13],atol=1.e-8)

def test_landing_window_requires_a_measured_jump_impact_and_expires(monkeypatch):
    from types import SimpleNamespace as NS
    from supermimic.badminton import g1_landing
    calls=[]
    monkeypatch.setattr(g1_landing,'place',lambda *a:calls.append(a) or dict(shift=[.04,.01]))
    b=NS(p=NS(step=13,free=176))
    window=g1_landing.Landing(.20,.018)
    shots=[dict(who=1,stroke="Jump Smash"),dict(who=0,stroke="Lift")]
    window.observe(0,shots,[None,b])
    assert not calls
    window.observe(1,shots,[None,b])
    assert len(calls)==1 and calls[0][0] is b and calls[0][2]==.20
    assert shots[0]['landing']['shift']==[.04,.01]
    window.observe(1,shots,[None,b])
    window.observe(2,shots,[None,b])
    assert len(calls)==1


def test_explicit_capture_includes_unlabelled_support_errors_only_after_real_impact():
    from types import SimpleNamespace as NS
    from supermimic.badminton.g1_landing_eval import Observe
    d=NS(qpos=np.zeros(36),qvel=np.zeros(35),qacc_warmstart=np.zeros(35))
    info=dict(hits=[dict(side=0),dict(side=1)],
              requests=[dict(stroke='High Clear',skill=3),dict(stroke='Jump Smash',skill=7)],
              aim=[dict(last=24),dict(last=76)])
    watch=Observe([NS(d=d),NS(d=d)],info,hits=[1])
    watch.observe(480,None,0)
    assert watch.log==[]
    watch.observe(500,None,1)
    watch.observe(520,None,1)
    watch.observe(1540,None,2)
    assert [(r['slot'],r['after'])for r in watch.log]==[(3,1)]
    with pytest.raises(ValueError):
        Observe([NS(d=d),NS(d=d)],info,hits=[0])

def test_guard_recovery_after_nonjump_and_restore_mpc_before_next_call(monkeypatch):
    from types import SimpleNamespace as NS
    from supermimic.badminton import g1_landing
    calls=[]
    monkeypatch.setattr(g1_landing,'place',lambda *a:calls.append(a) or dict(shift=[.02,.01]))
    b=NS(p=NS(step=101,free=221),horizon=33,commit=7,loops=2)
    shots=[dict(who=1,stroke='High Clear'),dict(who=1,stroke='Drive')]
    window=g1_landing.Landing(.48,.018,(41,5,3),all_strokes=True)
    window.observe(1,shots,[None,b])
    assert len(calls)==1 and b.horizon==41 and b.commit==5
    b.p.step=222
    b.p.free=253
    window.observe(2,shots,[None,b])
    assert len(calls)==1 and b.horizon==33 and b.commit==7 and not window.active


def test_incidental_collision_does_not_suppress_the_next_landing(monkeypatch):
    from types import SimpleNamespace as NS
    from supermimic.badminton import g1_landing
    calls=[]
    monkeypatch.setattr(g1_landing,'place',lambda *a:calls.append(a) or dict(shift=[.04,.01]))
    b=NS(p=NS(step=13,free=176))
    window=g1_landing.Landing(.20,.018)
    shots=[dict(who=1,stroke="Jump Smash")]
    window.observe(1,shots,[None,b],issued=None)
    assert not calls
    window.observe(2,shots,[None,b],issued=0)
    assert len(calls)==1 and 'landing' in shots[0]


def test_capture_matches_requests_after_a_passive_touch():
    from types import SimpleNamespace as NS
    from supermimic.badminton.g1_landing_eval import Observe
    d=NS(qpos=np.zeros(36),qvel=np.zeros(35),qacc_warmstart=np.zeros(35))
    info=dict(hits=[dict(side=0,time=.4),dict(side=1,time=1.32)],
              decisions=[dict(side=0,decision='leave',observed=0.),
                         dict(side=1,decision='rear',observed=.41,opportunity=1.32)],
              requests=[dict(who=1,stroke='Jump Smash',skill=7)],
              aim=[dict(side=1,first=115,last=132)])
    watch=Observe([NS(d=d),NS(d=d)],info)
    watch.observe(820,None,1)
    assert not watch.log
    watch.observe(2660,None,2)
    assert [(r['number'],r['slot'])for r in watch.log]==[(2,7)]
