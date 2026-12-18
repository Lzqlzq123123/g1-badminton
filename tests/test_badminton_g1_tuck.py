import numpy as np
import pytest


@pytest.mark.parametrize('hand,first',[('left',22),('right',15)])
def test_avoidance_can_only_change_the_free_shoulder_and_elbow(hand,first):
    from supermimic.badminton.g1_tuck import options
    steps=np.array([21,20,20,19,20,21,20,20,20,20,19,20,20,21,20,20,20])
    delta=options(hand,steps,.0005,.098,np.ones(29))
    assert delta.shape[1:]==(len(steps),29)
    assert not delta[0].any() and len(delta)>16
    assert np.array_equal(np.flatnonzero(np.any(delta!=0,axis=(0,1))),np.arange(first,first+4))
    assert not delta[:,:3].any()
    assert np.max(abs(delta))<.65
    assert np.any(delta>0) and np.any(delta<0)
    with pytest.raises(ValueError):
        options('bad',steps,.0005,.098,np.ones(29))


def test_smallest_clear_tuck_respects_actuator_limits_and_cannot_hide_a_graze():
    from supermimic.badminton.g1_tuck import choose
    clearance=np.array([-.003,.002,.025,.019,.023,-.23])
    size=np.array([0.,.02,.11,.25,.31,.02])
    excess=np.array([0.,0.,.13,0.,0.,0.])
    cost=np.array([6.,1.,1.,3.,18.,0.])
    assert choose(clearance,size,excess,cost,.016)==3
    assert choose(np.full(6,.027),size,excess,cost,.016)==0
    assert choose(np.full(6,-.005),size,excess,cost,.016)==0
    assert choose(clearance,size,np.full(6,.23),cost,.016)==0


def test_a_quiet_forecast_does_not_move_either_arm_or_edit_the_state():
    from supermimic.badminton.g1_tuck import detect
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_skills import equilibrium
    from supermimic.badminton.g1_ddp import Model
    m,d,mot=build('right')
    model=Model(m,mot,threads=1)
    q,u=equilibrium(m,mot,'right',[3.2,0.])
    state=np.r_[q,np.zeros(35)]
    steps=np.ones(10,dtype=int)*20
    ctrl=np.tile(u,(10,1))
    start=state.copy()
    assert detect(model,state,np.zeros(35),ctrl,steps,'right') is None
    np.testing.assert_array_equal(state,start)
    np.testing.assert_array_equal(ctrl,np.tile(u,(10,1)))

def test_smooth_free_arm_offset_reaches_peak_at_contact_and_dies_off_smoothly():
    from supermimic.badminton.g1_tuck import pulse
    time=np.linspace(.60,1.4,801)
    x,v=pulse(time,1.)
    assert x[400]==1. and v[400]==0.
    assert not np.any(x[:100]) and not np.any(x[-100:])
    assert np.all((x>=0.)&(x<=1.))
    np.testing.assert_allclose(np.gradient(x,time),v,atol=.0012)


def test_avoidance_seed_is_a_soft_cost_on_non_racket_arm_only():
    from supermimic.badminton.g1_tuck import FreeArm
    from supermimic.badminton.g1_ddp import Model
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_skills import equilibrium
    m,_,mot=build('left')
    model=Model(m,mot,threads=1)
    q,u=equilibrium(m,mot,'left',[-3.2,0.])
    t=np.arange(64)*.01
    x=np.tile(np.r_[q,np.zeros(35)],(64,1))
    keep=x.copy()
    plan=dict(steps=np.full(63,20),ctrl=np.tile(u,(63,1)),warm=np.zeros((64,35)),
              recoil=np.zeros((63,35)),hits=np.zeros((64,8)))
    term=FreeArm(model,'left',t,x,plan,2.2)
    np.testing.assert_array_equal(term.index,np.r_[29:36,64:71])
    assert not term.report
    term.add(t,.31,np.full(7,.11),2.2)
    H=np.zeros((1,99,99))
    g=np.zeros((1,99))
    assert term(31,x[31:32],H,g).item()>0.
    assert np.all(g[0,28:35]<0.) and not g[0,:28].any()
    assert not H[0,:28].any()
    assert term(31,term.ref[31:32]).item()==0.
    np.testing.assert_array_equal(x,keep)
