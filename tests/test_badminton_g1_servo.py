import numpy as np


def test_contact_lqr_is_dissipative_for_free_wrist_rotation():
    from supermimic.badminton.g1_servo import feedback
    from supermimic.badminton.g1_fit import Solver,Target
    from supermimic.badminton.mimic_motor import build
    m,d,w=build('right')
    plan=vars(Target.constant(d.qpos.copy(),36))
    plan['load']=np.zeros((36,2,4,3))
    plan['load'][:,:,:,2]=40.
    plan['a']=np.zeros((36,35))
    K=feedback(Solver(m,w,threads=2),plan)
    assert K.shape==(36,29,70) and np.isfinite(K).all()
    assert K[4,28,34]<0. and K[4,28,69]<0.


def test_forward_rollout_cannot_apply_prescribed_support_forces():
    from supermimic.badminton.g1_servo import rollout
    from supermimic.badminton.g1_fit import Target
    from supermimic.badminton.mimic_motor import build
    m,d,w=build('left')
    q=d.qpos.copy()
    q[2]=2.
    plan=vars(Target.constant(q,14))
    plan['load']=np.full((14,2,4,3),1000.)
    plan['a']=np.zeros((14,35))
    plan['tau']=np.zeros((14,35))
    plan['tau'][:,:6]=1.e6
    K=np.zeros((14,29,70))
    v=rollout(m,w,plan,K)
    assert abs(v['q'][-1,2]-(2.-4.905*.13**2))<.003
    assert v['force'].max()==0
    assert np.allclose(v['ctrl'],q[7:][None],atol=1.e-6)


def test_deviation_limiter_adds_damping_without_bias_on_target():
    from supermimic.badminton.g1_servo import bounded_torque
    e=np.zeros(70)
    gains=np.ones((29,70))
    lim=np.ones(29)*20.
    kp=np.ones(29)*60.
    kd=np.ones(29)*4.
    np.testing.assert_allclose(bounded_torque(gains,e,kp,kd,lim,1.,.5,1.),0.)
    e[41]=15.
    assert bounded_torque(gains,e,kp,kd,lim,1.,.5,1.)[0]<0.
    e[41]=0.
    e[0]=400.
    assert abs(bounded_torque(gains,e,kp,kd,lim,1.,.5,1.)).max()<=10.


def test_effective_mass_predicts_actuator_response_in_stance_and_flight():
    import mujoco
    from supermimic.badminton.g1_servo import actuation_map
    from supermimic.badminton.mimic_motor import build
    m,d,w=build('right')
    d.ctrl[w.a]=d.qpos[w.q]
    for shift in (1.,-.002):
        d.qpos[2]+=shift
        if shift<0:
            d.qpos[2]-=1.
            mujoco.mj_forward(m,d)
            d.qpos[2]-=w.sole_clearance(d).min()+.002
        mujoco.mj_forward(m,d)
        assert bool(d.ncon)==(shift<0)
        jac=actuation_map(m,d)
        old=d.qacc.copy()
        change=1.e-4*np.random.default_rng(712).normal(size=29)
        d.ctrl[w.a]+=change/m.actuator_gainprm[w.a,0]
        mujoco.mj_forward(m,d)
        np.testing.assert_allclose(d.qacc-old,jac@change,atol=1.e-5,rtol=.002)
