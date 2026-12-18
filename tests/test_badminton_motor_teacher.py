import numpy as np
import pytest
from supermimic.badminton.motor_teacher import contacts, select, make_target, teach


def test_soles_preserve_the_air_phase_and_exclude_swing_feet():
    s=np.tile([.003,.095],(44,1))
    s[15:28]=.26
    s[28:]=[.02,.001]
    support=contacts(s)
    assert support.shape==s.shape
    assert np.all(support[:12]==[1.,0.]) and not np.any(support[15:28])
    assert np.all(support[-7:,1]==1.)
    with pytest.raises(ValueError):
        contacts(np.zeros(41))


def test_select_never_moves_held_out_rallies_to_train():
    meta=dict(split='train',near='lee_chong_wei',far='lin_dan',index=48)
    assert select(meta,'train','left')=='far'
    assert select(meta,'train','right')=='near'
    for i in [80,98,30]:
        assert select(dict(meta,index=i),'train','left') is None
    assert select(dict(meta,index=80,split='test'),'validation','right') is None
    with pytest.raises(ValueError):
        select(meta,'test','left')
    assert select(dict(meta,index=30,split='validation'),'validation','right')=='near'


def test_native_pd_rollout_starts_from_only_the_first_reference_state():
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.motor_assay import render_pose
    import mujoco
    scene=build('right')
    m,d,w=scene
    start=d.qpos.copy()
    x=render_pose(np.tile(start,(24,1)))
    x[12:,5]+=2*np.pi
    target=make_target(x,scene)
    assert target.t[-1]==pytest.approx(.46)
    assert not target.hits.any()
    assert np.abs(target.v).max()<1.e-6
    assert np.all((target.q[:-1,3:7]*target.q[1:,3:7]).sum(1)>.99)
    plan,roll,summary=teach(target,scene,threads=1,iterations=5,horizon=12,commit=6,loops=2)
    assert summary['complete'] is True
    import json
    json.dumps(summary,allow_nan=False)
    assert roll['K'].shape==(23,29,70)
    mujoco.mj_resetData(m,d)
    d.qpos[:],d.qvel[:]=plan['q'][0],plan['v'][0]
    for i,u in enumerate(roll['ctrl']):
        d.ctrl[w.a]=u
        mujoco.mj_step(m,d,nstep=40)
        np.testing.assert_allclose(d.qpos,roll['q'][i+1],atol=1.e-10)
        np.testing.assert_allclose(d.qvel,roll['v'][i+1],atol=1.e-10)


def test_recovery_restarts_before_first_bad_window_and_checks_source():
    from supermimic.badminton.motor_teacher import stable_prefix, prior_match
    history=[dict(t=.20*i,max_m=.01 if i<7 else .18,max_att=.04) for i in range(1,10)]
    assert stable_prefix(history,.38)==pytest.approx(.8)
    assert stable_prefix(history,1.5)==0.
    history[1]['max_att']=.65
    assert stable_prefix(history,.25)==0.
    record=dict(hand='left',split='train',clip=13,side='far',stamp='point_013_far',sha256='1234')
    prior_match(record,dict(record,complete=False))
    for key in record:
        with pytest.raises(ValueError):
            prior_match(record,{**record,key:None})
