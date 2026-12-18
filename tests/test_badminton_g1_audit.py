"""Motor command records must reproduce the independent simulation."""
import numpy as np
import pytest
import mujoco


def test_blind_motor_run_and_timing_requirements(tmp_path):
    from supermimic.badminton.g1_rally import Player,simulate
    from supermimic.badminton.g1_audit import Operator,recheck
    from supermimic.badminton.mimic_motor import build
    import json
    players=[]
    for side in ('near','far'):
        root=tmp_path/side
        root.mkdir()
        m,d,mot=build('right')
        q=np.tile(d.qpos,(10,1))
        if side=='far':
            q[:,0]=3.2
        np.savez(root/'control.npz',t=np.arange(10)*.01,q=q,v=np.zeros((10,35)),
                 K=np.zeros((9,29,70)),ctrl=q[:-1,7:]+np.arange(9)[:,None]*.003)
        (root/'metrics.json').write_text(json.dumps(dict(hand='right',side=side)))
        players.append(Player(root))
    trace,info=simulate(players,[4.,2.,.8],stop=.063,save_inputs=True)
    assert np.isclose(trace['t'][-1],.063)
    assert trace['motor_ticks_0'].tolist()==list(range(0,121,20))
    assert trace['motor_0'].shape==(7,29)
    assert info['contacts']==0
    rows,report=recheck(trace,info)
    assert report['max_motor_q_error']==0.
    assert report['max_ball_error']==0.
    from supermimic.badminton.g1_rally import recovery
    continuation,metrics=recovery(players,int(trace['physics_end']),.025)
    assert continuation['after_q'].shape==(51,2,36)
    assert len(metrics)==2
    np.testing.assert_array_equal(continuation['after_q'][0],trace['q'][-1])
    _,later=recheck(dict(trace,**continuation),info)
    assert later['recovery_error']==0. and 'nonfoot_floor' in later['robots'][0]
    continuation['after_u'][3,1,4]-=.043
    _,later=recheck(dict(trace,**continuation),info)
    assert later['recovery_error']>1.e-7
    assert {k for k in rows if k.startswith('load_')}=={'load_0','load_1'}
    trace['motor_0'][3,3]+=.02
    _,report=recheck(trace,info)
    assert report['max_motor_q_error']>1.e-6
    trace['motor_ticks_0'][3]=trace['motor_ticks_0'][2]
    with pytest.raises(ValueError):
        Operator('right',trace,0)


def test_jump_duration_is_a_contiguous_interval_around_the_actual_strike():
    from supermimic.badminton.g1_audit import jump
    t=np.arange(21)*.01
    g=np.full((len(t),2),-.002)
    g[1:4]=.07
    g[7:15]=[.12,.11]
    g[9]=[.20,.31]
    j=jump(t,g,.096)
    assert j['both_feet_airborne']
    assert abs(j['flight_s']-.08)<1.e-8
    assert j['peak_low_foot_m']==.20
    assert jump(t,g,.19)['flight_s']==0.

def test_non_string_clearance_tracks_shaft_but_excludes_string_bed():
    from supermimic.badminton.g1_audit import ObstacleCheck
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_rally import CORK
    m,d,_=build('right')
    check=ObstacleCheck(m)
    shaft=m.geom('near/shaft').id
    strings=m.geom('near/strings').id
    assert strings not in check.geom
    assert shaft in check.geom
    idx=int(np.nonzero(check.geom==shaft)[0][0])
    axis=d.geom_xmat[shaft].reshape(3,3)[:,2]
    p=d.geom_xpos[shaft]
    assert check.gaps(d,p)[idx]==pytest.approx(-m.geom_size[shaft,0]-CORK)
    tip=p+axis*(m.geom_size[shaft,1]+.12)
    assert check.gaps(d,tip)[idx]==pytest.approx(.12-m.geom_size[shaft,0]-CORK)
    check.observe(.6,d,tip)
    check.observe(.7,d,p)
    assert check.lowest['time_s']==.7
    assert check.lowest['gap_m']<0.

def test_independent_flight_includes_incoming_state_without_claiming_a_return():
    from supermimic.badminton.g1_audit import independent_ball
    from supermimic.badminton.video_pair import Air,DRAG
    q=np.array([1.,.1,2.,-6.,.1,.1])
    t=np.arange(48)/100.
    trace=dict(t=t,serve=q,ball=Air(0.,q[:3],q[3:]).state(t))
    meta=dict(drag=DRAG,opening=q,hits=[])
    stats=independent_ball(trace,meta)
    assert stats['max_position_error_m']<1.e-7
    assert stats['opening_gap_m']>.12 and stats['net_gap_m']==[]
    trace['ball'][5,0]+=.05
    assert independent_ball(trace,meta)['max_position_error_m']>.049


def test_single_point_audit_refuses_to_publish_an_unverified_replay(tmp_path,monkeypatch):
    import json
    import pytest
    from supermimic.badminton import g1_audit as mod
    folder=tmp_path/'trial'
    folder.mkdir()
    np.savez_compressed(folder/'pair.npz',t=[0.,.01])
    (folder/'metrics.json').write_text(json.dumps(dict(contacts=0,net_crossings=0)))
    report=dict(max_motor_q_error=.1,max_ball_error=0.,flight=dict(max_position_error_m=0.))
    monkeypatch.setattr(mod,'recheck',lambda trace,info: ({},report))
    with pytest.raises(RuntimeError,match='audit mismatch'):
        mod.audit(folder,tmp_path/'out')
    assert not (tmp_path/'out/metrics.json').exists()
