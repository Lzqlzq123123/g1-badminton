import numpy as np
import pytest


def clip():
    from supermimic.badminton.video_flight import court_pixel
    cam=np.array([[51.,10.,-3.,320.],[0.,-8.,-56.,215.],[0.,.038,-.009,1.]])
    t=np.arange(44)/25.
    pos=np.column_stack((5.-.8*t,np.sin(t),np.full(len(t),.68)))
    lift=np.maximum(0.,.405-4.905*(t-.80)**2)
    kp=np.ones((len(t),17,3))
    for j in (11,12,15,16):
        kp[:,j,:2]=court_pixel(cam,np.column_stack((pos[:,:2],(.89 if j<13 else .07)+lift)))
    return t,pos,kp,cam,np.ones(len(t),bool)


def test_height_hint_uses_perspective_and_both_ankles():
    from supermimic.badminton.g1_jump_view import evidence
    t,body,kp,cam,ok=clip()
    z=evidence(t,body,kp,cam,ok,.8)
    assert .34<z['rise_m']<.45
    assert z['start_s']<.75<.85<z['end_s']
    assert 1.03<z['suggested_m']<1.24
    assert evidence(t,body,kp,cam,ok,.02) is None
    kp[:,16,1]=kp[0,16,1]
    assert evidence(t,body,kp,cam,ok,.8) is None


def test_hidden_limb_or_frame_gap_cannot_supply_an_aerial_target():
    from supermimic.badminton.g1_jump_view import evidence
    t,body,kp,cam,ok=clip()
    ok[18:24]=False
    assert evidence(t,body,kp,cam,ok,.8) is None
    ok[:]=True
    kp[:,11,2]=.04
    assert evidence(t,body,kp,cam,ok,.8) is None
    with pytest.raises(ValueError):
        evidence(t,body[:-1],kp,cam,ok,.8)


def test_visible_takeoff_changes_only_the_height_prior(tmp_path):
    from supermimic.badminton.g1_jump_view import raise_centres
    t,body,kp,cam,ok=clip()
    raw=dict(kp=np.stack([kp,kp],axis=1),camera=cam,wide=ok,frame=np.arange(len(t)),fps=25.)
    for side in ('near','far'):
        np.savez(tmp_path/('game_'+side+'.npz'),x=body)
    centers=np.tile(body[20],(3,1))
    observation=dict(sides=np.array([1,0,1]),centers=centers,
                     xyz=np.array([[5.,1.,2.6],[-5.,1.,2.51],[4.,1.,1.19]]))
    out,report=raise_centres(tmp_path,'game',raw,observation,[.1,.8,1.27])
    np.testing.assert_array_equal(out[:,:2],centers[:,:2])
    np.testing.assert_array_equal(out[[0,2]],centers[[0,2]])
    assert out[1,2]>1. and centers[1,2]==.68
    assert len(report)==1 and report[0]['number']==2


def test_video_jump_changes_inverse_support_but_never_the_hit_or_horizontal_parent():
    from supermimic.badminton.g1_jump_view import jump_goals
    from supermimic.badminton.g1_fit import Target
    from supermimic.badminton.mimic_motor import build
    m,d,_=build('left')
    target=Target.constant(d.qpos.copy(),303)
    target.hits[154,0]=1.
    target.hits[154,3]=2.39
    poses=target.q.copy()
    hits=target.hits.copy()
    guide=dict(hits=[dict(time=1.54,side=1)],
               aerial_measurements=[dict(number=1,side='far',rise_m=.36,start_s=1.33,end_s=1.71)])
    used=jump_goals(target,m,guide,'far',4.2)
    assert len(used)==1 and used[0]['lift']<1.54<used[0]['land']
    np.testing.assert_array_equal(target.hits,hits)
    np.testing.assert_array_equal(poses[:,:2],target.q[:,:2])
    assert not np.any(target.on[154]) and target.drive[154]==0.
    assert 3.8<target.drive.max()<=4.2 and target.q[154,2]>1.
    assert np.max(target.on)>300.
    assert np.all(target.on[0]>100) and target.on[0].sum()==336.


def test_video_jump_requires_the_matching_player_and_a_real_overhead():
    from supermimic.badminton.g1_jump_view import jump_goals
    from supermimic.badminton.g1_fit import Target
    target=Target.constant(np.zeros(36),200)
    guide=dict(hits=[dict(time=.91,side=1)],
               aerial_measurements=[dict(number=1,side='far',rise_m=.36,start_s=.71,end_s=1.08)])
    assert jump_goals(target,None,guide,'near',1.)==[]
    with pytest.raises(ValueError):
        jump_goals(target,None,guide,'far',1.)
    assert target.drive is None
