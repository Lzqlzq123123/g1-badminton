"""Audited pair to 50 Hz residual demonstrations."""
import numpy as np
import pytest


def test_command_average_integrates_jitter_and_straddled_windows():
    from supermimic.badminton.motor_paired import command_windows
    ticks=np.array([0,19,41,60,79])
    u=np.broadcast_to(np.arange(5.)[:,None],(5,29))
    y=command_windows(ticks,u,81)
    assert y.shape==(2,29)
    np.testing.assert_allclose(y[:,0],[21/40,(1+19*2+19*3+4)/40])
    # The engine may record a final command after arrival. It has no duration.
    with_end=command_windows(np.r_[ticks,81],np.vstack((u,np.full(29,99.))),81)
    np.testing.assert_allclose(with_end,y)
    for broken in ([1,19,41,60,79],[0,0,41,60,79],[0,19,41,60,82]):
        with pytest.raises(ValueError):
            command_windows(np.array(broken),u,81)


def test_no_drop_of_origin_or_yaw_seam_and_no_early_impact():
    from supermimic.badminton.motor_paired import observations
    from scipy.spatial.transform import Rotation
    t=np.arange(55)*.002
    q=np.zeros((55,36))
    q[:,0]=3.+t
    q[:,2]=.74
    q[:,3:7]=Rotation.from_euler('z',3.1+t[:,None]).as_quat(scalar_first=True)
    v=np.zeros((55,35))
    v[:,0]=1.
    out=observations(t,q,v,216,[.0801])
    assert out['q'].shape==(6,36)
    np.testing.assert_allclose(out['x'][:,0],3.+np.arange(6)/50.)
    np.testing.assert_allclose(out['x'][:,5],3.1+np.arange(6)/50.)
    assert out['impact'].argmax()==4
    for clock in (t+.001,t[:-6],t*.99):
        with pytest.raises(ValueError):
            observations(clock,q,v,216,[.0801])


def test_sealed_source_identity_and_replay_required():
    from supermimic.badminton.motor_paired import check
    meta=dict(index=11,split='train',near='lee_chong_wei',far='lin_dan')
    info=dict(handedness=['right','left'],hits=[{}]*3,nets=[{}]*2,mode='actuated_guided',
              fault='net',duration=4.)
    proof=dict(contacts=3,net_crossings=2,same_grid=True,max_motor_q_error=0.,
               max_ball_error=0.,recovery_error=0.,fault='net',duration=4.,
               recovery=[dict(fell=False)]*2,
               robots=[dict(hand=h,max_external=0.,min_root_height_m=.56)
                       for h in info['handedness']])
    check(meta,info,proof)
    for bad in (dict(index=30),dict(index=80),dict(split='test'),dict(far='lee_chong_wei'),
                dict(fixture=5,parent=33,use='motion_only')):
        with pytest.raises(ValueError):
            check(dict(meta,**bad),info,proof)
    for bad in (dict(contacts=1),dict(max_ball_error=1.e-3),dict(recovery=[dict(fell=True)]*2)):
        with pytest.raises(ValueError):
            check(meta,info,dict(proof,**bad))
