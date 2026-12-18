"""Geometric constraints for a moving broadcast camera."""
import numpy as np
from supermimic.badminton import g1_sweep as sweep


def test_ref_camera_and_independent_floor_mark():
    cam, focal, err = sweep.calibrate()
    assert 1500 < focal < 1800 and err < 4
    pixel = sweep.project(cam, np.array([[-3.05, -1.98, 0.]]))
    assert np.linalg.norm(pixel - [39,529]) < 13


def test_pan_tilt_zoom_recovers_silent_region_without_matches():
    rng = np.random.default_rng(132)
    original = rng.uniform([90,30], [610,402], (120,2))
    gt = sweep.homography([.048,-.17,.005,.875],1624.)
    cur = sweep.trans(gt, original) + rng.normal(0,.19,original.shape)
    cur[:3] += 10
    estimate = sweep.register(original,cur,1624.)
    far = np.array([[1042.,185.],[1058.,603.]])
    assert np.max(np.abs(sweep.trans(estimate,far)-sweep.trans(gt,far))) < 1.


def test_stabilize_pose_and_shuttle_have_distinct_input_scales():
    xy = np.array([[100.,320.],[730.,500.]])
    g = np.stack([sweep.homography([0.,r,0.,1.05],1624.) for r in (.174,.121)])
    moved = np.stack([sweep.trans(m, xy) for m in g])
    p = np.concatenate((moved, np.full((2,2,1), .83)), axis=-1)
    k, b = sweep.stabilize(g,p[:,None],p[:,0]/[2,2,1])
    for i in range(2):
        np.testing.assert_allclose(k[i,0,:,:2],xy*.5,atol=1e-5)
        np.testing.assert_allclose(b[i], [50.,160.,.83],atol=1e-5)
    np.testing.assert_allclose(k[...,2],.83)


def test_low_camera_uses_ankles_for_depth_and_preserves_lateral_hip_position():
    cam, *_ = sweep.calibrate()
    cam = np.diag([.5,.5,1.]) @ cam
    for forward in (-4.,4.):
        center = np.array([.9, forward])
        xyz = np.repeat([np.r_[center,.95]],17,axis=0)
        xyz[[5,6],2] = 1.44
        xyz[[15,16],2] = .122
        xyz[[15,16],0] += [-.3,.3]
        key = np.tile(np.c_[sweep.project(cam,xyz),np.ones(17)], (15,1,1))
        key[3:5,15:,1] -= 28
        key[8:10,15:,2] = .01
        key[8:10,15:,1] = 343.
        root = sweep.low_center(key,cam,near=forward<0)
        assert np.max(np.linalg.norm(root-center,axis=1)) < .25


def test_deep_flight_at_hip_camera_does_not_make_invalid_seeds():
    from supermimic.badminton.video_fit import initialize
    cam, *_ = sweep.calibrate()
    cam = np.diag([.5,.5,1.]) @ cam
    xyz = np.tile([1.1,-5.3,.95],(17,1))
    xyz[[5,6],2] = 1.44
    xyz[[15,16],2] = .122
    key = np.tile(np.c_[sweep.project(cam,xyz),np.ones(17)],(51,1,1))
    key[19:30,:,:2] = sweep.project(cam,xyz+[0.,0.,.385])
    marks = [dict(start=25,location='Lower Half',label='Jump Smash')]
    pred, _, _ = initialize(key,cam,True,marks,np.arange(len(key)),False)
    assert np.max(np.linalg.norm(pred[:,:2]-[-5.3,-1.1],axis=1)) < .3


def test_stabilized_color_gate_blocks_seated_official_and_sideline():
    def candidate(x, y, h):
        p = np.tile([float(x),float(y),.99],(17,1))
        p[5:7,1] -= h
        p[11:13,1] -= h*.62
        return p
    cand = dict(kp=np.array([candidate(x,y,h) for x,y,h in
                [(165,468,102),(396,507,106),(842,472,148),(-250,512,140),
                 (144,481,110),(836,471,145)]]),
                kits=np.array([[1.,0.],[.9,.01],[0.,.95],[.99,0.],[.98,0.],[0.,1.]]),
                slot=np.array([0,0,0,1,1,1]))
    pose = sweep.select(cand,np.repeat(np.eye(3)[None],2,axis=0))
    assert pose[0,0,11,0]==396
    assert pose[0,1,11,0]==842
    assert pose[1,0,:,2].max()==0
    assert pose[1,1,12,0]==836


def test_review_rejects_fixed_lights_and_unaligned_frames_and_supports_streaks():
    from supermimic.badminton.g1_sweep_track import review
    raw = np.tile([145.,87.,.98,.01],(458,1))
    raw[12,:2] = [310,150]
    raw[140,:2] = [277,140]
    maps = np.repeat(np.eye(3)[None],len(raw),axis=0)
    good = np.ones(len(raw),bool)
    good[140] = False
    shot,source = review(raw,maps,good)
    assert not np.any(shot[[13,140],2:])
    assert source[12]==1 and np.allclose(shot[12],raw[12])
    assert source[405]==0
    assert source[403]==2
    np.testing.assert_allclose(shot[403,:2],np.array([371.,94.])*640/610)
    assert np.all(raw[13,:2]==[145.,87.])


def test_terminal_is_a_prior_and_short_intervals_keep_training_pixels():
    from supermimic.badminton.g1_sweep_track import NODES, withheld
    labels = np.array([4,22,44,66,122,134,150,170,202,226,246,274,285,305,323,347,375,405,434])
    assert NODES.shape==(len(labels)+1,3)
    assert np.max(abs(NODES[:-1,0]-labels))<4.
    x = np.zeros((458,4))
    x[8:23,2] = .8
    x[124:127,2] = .9
    m = withheld(x)
    assert m[8:23].sum()>=2 and not m[124:127].any()
    assert np.all(x[m,2]>0)


def test_terminal_time_can_be_relaxed_only_for_an_explicitly_unseen_landing():
    from supermimic.badminton.g1_flightfit import terminal_time
    import pytest
    obs = dict(landing=np.array([-4.,2.,.013,13.]))
    src = dict(landing=obs['landing'].tolist())
    for doc in [{},dict(landing_observed=True)]:
        with pytest.raises(ValueError):
            terminal_time(src,obs,doc,.12)
        assert terminal_time(src,obs,doc,0.)==src['landing']
    doc = dict(landing_observed=False)
    late = terminal_time(src,obs,doc,.12)
    np.testing.assert_allclose(late,[-4,2,.013,13.12])
    assert src['landing'][3]==13.
    resumed = dict(landing=late,landing_observed=False,landing_delay_s=.12)
    assert terminal_time(resumed,obs,doc,0.)==late
    with pytest.raises(ValueError):
        terminal_time(resumed,obs,doc,.13)
    with pytest.raises(ValueError):
        terminal_time(dict(resumed,landing=[-5.,2.,.013,13.12]),obs,doc,0.)
    with pytest.raises(ValueError):
        terminal_time(dict(landing=late),obs,doc,0.)
    with pytest.raises(ValueError):
        terminal_time(src,obs,doc,-.1)
