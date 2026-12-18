import numpy as np


def test_no_gap_or_teleport_repaired_across_camera_cut():
    from supermimic.badminton.video_motion import track_sections
    t=np.array([0,1,2,4,5,17,18,19,20,21,22,23,24,25])
    kp=np.zeros((len(t),17,3))
    kp[:,:,2]=1
    kp[9:,:,0]=80
    groups=track_sections(t,kp,25,min_time=.08)
    assert [t[g].tolist() for g in groups]==[t[:5].tolist(),t[5:9].tolist(),t[9:].tolist()]


def test_camera_reconstruction_maps_height_floor_and_court():
    from supermimic.badminton.video_motion import project,unproject,projection
    # Pinhole camera looking down from behind the near baseline.
    f=640.
    k=np.array([[f,0.,320],[0.,f,180.],[0.,0.,1.]])
    r=np.array([[1,0,0],[0,-.6,-.8],[0,.8,-.6]])
    p=k@np.column_stack((r,[0.,0.,17.]))
    h=p[:,[0,1,3]]/17.
    q=projection(h)
    xyz=np.array([[2.,3.,.35],[-1.,-.25,.72],[1.2,.9,1.1]])
    np.testing.assert_allclose(project(q,xyz),project(p,xyz),atol=1e-4)
    np.testing.assert_allclose(unproject(q,project(q,xyz),xyz[:,2]),xyz[:,:2],atol=1e-5)

def test_segments_start_at_serves_and_do_not_cross_an_unmarked_gap():
    from supermimic.badminton.video_motion import segments
    labels=[dict(start=100,end=102,label='Flat Serve',location='Upper Half'),
            dict(start=102,end=115,label='Net Shot Return of Serve',location='Lower Half'),
            dict(start=116,end=135,label='High Serve',location='Lower Half'),
            dict(start=333,end=349,label='Jump Smash',location='Upper Half')]
    groups=segments(labels)
    assert list(map(len,groups))==[2,1,1]
    assert [k['row'] for g in groups for k in g]==list(range(4))


def test_trajectory_fit_does_not_mix_samples_between_rallies():
    from supermimic.badminton.video_motion import unique_track
    frames=np.arange(220,250)
    kp=np.zeros((len(frames),17,3))
    kp[...,2]=1.
    kp[...,0]=frames[:,None]
    kp[14,11,:]=0.
    dims=unique_track(frames,kp)
    assert dims[14,11,0]==234
    assert dims[14,11,2]<.35
    assert np.min(dims[13,11])>=0

def test_shuttle_peak_has_subpixel_location_and_ambiguity_metric():
    from supermimic.badminton.video_motion import heat_features
    h=np.zeros((288,512),np.float32)
    h[148:151,236:239]=.87
    h[32:35,62:65]=.2
    x,y,pr,other=heat_features(h)
    np.testing.assert_allclose([x,y],[296.375,186.375],atol=.01)
    assert .84<pr<.89 and .18<other<.21
    assert heat_features(np.zeros_like(h))==(-1.,-1.,0.,0.)

def test_reject_seated_spectators_and_intersecting_person_tracks():
    from supermimic.badminton.video_motion import admissible
    kp=np.zeros((17,3))
    kp[5:7,1]=80
    kp[11:13,1]=103
    kp[15:17,1]=138
    kp[:,2]=.90
    assert admissible(kp,1)
    assert not admissible(kp,0)
    kp[15:17,1]=103
    kp[15:17,2]=.02
    assert not admissible(kp,1)

def test_far_athlete_under_low_camera_uses_the_calibrated_net_line():
    from supermimic.badminton.video_motion import admissible
    xy=np.ones((17,3))
    xy[15:17,1]=[233.,225.]
    xy[5:7,1]=174.
    assert not admissible(xy,1)
    assert admissible(xy,1,net_level=250.)
    xy[15:17,1]=286.
    assert not admissible(xy,1,net_level=250.)
    assert admissible(xy,0,net_level=250.)
