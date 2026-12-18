import numpy as np
import pytest


def test_switches_follow_visible_kits_without_assuming_every_rally_is_full_court():
    cv2=pytest.importorskip('cv2')
    from supermimic.badminton.world_video import assignment
    # Positive red over yellow score and negative for yellow over red.
    colors=np.tile([.64,-.39],(12,1))
    colors[2:4]=np.nan
    assert assignment(colors)==0
    assert assignment(-colors)==1
    assert assignment(np.zeros((9,2))) is None
    assert assignment(abs(colors)) is None
    assert assignment(np.vstack([colors,-colors])) is None


def test_mobile_end_camera_requires_inner_lines_and_accepts_pan():
    cv2=pytest.importorskip('cv2')
    from supermimic.badminton.footwork_data import WORLD,INNER
    from supermimic.badminton.world_video import calibrate_end
    c=np.float32([[221,134],[424,134],[575,342],[70,342]])
    mat=cv2.getPerspectiveTransform(WORLD,c)
    frame=np.full((360,640),71,np.uint8)
    cv2.polylines(frame,[c.astype(np.int32)],True,230,2)
    assert calibrate_end(frame) is None
    inside=cv2.perspectiveTransform(INNER.reshape(-1,1,2),mat).reshape(-1,2,2)
    for a,b in np.rint(inside).astype(int):
        cv2.line(frame,tuple(a),tuple(b),225,2)
    result=calibrate_end(frame)
    assert result is not None
    assert abs(result[1]-c).max()<4.
    assert calibrate_end(np.zeros_like(frame)) is None

def test_camera_coordinates_are_stabilized_without_changing_confidences():
    pytest.importorskip('cv2')
    from supermimic.badminton.world_video import compensate
    x=np.array([[[10.,42.,.9],[8.,12.,.2]],[[199.,30.,.3],[9.,12.,.6]]])
    before=x.copy()
    H=np.array([[[1.,0.,5.],[0.,1.,-4.]],[[1.,0.,0.],[0.,1.,.5]]])
    y=compensate(x,H,np.array([True,False]))
    np.testing.assert_allclose(y[0],[[5.,46.,.9],[3.,16.,.2]])
    np.testing.assert_array_equal(y[1,:,2],0.)
    np.testing.assert_array_equal(x,before)

def test_panning_shuttle_is_recovered_behind_confident_advertisement():
    from supermimic.badminton.world_shuttle import select
    n=53
    t=np.arange(n)
    noisy=np.zeros((n,4,3))
    noisy[:,0]=np.stack([490.+np.cos(t)*.4,148.+np.sin(t)*.6,np.full(n,.79)],axis=-1)
    actual=np.stack([200.+t*2,163.-8*t+.16*t**2,np.full(n,.56)],axis=-1)
    noisy[:,1]=actual
    noisy[17:19,1]=0.
    noisy[20:26,2]=np.stack([122.+t[:6]*2,160.-t[:6]*4,np.full(6,.31)],axis=-1)
    source=noisy.copy()
    x=select(noisy)
    np.testing.assert_array_equal(noisy,source)
    good=(t<17)|(t>=19)
    np.testing.assert_allclose(x[good,:2],actual[good,:2])
    assert np.all(x[17:19,2:]==0.)
    assert np.all(x[good,2]>=.5)


def test_late_second_peak_keeps_true_coordinates_without_repeated_local_maximum():
    from supermimic.badminton.world_shuttle import peaks
    h=np.zeros((288,512),np.float32)
    h[56,140]=.71
    h[56,141]=.7
    h[22,165]=.42
    p=peaks(h,4)
    assert p.shape==(4,3)
    np.testing.assert_allclose(p[1],[165.5*1.25-.5,22.5*1.25-.5,.42],atol=1.e-4)
    assert p[0,2]>.7 and np.all(p[2:,2]==0.)

def test_shadowed_white_training_jersey_does_not_accept_red_green_or_black():
    pytest.importorskip('cv2')
    pytest.importorskip('ultralytics')
    from supermimic.scripts.extract_additional_badminton_pose import shirt_fraction
    points=np.zeros((17,3))
    points[[5,6,11,12],:2]=[[7,6],[21,6],[9,20],[20,20]]
    def ratio(color):
        img=np.full((32,32,3),np.asarray(color,np.uint8),np.uint8)
        return shirt_fraction(img,points,'neutral')
    assert ratio([103,104,107])>.95
    for c in ([18,42,147],[59,155,90],[38,34,35]):
        assert ratio(c)<.01
