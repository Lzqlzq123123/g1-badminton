import numpy as np


def test_swing_error_separates_velocity_plane_and_angular_error():
    from supermimic.badminton.motor_assay import difference
    hit=dict(normal=[1.,0.,0.],point=[1.,0.,1.],face=[3.,1.,0.])
    d=difference(hit,np.array([.983,0.,1.]),np.array([-1.,0.,0.]),np.array([3.,0.,0.]))
    assert abs(d['miss_m'])<1.e-8
    assert abs(d['angle_deg'])<1.e-8
    assert abs(d['normal_error_mps'])<1.e-8
    d=difference(hit,np.array([1.,.2,1.]),np.array([0.,1.,0.]),np.array([1.,0.,0.]))
    assert d['miss_m']>.16
    assert d['angle_deg']==90.


def test_reconstruction_recovers_pose_around_angle_wrap():
    from supermimic.badminton.motor_assay import render_pose
    from supermimic.badminton.video_grip import cartesian
    x=np.zeros((24,35))
    x[:,5]=np.linspace(2.9,3.6,24)
    q=np.array([cartesian(a) for a in x])
    q[14:,3:7]*=-1
    restored=render_pose(q)
    np.testing.assert_allclose(restored,x,atol=1.e-10)
