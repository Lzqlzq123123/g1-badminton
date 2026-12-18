import numpy as np
from scipy.spatial.transform import Rotation


def test_grip_jacobian_matches_site_position_normal_and_root_rates():
    from supermimic.badminton.video_grip import Grip
    for left in (False,True):
        g=Grip(left)
        x=np.random.default_rng(55).normal(size=35)*.15
        x[2]=.75
        x[5]=1.4
        v=np.random.default_rng(4618).normal(size=35)
        for sign in (-1.,1.):
            p,n,P,N=g.jacobian(x,sign)
            pt,nt=g.at(x+v*1.e-6,sign)
            np.testing.assert_allclose((pt-p)/1.e-6,P@v,atol=2e-5)
            np.testing.assert_allclose((nt-n)/1.e-6,N@v,atol=2e-5)
            np.testing.assert_allclose(np.linalg.norm(n),1.)


def test_online_grip_reaches_a_perturbed_arrival_without_moving_the_base():
    from supermimic.badminton.video_grip import Grip
    g=Grip(True)
    x=np.zeros(35)
    x[2]=.73
    x[21:28]=[-1.34,.57,-.48,1.2,-.5,.25,.5]
    x[18:21]=[.35,.15,-.26]
    q=x.copy()
    q[21]+=.05
    q[25]-=.12
    target,n=g.at(q,1.)
    new=g.aim(x,target,n,1.)
    assert np.array_equal(x[:18],new[:18])
    assert np.array_equal(x[28:],new[28:])
    p,normal=g.at(new,1.)
    np.testing.assert_allclose(p,target,atol=1.e-9)
    np.testing.assert_allclose(normal,n,atol=1.e-9)
    requested=16.1
    speed=g.swing(new,np.zeros_like(new),n,requested)
    _,_,J,_=g.jacobian(new,1.)
    np.testing.assert_allclose(n@J@speed,requested,atol=1.e-8)
    assert (abs(speed[g.index])<=g.limit).all()


def test_grip_solve_can_release_a_saturated_waist_axis_with_the_arm():
    from supermimic.badminton.video_grip import Grip
    g=Grip(True)
    x=np.zeros(35)
    x[:6]=[6.040347,1.031732,.783128,-.040809,-.019186,4.037628]
    x[g.index]=[-1.029296,.484,.462633,-3.013228,.950444,.336269,1.405099,.572522,1.022651,-.020246]
    p=np.array([5.79128408,1.13987792,1.94154727])
    n=np.array([-.9199365,-.28410675,.27018546])
    n/=np.linalg.norm(n)
    y=g.aim(x,p,n,-1.)
    np.testing.assert_array_equal(y[:18],x[:18])
    np.testing.assert_array_equal(y[28:],x[28:])
    assert np.all((y[g.index]<g.upper)&(y[g.index]>g.lower))
    np.testing.assert_allclose(g.at(y,-1.),(p,n),atol=1.e-10,rtol=0.)
