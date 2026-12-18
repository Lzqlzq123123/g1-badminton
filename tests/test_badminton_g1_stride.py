"""A video pace update must have compatible position and velocity goals."""
import numpy as np
import pytest


def straight():
    f=np.arange(76)*.04
    t=np.arange(301)*.01
    q=np.zeros((len(t),36))
    q[:,2]=.78
    q[:,3]=1.
    v=np.zeros((len(t),35))
    q[:,0]=1.37*t
    v[:,0]=1.37
    ref=np.column_stack([1.37*f,np.zeros(len(f))])
    return t,q,v,f,ref,np.ones(len(f),bool)


def test_integrated_pace_anticipates_stopping_without_post_run_drift():
    from supermimic.badminton.g1_stride import integrate
    t,q,v,f,ref,ok=straight()
    # Extra displacement on the approach, followed by deceleration.
    ref[:,0]+=.37*np.exp(-((f-1.55)/.20)**2)
    target,speed=integrate(t,q,v,f,ref,ok,1.16)
    assert .1<np.max(target[:,0]-q[:,0])<.265
    assert np.max(speed[t<1.56,0])>2.1
    assert np.min(speed[t>1.56,0])<.81
    assert np.max(np.abs((target-q)[t>2.8]))<.003
    np.testing.assert_allclose(np.gradient(target[:,0],t),speed[:,0],atol=.025)
    for x,y in [(target,q),(speed,v)]:
        np.testing.assert_array_equal(x[:,1:],y[:,1:])
        np.testing.assert_array_equal(x[[0,-1]],y[[0,-1]])


def test_stride_cannot_cross_missing_frames_or_moves_at_rest():
    from supermimic.badminton.g1_stride import integrate
    t,q,v,f,ref,ok=straight()
    ok[(f>.9)&(f<1.3)]=False
    ref[~ok]=np.nan
    ref[f>1.4,0]+=.31*np.sin((f[f>1.4]-1.4)*6.)
    y,z=integrate(t,q,v,f,ref,ok,1.)
    assert np.isfinite(y).all() and np.isfinite(z).all()
    np.testing.assert_allclose(y[t<=1.3],q[t<=1.3],atol=1.e-10)
    np.testing.assert_allclose(z[t<=1.3],v[t<=1.3],atol=1.e-10)
    assert np.max(np.abs(y[t>1.5]-q[t>1.5]))>.06
    q[:,0]=0.
    v[:]=0.
    ref[ok]=[.1,.3]
    y,z=integrate(t,q,v,f,ref,ok,1.)
    np.testing.assert_array_equal(q,y)
    np.testing.assert_array_equal(v,z)


def test_two_dimensional_extremes_are_bounded_and_do_not_move_the_reference():
    from supermimic.badminton.g1_stride import integrate
    t,q,v,f,ref,ok=straight()
    ref+=np.column_stack([np.cos(f*7),np.sin(f*7)])*6.
    old=q.copy()
    y,z=integrate(t,q,v,f,ref,ok,2.)
    assert np.linalg.norm(y[:,:2]-q[:,:2],axis=1).max()<=.26501
    assert np.linalg.norm(z[:,:2]-v[:,:2],axis=1).max()<=2.401
    np.testing.assert_array_equal(q,old)
    with pytest.raises(ValueError):
        integrate(t,q,v,f,ref,ok,.0)
    with pytest.raises(ValueError):
        integrate(t,q,v,f,ref,np.zeros_like(ok),1.)
    with pytest.raises(ValueError):
        integrate(t,q,v,f+.00011*f,ref,ok,1.)


def test_integrated_pace_retains_more_fast_displacement_than_independent_local_targets():
    from supermimic.badminton.g1_stride import integrate
    from supermimic.badminton.g1_running import compare,adjust
    t,q,v,f,ref,ok=straight()
    ref[:,0]+=.49*np.exp(-((f-1.55)/.22)**2)
    base=compare(f,ref,q[::4,:2],ok)
    old,_=adjust(t,q,v,f,ref,ok,1.)
    y,z=integrate(t,q,v,f,ref,ok,1.)
    before=compare(f,ref,old[::4,:2],ok)
    after=compare(f,ref,y[::4,:2],ok)
    fast=base[:,2]>2.5
    assert fast.sum()>2
    assert after[fast,4].mean()>before[fast,4].mean()+.12
    assert after[fast,4].mean()>base[fast,4].mean()+.7
