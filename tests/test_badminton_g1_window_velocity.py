"""Exact 240 ms displacement residuals inside a forward motor solve."""
import numpy as np
import pytest

from supermimic.badminton.g1_running import WindowVelocity


def example():
    t=np.linspace(0.,1.,100)
    frames=np.arange(26)*.04
    ref=np.stack((3.2*frames,-.79*frames),1)
    visible=np.ones(len(frames),bool)
    return t,frames,ref,visible


def test_no_cost_at_right_speed_or_on_missing_window():
    t,f,r,ok=example()
    x=np.zeros((len(t),71))
    full=WindowVelocity(t,f,r,ok,1.6)
    assert full(0,x).sum()>0.
    x[:,0]=3.2*t+2.
    x[:,1]=-.79*t-1.
    assert full(0,x).max()<1.e-16
    assert full(12,x[12:20]).sum()==0.
    ok[::6]=False
    r[~ok]=np.nan
    blank=WindowVelocity(t,f,r,ok,1.6)
    assert blank(0,x*0.).sum()==0.
    for w in (0.,-1.,9.,np.nan):
        with pytest.raises(ValueError):
            WindowVelocity(t,f,r,ok,w)


def test_interpolated_overlapping_window_derivative_and_bound():
    t,f,r,ok=example()
    layer=WindowVelocity(t,f,r,ok,2.4)
    rng=np.random.default_rng(23)
    a,b=6,90
    x=rng.normal(0.,.25,size=(b-a,71))
    H=np.zeros((len(x),99,99))
    g=np.zeros((len(x),99))
    base=layer(a,x,H,g).sum()
    np.testing.assert_allclose(g.sum(0),0.,atol=1.e-10)
    assert not g[:,2:].any() and np.all(H[:,0,0]>=0.)
    for _ in range(8):
        d=rng.normal(size=x.shape)
        z=layer(a,np.stack([x+1.e-6*d,x-1.e-6*d])).sum(-1)
        dot=(g[:,:2]*d[:,:2]).sum()
        np.testing.assert_allclose((z[0]-z[1])/4.e-6,dot,rtol=1.e-6)
        bound=np.einsum('ti,tij,tj',d[:,:2],H[:,:2,:2],d[:,:2])
        assert layer(a,x+d).sum()<=base+2.*dot+bound+1.e-7
