import numpy as np
import torch


def test_strike_pins_preserve_hit_pose_and_face_speed_on_nonuniform_mesh():
    from supermimic.badminton.video_refine import pins,derive,mesh
    t,idx=mesh(3.,np.array([.15342,1.988]),100)
    assert t[idx].tolist()==[.15342,1.988]
    assert np.min(np.diff(t))>.009
    x=torch.randn(len(t),35)
    x[:,0]=0.
    q=torch.zeros(2,35)
    jac=torch.ones_like(q)
    jac[:,6:18]=0.
    jac[:,28:]=0.
    jac[:,:6]=0.
    want=torch.tensor([24.,-11.])
    adjust=pins(t,idx,q,jac,want,True)
    changed=adjust(x)
    v,_=derive(changed,torch.tensor(np.diff(t),dtype=x.dtype))
    torch.testing.assert_close(changed[idx,18:28],q[:,18:28],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(changed[idx,6:18],x[idx,6:18])
    torch.testing.assert_close((v[idx]*jac).sum(1),want,atol=.0004,rtol=1.e-5)


def test_derivatives_are_exact_for_quadratic_trajectories():
    from supermimic.badminton.video_refine import derive
    t=torch.tensor([0.,.2,.5,1.2,1.5,1.9],dtype=torch.float64)
    v,a=derive((2.*t*t+3.*t+2.)[:,None],torch.diff(t))
    torch.testing.assert_close(v[1:-1,0],4*t[1:-1]+3.)
    torch.testing.assert_close(a[1:-1,0],torch.full_like(t[1:-1],4.))
