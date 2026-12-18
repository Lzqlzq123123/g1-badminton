import numpy as np
import torch


def sprint():
    t=np.arange(110)*.02
    mass=np.column_stack((3.*t,1.5*t,np.full_like(t,.76)))
    return mass,np.zeros((len(t),8))


def test_mass_targets_keep_direction_across_court_side_swaps_and_have_no_end_spike():
    from supermimic.badminton.motor_momentum import goals
    x,f=sprint()
    g=goals(x,f)
    mirrored=goals(x*np.array([-1.,-1.,1.]),f)
    assert np.isfinite(g).all()
    np.testing.assert_allclose(g[9:-9,3:5],np.broadcast_to([3.,1.5],(92,2)),atol=.001)
    np.testing.assert_allclose(mirrored[:,3:5],-g[:,3:5],atol=.0001)
    assert np.linalg.norm(g[:,3:5],axis=1).max()<3.37
    one=goals(np.full((12,3),45.),np.zeros((12,8)))
    assert np.max(abs(one[:,3:5]))<1.e-5


def test_running_momentum_values_direction_progress_and_braking():
    from supermimic.badminton.motor_momentum import goals,credit
    x,f=sprint()
    g=torch.tensor(goals(x,f)[42:43]).expand(4,-1)
    p=g[:,:3].clone()
    v=g[:,3:6].clone()
    v[1]=0.
    v[2]*=-1.
    p[3,:2]-=.7
    y=credit(p,p-.02*v,torch.zeros((4,3)),g)
    assert y[0]>y[1]>y[2]
    assert y[0]>y[3]
    g=torch.tensor(goals(np.tile(x[0],(110,1)),f)[0:4])
    p=g[:,:3]
    assert credit(p,p,torch.zeros((4,3)),g)[0]>credit(p,p-.02*v,torch.zeros((4,3)),g)[0]


def test_momentum_requires_two_feet_and_rising_mass_for_a_jump():
    from supermimic.badminton.motor_momentum import goals,credit
    x,phase=sprint()
    x[:,:2]=0.
    phase[40,[0,3,4,5,7]]=[1.,1.,.76,2.4,.24]
    phase[52,[1,3,4,5,6]]=[1.,1.,1.,0.,.16]
    g=torch.tensor(goals(x,phase))
    lift=g[40:41].expand(3,-1)
    p=lift[:,:3]
    v=lift[:,3:6].clone()
    assert v[0,2]>2.
    v[1]*=0.
    soles=torch.tensor([[0.,0.,.25],[0.,0.,.25],[0.,.15,.25]])
    y=credit(p,p-.02*v,soles,lift)
    assert y[0]>y[1] and y[0]>y[2]
    peak=g[52:53].expand(3,-1)
    p=peak[:,:3].clone()
    p[2,2]-=.24
    feet=torch.tensor([[.16,.16,.30],[.16,0.,.3],[.16,.16,.3]])
    y=credit(p,p,feet,peak)
    assert y[0]>y[1] and y[0]>y[2]
