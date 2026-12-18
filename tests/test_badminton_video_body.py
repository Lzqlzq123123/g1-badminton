import numpy as np
import torch


def test_segment_clearance_supports_spheres_parallel_and_crossing_bones():
    from supermimic.badminton.video_body import segments_sq
    a=torch.zeros(4,3)
    b=torch.tensor([[1.,0.,0.]]*4)
    c=torch.tensor([[.4,.2,0.],[.2,.3,0.],[1.5,0.,0.],[.6,.2,.3]])
    d=torch.tensor([[.4,-.5,0.],[2.,.3,0.],[1.5,0.,0.],[.6,-.2,.3]])
    torch.testing.assert_close(segments_sq(a,b,c,d),torch.tensor([0.,.09,.25,.09]))
    torch.testing.assert_close(segments_sq(c,d,a,b),torch.tensor([0.,.09,.25,.09]))


def test_stance_tracks_plant_transition_and_preserves_jump():
    from supermimic.badminton.video_body import stance
    foot=np.zeros((42,2,3))
    foot[0:15,1,0]=np.linspace(-1.,1.,15)
    foot[15:30,1,0]=1.
    foot[15:30,0,0]=np.linspace(0.,1.5,15)
    foot[30:,:,0]=foot[29,:,0]
    floor=np.zeros((42,2))
    floor[31:39]=.14
    on=stance(foot,floor)
    assert on[3:11,0].all() and not on[3:11,1].any()
    assert on[18:26,1].all() and not on[18:26,0].any()
    assert not on[31:39].any()


def test_racket_clearance_does_not_use_hard_coded_handedness():
    from supermimic.badminton.video_body import Body
    from supermimic.badminton.mimic_motor import build
    m,d,mot=build()
    r=Body(m,mot,'cpu')
    x=r.t(np.zeros((2,35)))
    x[:,2]=.77
    x[:,22]=.36
    x[:,29]=-.36
    xyz,rot=r.fk(x)
    for left in (True,False):
        gap=r.gap(xyz,rot,left)
        assert gap.shape[0]==2 and torch.isfinite(gap).all()
        assert gap.min()>-.00001

def test_arm_reseed_preserves_real_shoulder_elevation_and_wrist_side():
    import torch
    from supermimic.badminton.video_body import clear_elbows
    pose=torch.zeros(5,35)
    pose[:,21]=pose[:,28]=-2.55
    pose[:,22]=-.99
    pose[:,29]=1.60
    pose[:,30]=1.7
    pose[:,31]=-1.0
    result=clear_elbows(pose)
    torch.testing.assert_close(result[:,:22],pose[:,:22])
    torch.testing.assert_close(result[:,28],pose[:,28])
    assert (result[:,22]>.09).all() and (result[:,29]<-.09).all()
    assert (result[:,30].abs()<1.4).all() and (result[:,31]>-.85).all()
    assert torch.all(pose[:,29]>1.5)


def test_clamp_barrier_points_back_inside_physical_limits():
    import torch
    from supermimic.badminton.video_body import recovering_clip
    v=torch.tensor([[3.,-2.,.45]],requires_grad=True)
    q,barrier=recovering_clip(v,torch.full((3,),-1.),torch.ones(3))
    torch.testing.assert_close(q,torch.tensor([[1.,-1.,.45]]))
    barrier.backward()
    assert v.grad[0,0]>0. and v.grad[0,1]<0. and v.grad[0,2]==0.


def test_stride_penalty_separates_camera_depth_jitter_from_sustained_sprint_or_jump():
    from supermimic.badminton.video_body import stride_penalty
    q=torch.zeros(35,35,dtype=torch.float64)
    q[:,0]=torch.arange(35)*.20
    q[10:20,2]=.26
    q[12:23,11]=1.7
    assert stride_penalty(q)<1.e-6
    # The far-court back projection can jump several decimetres for a
    # single frame. Penalise that trajectory without altering the clock.
    y=q.clone()
    y[15,0]+=.35
    y.requires_grad_()
    loss=stride_penalty(y)
    assert loss>1.
    loss.backward()
    assert torch.isfinite(y.grad).all() and y.grad[15,0]>0.
    assert torch.count_nonzero(y.grad[:,2:])==0
    q[:,1]=torch.arange(35)*.32
    z=q.clone()
    z[:,:2]=torch.stack([-q[:,1],q[:,0]],dim=1)
    torch.testing.assert_close(stride_penalty(z),stride_penalty(q))
    assert stride_penalty(q)>1.
