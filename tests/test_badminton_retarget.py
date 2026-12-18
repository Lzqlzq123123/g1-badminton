import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch


def test_differentiable_kinematics_and_foot_floor_match_mujoco():
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.video_fit import Rig
    m,d,mot=build()
    r=Rig(m,mot)
    g=np.random.default_rng(18945)
    poses=g.normal(size=(6,35))*.55
    poses[:,:3]=[1.,.3,.73]
    x=torch.tensor(poses,dtype=torch.float32,requires_grad=True)
    xyz,rot=r.fk(x)
    clear=r.clearance(xyz,rot)
    for i,row in enumerate(poses):
        d.qpos[:3]=row[:3]
        d.qpos[3:7]=Rotation.from_euler('xyz',row[3:6]).as_quat(scalar_first=True)
        d.qpos[7:]=row[6:]
        mujoco.mj_forward(m,d)
        np.testing.assert_allclose(xyz[i].detach(),d.xpos[1:31],atol=3.e-6)
        np.testing.assert_allclose(rot[i].detach().reshape(30,9),d.xmat[1:31],atol=3.e-6)
        np.testing.assert_allclose(clear[i].detach(),mot.sole_clearance(d),atol=2.e-6)
    clear.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[:,6:18].abs().sum()>0.


def test_contact_mask_respects_uncertain_camera_samples():
    from supermimic.badminton.video_fit import usable
    k=np.ones((9,17,3))
    k[3,:,2]=0.
    k[5,11:13,:2]=[90.,90.]
    wide=np.ones(9,dtype=bool)
    wide[7]=False
    np.testing.assert_array_equal(usable(k,wide),[1,1,1,0,1,0,1,0,1])

def test_player_camera_space_is_not_scaled_about_net():
    from supermimic.badminton.video_fit import Rig,mapped
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.video_motion import project
    m,d,mot=build()
    r=Rig(m,mot)
    x=torch.zeros(2,35)
    x[:,2]=.77
    x[1,0]=-5.
    proxy=r.human(*r.fk(x)).detach().numpy()
    np.testing.assert_allclose(proxy[1,:,0]-proxy[0,:,0],-5.,atol=1e-5)
    p=np.array([[55.,12.,-3.,320.],[0.,-6.2,-54.8,213.6],[0.,.038,-.009,1.]])
    q=proxy[1].copy()
    expected=project(p,np.stack([-q[:,1],q[:,0],q[:,2]],axis=1))
    np.testing.assert_allclose(mapped(r.t(p),r.t(q)).numpy(),expected,atol=7.e-5)
