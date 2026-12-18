"""Feedback for a freely moving G1 racket in the motor tracking policy.

The sensor uses only current proprioception. Preview targets are requested
robot poses from one imitation clip, never future flight observations.
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch


STEPS=(0,1,3,6,11,19,30)
WIDTH=9+len(STEPS)*13


class Face:
    """Exact serial-chain kinematics on the same device as the policy."""
    def __init__(self,m,device):
        d=mujoco.MjData(m)
        d.qpos[:7]=[0.,0.,0.,1.,0.,0.,0.]
        mujoco.mj_fwdPosition(m,d)
        site=m.site('near/sweet_spot').id
        body=int(m.site_bodyid[site])
        path=[]
        while body:
            first=int(m.body_jntadr[body])
            for joint in reversed(range(first,first+int(m.body_jntnum[body]))):
                if joint==0 and m.jnt_type[joint]==mujoco.mjtJoint.mjJNT_FREE:
                    continue
                if m.jnt_type[joint]!=mujoco.mjtJoint.mjJNT_HINGE:
                    raise ValueError('Racket sensor expects a free pelvis and hinge joints')
                path.append(joint)
            body=int(m.body_parentid[body])
        if not path:
            raise ValueError('No actuated grip chain')
        def tensor(x):
            return torch.tensor(x,dtype=torch.float32,device=device)
        self.qid=torch.as_tensor(m.jnt_qposadr[path],device=device,dtype=torch.long)
        self.vid=torch.as_tensor(m.jnt_dofadr[path],device=device,dtype=torch.long)
        self.zero=tensor(d.qpos[m.jnt_qposadr[path]])
        self.axes=tensor(d.xaxis[path]).unbind()
        self.pivots=tensor(d.xanchor[path]).unbind()
        self.point=tensor(d.site_xpos[site])
        self.normal=tensor(d.site_xmat[site].reshape(3,3)[:,2])
        self.steps=torch.tensor(STEPS,device=device,dtype=torch.long)

    def state(self,q,v):
        """Position, face axis and velocity in world coordinates including waist twist."""
        from mjlab.utils.lab_api.math import quat_apply
        angle=q.index_select(1,self.qid)-self.zero
        rate=v.index_select(1,self.vid).unsqueeze(-1)
        sine=torch.sin(angle).unsqueeze(-1)
        versine=(1.-torch.cos(angle)).unsqueeze(-1)
        p=self.point.expand(len(q),3)
        n=self.normal.expand_as(p)
        u=torch.zeros_like(p)
        # Apply rotations about home-frame pivots from the wrist towards
        # the root. The derivative includes angular motion of every hinge.
        for j,(axis,pivot) in enumerate(zip(self.axes,self.pivots,strict=True)):
            values=torch.stack((p-pivot,n,u),dim=1)
            cross=torch.linalg.cross(axis[None,None,:],values)
            rotated=values+sine[:,j:j+1]*cross+versine[:,j:j+1]*torch.linalg.cross(
                axis[None,None,:],cross)
            arm,n,u=rotated.unbind(1)
            p=arm+pivot
            u=u+rate[:,j]*torch.linalg.cross(axis[None,:],arm)
        u=u+torch.linalg.cross(v[:,3:6],p)
        a=q[:,3:7]
        return q[:,:3]+quat_apply(a,p),quat_apply(a,n),v[:,:3]+quat_apply(a,u)


def targets(spot,normal,activity):
    """Finite differences must be computed before joining clips."""
    speed=torch.gradient(spot,spacing=.02,dim=0)[0]
    return torch.cat((spot,normal,speed,activity[:,None]),dim=1)


def preview(q,reading,ref,frame,last,steps):
    from mjlab.utils.lab_api.math import quat_apply_inverse
    p,n,u=reading
    idx=torch.minimum(frame[:,None]+steps,last[frame,None])
    future=ref[idx]
    xyz=future[:,:,:3]-p[:,None,:]
    axis=future[:,:,3:6]
    velocity=future[:,:,6:9]
    scale=.25+.058*(idx-frame[:,None]).unsqueeze(-1)
    base=torch.stack((p-q[:,:3],n,u*.09),1)
    xyz_local=torch.cat((base,xyz/scale,axis,velocity*.09),1)
    a=q[:,None,3:7].expand(*xyz_local.shape[:-1],4)
    local=quat_apply_inverse(a,xyz_local)
    project=lambda x:(x*n[:,None,:]).sum(-1,keepdim=True)
    scalar=torch.cat((project(xyz)/scale,project(axis),project(velocity-u[:,None,:])*.1,
                      future[:,:,9:]),2)
    return torch.cat((local.flatten(1),scalar.flatten(1)),1).clamp(-5.,5.)


def credit(p,n,u,target,axis,speed,activity):
    """Dense racket-space alignment with extra weight during active swings."""
    error=(p-target).square().sum(-1)
    close=1./(1.+error/.145**2)
    rough=1./(1.+error/.41**2)
    face=(n*axis).sum(-1).clamp(-1.,1.)
    square=1./(1.+(1.-face)*11.)
    scale=1.35+.39*speed.norm(dim=1)
    match=1./(1.+(u-speed).square().sum(-1)/scale.square())
    directed=((u*speed).sum(-1)/(2.+u.norm(dim=1)*speed.norm(dim=1))).clamp(-1.,1.)
    return (.24+.76*activity)*(.30*rough+.33*close+.24*square+.28*close*square+
                                 .26*match+.09*directed)

def arm_jacobian(m,d,hand):
    """Linearize sweet spot and string normal w.r.t. the seven active hinges."""
    j=6+{'left':15,'right':22}[hand]
    site=m.site('near/sweet_spot').id
    jp,jr=np.empty((2,3,m.nv))
    mujoco.mj_jacSite(m,d,jp,jr,site)
    normal=d.site_xmat[site].reshape(3,3)[:,2]
    return np.vstack((jp[:,j:j+7],np.cross(jr[:,j:j+7].T,normal).T))


def damped_inverse(jac):
    """Reference posture gains. Rotation about the normal is unobserved."""
    jac=np.asarray(jac,dtype=np.float64)
    if jac.ndim!=3 or jac.shape[1:]!=(6,7) or not np.isfinite(jac).all():
        raise ValueError('Expected finite arm Jacobians')
    # A radian of face orientation error is weighted as 23 cm of travel.
    weight=np.array([1.,1.,1.,.23,.23,.23])
    a=weight[None,:,None]*jac
    b=a@a.transpose(0,2,1)+.18**2*np.eye(6)
    return np.linalg.solve(b,a).transpose(0,2,1)*weight


def servo(inverse,reading,goal,hand,gain):
    """Add bounded task-space feedback to motor targets only, in radians."""
    if not 0.<=gain<=1.5:
        raise ValueError('Invalid task-space gain')
    j={'left':15,'right':22}[hand]
    p,n,u=reading
    error=goal[:,:3]-p+.021*(goal[:,6:9]-u).clamp(-6.,6.)
    axis=goal[:,3:6]-n
    delta=torch.bmm(inverse,torch.cat((error,axis),dim=1).unsqueeze(-1)).squeeze(-1)
    activity=goal[:,9:10].clamp(0.,1.)
    shift=.32*torch.tanh(delta*(gain/.32)*(.58+.42*activity))
    return torch.nn.functional.pad(shift,(j,29-j-7))
