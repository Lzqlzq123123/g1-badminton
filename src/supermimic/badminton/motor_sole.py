"""Bilateral heel and forefoot feedback for the free-base G1 motor policy.

The geometry consists of spherical ends of the seven sole capsules. Location
and speed are derived exclusively from measured joint angles and velocities.
No measured state from the next physics step is used to select the action.
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch


RADIUS=.01
WIDTH=2*3*13


class Sole:
    def __init__(self,m,capsules,device):
        # The centre capsule extends furthest back. Use the medial and
        # lateral front endpoints separately to expose foot roll.
        caps=np.asarray(capsules)
        if caps.shape!=(2,7):
            raise ValueError('Expected seven G1 sole capsules per foot')
        g=caps[:,[3,1,5]]
        if (not np.all(m.geom_type[g]==mujoco.mjtGeom.mjGEOM_CAPSULE)
                or not np.allclose(m.geom_size[g,0],RADIUS)):
            raise ValueError('Unexpected G1 sole geometry')
        d=mujoco.MjData(m)
        d.qpos[:7]=[0.,0.,0.,1.,0.,0.,0.]
        mujoco.mj_fwdPosition(m,d)
        paths=[]
        for row in g:
            body=int(m.geom_bodyid[row[0]])
            if np.any(m.geom_bodyid[row]!=body):
                raise ValueError('The three sole markers must share one ankle')
            joints=[]
            while body:
                start=int(m.body_jntadr[body])
                for j in reversed(range(start,start+int(m.body_jntnum[body]))):
                    if j==0 and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE:
                        continue
                    if m.jnt_type[j]!=mujoco.mjtJoint.mjJNT_HINGE:
                        raise ValueError('Only revolute leg joints are supported')
                    joints.append(j)
                body=int(m.body_parentid[body])
            if len(joints)!=6:
                raise ValueError('Expected six actuated joints per leg')
            paths.append(joints)
        order=np.array(paths).T
        self.qid=torch.as_tensor(m.jnt_qposadr[order].flatten(),dtype=torch.long,device=device)
        self.vid=torch.as_tensor(m.jnt_dofadr[order].flatten(),dtype=torch.long,device=device)
        def vector(x):
            return torch.tensor(x,device=device,dtype=torch.float32)
        self.zero=vector(d.qpos[m.jnt_qposadr[order]].flatten())
        self.axes=vector(d.xaxis[order][:,:,None,:]).unbind()
        self.pivots=vector(d.xanchor[order][:,:,None,:]).unbind()
        unit=d.geom_xmat[g].reshape(2,3,3,3)[...,2]
        self.initial=vector(d.geom_xpos[g]+unit*(m.geom_size[g,1]*[1.,-1.,-1.])[...,None])

    def state(self,q,v):
        from mjlab.utils.lab_api.math import quat_apply
        a=(q.index_select(1,self.qid)-self.zero).reshape(-1,6,2,1,1)
        rate=v.index_select(1,self.vid).reshape(-1,6,2,1,1)
        sine=a.sin()
        versine=1.-a.cos()
        p=self.initial.expand(len(q),-1,-1,-1)
        u=torch.zeros_like(p)
        for j,(axis,pivot) in enumerate(zip(self.axes,self.pivots,strict=True)):
            r=torch.cat([p-pivot,u],dim=2)
            cross=torch.linalg.cross(axis[None],r)
            r=r+sine[:,j]*cross+versine[:,j]*torch.linalg.cross(axis[None],cross)
            arm,u=r.split(3,dim=2)
            p=arm+pivot
            u=u+rate[:,j]*torch.linalg.cross(axis[None],arm)
        u=u+torch.linalg.cross(v[:,None,None,3:6],p)
        att=q[:,None,None,3:7].expand(-1,2,3,-1)
        return torch.cat([q[:,None,None,:3]+quat_apply(att,p),
                          v[:,None,None,:3]+quat_apply(att,u)],-1)


def features(q,actual,goals,frame,last):
    """Location error, absolute slip, speed error and landing preview in body axes."""
    from mjlab.utils.lab_api.math import quat_apply_inverse
    current=goals[frame]
    delta=current-actual
    xyz=torch.stack([5.*delta[...,:3],.42*actual[...,3:],.53*delta[...,3:]],dim=3)
    local=quat_apply_inverse(q[:,None,None,None,3:7].expand(-1,2,3,3,-1),xyz)
    z=torch.stack([actual[...,2],current[...,2],goals[torch.minimum(frame+3,last[frame]),:,:,2],
                   goals[torch.minimum(frame+8,last[frame]),:,:,2]],-1)
    return torch.cat([local.flatten(3),(z-RADIUS)*16.],-1).flatten(1).clamp(-5.,5.)


def credit(actual,goal):
    """Weight planted markers more, and avoid rewarding a low swing foot.

    For a toe pivot only the endpoints close to the surface with little
    horizontal velocity are expected to stick. During a leap the continuous
    tracking terms still reward lifting both feet to the commanded height.
    """
    delta=actual-goal
    ground=((.062-goal[...,2])/.042).clamp(0.,1.)
    quiet=1./(1.+goal[...,3:5].square().sum(-1)/.42**2)
    support=ground*quiet
    xy=delta[...,:2].square().sum(-1)
    z=delta[...,2].square()
    dv=delta[...,3:].square().sum(-1)
    slip=actual[...,3:5].square().sum(-1)
    height=(actual[...,2]-RADIUS).square()
    grip=1./(1.+slip/.56**2+height/.022**2)
    pose=1./(1.+xy/.18**2+z/.057**2)
    speed=1./(1.+dv/1.9**2)
    # Compare the same marker identity. A swapped stance cannot get the
    # same score by landing the opposite foot at the right time.
    reward=.43*pose+.26*speed+.31*torch.lerp(pose,grip,support)
    return reward.mean((1,2))
