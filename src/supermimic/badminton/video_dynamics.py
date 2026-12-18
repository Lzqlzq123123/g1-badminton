"""Differentiable G1 inverse dynamics for contact-constrained reference fitting.

Equivalent to mj_rne with the 85 gram racket. The first six outputs are
the requisite floating-base wrench, *not* actuation applied at the pelvis.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .video_body import Body, dot


def mul(A,x):
    return (A@x.unsqueeze(-1)).squeeze(-1)


def cross(a,b):
    return torch.linalg.cross(a,b)


class Inertia(Body):
    def __init__(self,m,w,device):
        super().__init__(m,w,device)
        assert m.body(31).name=='near/racket'
        ids = slice(1,32)
        self.masses = self.t(m.body_mass[ids,None])
        self.ipos = self.t(m.body_ipos[ids])
        rot = Rotation.from_quat(m.body_iquat[ids],scalar_first=True).as_matrix()
        self.I = self.t((rot*m.body_inertia[ids,None,:])@rot.transpose(0,2,1))
        self.racket_R = self.t(Rotation.from_quat(m.body_quat[31],scalar_first=True).as_matrix())
        self.jaxes = self.t(m.jnt_axis[1:30])
        self.armature = self.t(m.dof_armature[6:35])
        self.tmax = self.t(m.actuator_forcerange[w.a,1])
        self.damping = self.t(m.dof_damping[6:35])
        self.rate = self.t([32.,20.,32.,20.,37.,37.]*2+[32.,37.,37.]+
                           [37.,37.,37.,37.,37.,22.,22.]*2)
        self.gravity = self.t(m.opt.gravity)
        tree = np.eye(31)
        for k in range(1,30):
            tree[k] += tree[m.body_parentid[k+1]-1]
        self.paths = []
        for hand in (29,22):
            tree[30] = tree[hand]
            self.paths.append(self.t(tree[:,:30]))

    def inverse(self,xyz,rot,x,v,a,left):
        path = self.paths[int(left)]
        hand = 22 if left else 29
        r = xyz-xyz[:,:1]
        r = torch.cat([r,(r[:,hand]+rot[:,hand]@self.stick)[:,None]],1)
        axes = mul(rot[:,1:],self.jaxes)
        R = torch.cat([rot,(rot[:,hand]@self.racket_R)[:,None]],1)
        com = r+mul(R,self.ipos)
        pitch = torch.stack([-x[:,5].sin(),x[:,5].cos(),torch.zeros_like(x[:,5])],-1)
        attitude = torch.stack([rot[:,0,:,0],pitch,self.eye[2].expand(len(x),3)],1)
        rates = attitude*v[:,3:6,None]
        omega = rates.sum(1)
        alpha = (attitude*a[:,3:6,None]).sum(1)+cross(omega,rates[:,0])+cross(rates[:,2],rates[:,1])
        delta = axes*v[:,6:,None]
        w = path@torch.cat([omega[:,None],delta],1)
        # Express the spatial twists at a shared point translating with the base.
        base = path@torch.cat([torch.zeros_like(omega[:,None]),cross(r[:,1:30],delta)],1)
        dr = base+cross(w,r)
        dc = base+cross(w,com)
        da = axes*a[:,6:,None]+cross(w[:,1:30],delta)
        dw = path@torch.cat([alpha[:,None],da],1)
        db = cross(dr[:,1:30],delta)+cross(r[:,1:30],da)
        dbase = path@torch.cat([a[:,None,:3],db],1)
        force = (dbase+cross(dw,com)+cross(w,dc)-self.gravity)*self.masses
        def inertia(vector):
            return mul(R,mul(self.I,mul(R.transpose(-1,-2),vector)))
        moment = inertia(dw)+cross(w,inertia(w))+cross(com,force)
        net = path.T@force
        torque = path.T@moment
        joint = dot(axes,torque[:,1:]-cross(r[:,1:30],net[:,1:]))
        return net[:,0],torque[:,0],joint

    def required(self,xyz,rot,x,v,a,left):
        """Include motor inertia and viscous losses, which mj_rne excludes."""
        f,m,joints=self.inverse(xyz,rot,x,v,a,left)
        return f,m,joints+self.armature*a[:,6:]+self.damping*v[:,6:]
