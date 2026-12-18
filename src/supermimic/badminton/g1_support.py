"""Bring the moving centre of mass back above the feet after a lunge.

This is a local objective for a torque-controlled robot. The capture point
uses the linear inverted pendulum approximation around double support.
The optimizer still integrates the full model for every candidate.
"""

import numpy as np


def capture_matrix(com,feet,height):
    """Map pose and velocity errors to horizontal capture-point errors."""
    if com.shape != (2,35) or feet.shape != com.shape or not 0.1 < height < 2.:
        raise ValueError('Expected two horizontal G1 Jacobians and standing height')
    return np.hstack([com-feet,np.sqrt(height/9.81)*com])


def stop_weights(ticks,finish,ramp):
    if ramp < 1:
        raise ValueError('A support transition needs positive duration')
    f = np.clip(1.+(ticks-finish)/ramp,0.,1.)
    return f*f*(3.-2.*f)


def reserve(owner,begin,end,ramp):
    """Keep earlier recovery windows when a later lunge is booked in advance."""
    if not 0 <= begin < end <= len(owner.support_weights):
        raise ValueError('Support schedule outside the control plan')
    owner.support_weights[begin:end] = stop_weights(np.arange(begin,end),end,ramp)


class CaptureCost:
    """Quadratic final stance cost which moves with the next booked stroke."""
    def __init__(self,owner,model,anchor,matrix,weight,ramp):
        if not (0. < weight <= 2000. and 1 <= ramp <= 45):
            raise ValueError('Invalid capture weight or recovery interval')
        self.owner,self.model,self.anchor = owner,model,anchor
        self.ramp = ramp
        self.C = matrix*weight
        self.H = self.C.T@self.C

    def __call__(self,start,X,H=None,grad=None):
        if hasattr(self.owner,'support_weights'):
            w = self.owner.support_weights[start:start+X.shape[-2]]
        else:
            w = stop_weights(start+np.arange(X.shape[-2]),self.owner.free,self.ramp)
        val = np.zeros(X.shape[:-1])
        if not np.any(w):
            return val
        k = np.flatnonzero(w)[0]
        active = X[...,k:,:]
        delta = self.model.diff(np.broadcast_to(self.anchor,active.shape),active)
        z = delta@self.C.T
        val[...,k:] = (z*z).sum(-1)*w[k:]
        if H is not None:
            H[k:,:70,:70] += w[k:,None,None]*self.H
            grad[k:,:70] += w[k:,None]*(z@self.C)
        return val


def install(balance,weight,ramp=17):
    """Use the balanced double-support pose as a local linearization point."""
    import mujoco
    p = balance.p
    m = p.m
    d = mujoco.MjData(m)
    d.qpos[:] = p.home
    mujoco.mj_fwdPosition(m,d)
    root = m.body('near/pelvis').id
    J = np.empty((3,m.nv))
    mujoco.mj_jacSubtreeCom(m,d,J,root)
    ids = p.mot.foot_capsules.ravel()
    F = np.empty((len(ids),3,m.nv))
    for i,g in enumerate(ids):
        mujoco.mj_jacGeom(m,d,F[i],None,int(g))
    A = capture_matrix(J[:2],F.mean(0)[:2],d.subtree_com[root,2])
    # Both position Jacobians have the same world-translation columns.
    # A recovery at a different location therefore has the same target.
    A[:,:3] = 0.
    if balance.obj.visual_cost is not None:
        raise ValueError('A recovery term is already installed')
    p.support_weights = stop_weights(np.arange(len(p.nom)),p.free,ramp)
    balance.obj.visual_cost = CaptureCost(p,balance.model,np.r_[p.home,np.zeros(m.nv)],A,weight,ramp)
