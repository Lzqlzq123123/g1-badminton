"""Feasibility-driven initialization for difficult running windows.

The arrays in this module are internal optimizer guesses. They cannot be
returned as a physics result. The final line search in g1_ddp starts from
the measured state using model.shoot for every candidate.
"""
from __future__ import annotations

import mujoco
import numpy as np


def contract(model,state,warm,X,U,steps,K,shift,recoil,gap,cap,alpha):
    """Scale local dynamics defects by (1-alpha), respecting the free quaternion."""
    if not 0.<alpha<=1. or len(X)!=len(U)+1 or gap.shape!=(len(U),70):
        raise ValueError('Need a positive contraction and one tangent error per interval')
    m=model.m
    d=mujoco.MjData(m)
    x=np.empty_like(X)
    u=np.empty_like(U)
    limit=model.span*cap
    dq=model.diff(X[0],state)
    d.qpos[:]=X[0,:36]
    mujoco.mj_integratePos(m,d.qpos,dq[:35],alpha)
    d.qvel[:]=X[0,36:]+alpha*dq[35:]
    d.qacc_warmstart[:]=warm
    x[0,:36]=d.qpos
    x[0,36:]=d.qvel
    for i,h in enumerate(steps):
        err=model.diff(X[i],x[i])
        u[i]=U[i]+np.clip(K[i]@err+alpha*shift[i],-limit,limit)
        d.ctrl[model.mot.a]=u[i]
        d.qvel[:]+=recoil[i]
        mujoco.mj_step(m,d,nstep=int(h))
        if alpha!=1.:
            mujoco.mj_integratePos(m,d.qpos,gap[i,:35],alpha-1.)
            d.qvel[:]+=(alpha-1.)*gap[i,35:]
        x[i+1,:36]=d.qpos
        x[i+1,36:]=d.qvel
    if (not np.isfinite(x).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number
            or d.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number
            or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number):
        raise FloatingPointError('Unstable scratch initialization')
    return x,u


def initialize(obj,start,state,warm,X,U,steps,recoil,cap,pieces,reg,iterations):
    """Take damped multiple-shooting steps before the first feasible rollout."""
    from .g1_ddp import riccati
    if not 1<=iterations<=10:
        raise ValueError('Use one to ten defect contraction steps')
    model=obj.model
    for j in range(iterations):
        F,pred=model.linearize(X[:-1,:36],X[:-1,36:]+recoil,U,steps,pieces)
        gap=model.diff(X[1:],pred)
        if (np.max(abs(gap))<1.e-5 and np.max(abs(model.diff(X[0],state)))<1.e-5):
            break
        H,grad=obj.quadratic(start,X,U,reg)
        K,shift=riccati(F,gap,H,grad)
        best=None
        rate=.46+.29*j/max(1,iterations-1)
        for alpha in (rate,.55*rate,.22*rate):
            try:
                x,u=contract(model,state,warm,X,U,steps,K,shift,recoil,gap,cap,alpha)
            except FloatingPointError:
                continue
            loss=float(obj.value(start,x[None],u[None])[0])
            # A smaller step leaves more of the existing defect unresolved.
            merit=loss/(.26+alpha)
            if np.isfinite(loss) and (best is None or merit<best[0]):
                best=merit,x,u
        if best is None:
            break
        X,U=best[1:]
    return X,U
