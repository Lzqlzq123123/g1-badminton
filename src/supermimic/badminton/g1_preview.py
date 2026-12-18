"""Use a native feedback rollout to decide when the balance MPC can wait."""
from __future__ import annotations

import numpy as np


def converging(dx,excess,tolerance):
    """Bound root drift, projected support motion and all 29 joint excursions."""
    if (dx.ndim!=2 or dx.shape[1]!=70 or len(dx)<2 or excess.shape!=(len(dx),29)
            or not 0.<tolerance<=.060):
        raise ValueError('Invalid preview or tracking tolerance')
    if (not np.isfinite(dx).all() or not np.isfinite(excess).all()
            or excess.max()>.018):
        return False
    def norm(a):
        return np.linalg.norm(a,axis=1)
    deviation=np.maximum.reduce([norm(dx[:,:3]),.18*norm(dx[:,3:6]),
                                 .051*norm(dx[:,35:38]),.012*norm(dx[:,38:41])])
    if deviation.max()>tolerance:
        return False
    # As the gait returns to a stance avoid skipping a growing lateral
    # bias even if its instantaneous position is below the tolerance.
    tail=max(len(dx)//5,1)
    final=max(deviation[-tail:].max(),norm(dx[-tail:,:2]+.14*dx[-tail:,35:37]).max())
    return bool(final<=max(.33*tolerance,1.03*deviation[0]))


def predict(balance,n):
    """Run only the pending commands and measured-state feedback, no contact guess."""
    p=balance.p
    i=p.step
    if not 0<=i<i+n<=len(p.u):
        raise ValueError('Invalid controller interval')
    path=np.column_stack([p.nom[i:i+n+1],p.speed[i:i+n+1]])
    u=p.u[i:i+n]
    x=np.r_[p.d.qpos,p.d.qvel]
    ticks=np.diff(p.index[i:i+n+1])
    state,_,_=balance.model.shoot(x,p.d.qacc_warmstart,path,u,ticks,
                       p.K[i:i+n]*p.scale,np.zeros_like(u),[0.],p.cap if p.cap>0. else 1000.)
    return state[0]


def defer(balance,tolerance):
    """Test on an isolated rollout. Never defer through a reserved contact."""
    if not 0.<tolerance<=.060:
        raise ValueError('Tolerance must be in (0, 0.060] metres')
    p=balance.p
    i=p.step
    n=min(balance.horizon,26,len(p.u)-i)
    if (n<max(14,balance.commit+4) or np.any(balance.obj.hits[i:i+n+1,0])
            or np.any(balance.obj.recoil[i:i+n])):
        return False
    try:
        y=predict(balance,n)
    except FloatingPointError:
        return False
    dx=balance.model.diff(balance.obj.X[i:i+n+1],y)
    lo,hi=p.m.jnt_range[1:].T
    excess=np.maximum(lo-y[:,7:36],y[:,7:36]-hi)
    return converging(dx,excess,tolerance)


def rest_window(reference,hits,recoil):
    """Contiguous standing commands. Stop before any scheduled motion."""
    if len(reference)<25 or np.any(abs(reference[0,36:])>1.e-8):
        return 0
    n=min(len(reference)-1,128)
    changed=np.any(abs(reference[:n+1]-reference[0])>1.e-8,axis=1)
    changed|=hits[:n+1,0]!=0.
    changed[:n]|=np.any(recoil[:n]!=0.,axis=1)
    onset=np.flatnonzero(changed)
    if len(onset):
        n=int(onset[0])-1
    return n if n>=24 else 0


def settled(delta,violation):
    """Verify tracking, capture and velocity before retaining stance feedback."""
    if (len(delta)<25 or not np.isfinite(delta).all() or
            not np.isfinite(violation).all() or violation.max()>.037):
        return False
    def norm(a):
        return np.linalg.norm(a,axis=1)
    position=norm(delta[:,:3])
    tilt=norm(delta[:,3:6])
    speed=norm(delta[:,35:38])
    capture=norm(delta[-9:,:2]+.24*delta[-9:,35:37])
    return bool(position.max()<.060 and abs(delta[:,2]).max()<.04
                and position[-9:].max()<.042 and tilt.max()<.16
                and speed.max()<.38 and speed[-9:].max()<.105
                and capture.max()<.045)


def quiet(balance):
    """Keep the learned controller only when an uninterrupted preview settles.

    The precomputed standing gain continues to use the measured 29-motor
    state on every control tick. The next incoming flight may preempt this.
    """
    i=balance.p.step
    obj=balance.obj
    n=rest_window(obj.X[i:i+129],obj.hits[i:i+129],obj.recoil[i:i+128])
    if not n:
        return 0
    try:
        y=predict(balance,n)
    except FloatingPointError:
        return 0
    x=balance.model.diff(obj.X[i:i+n+1],y)
    lo,hi=balance.p.m.jnt_range[1:].T
    gap=np.maximum(lo-y[:,7:36],y[:,7:36]-hi)
    if not settled(x,gap):
        return 0
    return min(36,n-8)


def reserve_ticks(hits,kicks,cap):
    """Constrain an extended command prefix to the next uncontested interval."""
    n=min(cap,len(hits)-1,len(kicks))
    if n<=0:
        return 0
    contact=np.flatnonzero(hits[:n+1,0])
    impulse=np.flatnonzero(np.any(kicks[:n]!=0.,axis=1))
    if len(contact):
        n=min(n,int(contact[0])-1)
    if len(impulse):
        n=min(n,int(impulse[0]))
    return max(0,n)


def safe_prefix(delta,violation,minimum):
    """Stop four control ticks before a forecast exits its tracking envelope."""
    if delta.shape!=(len(delta),70) or violation.shape!=(len(delta),29):
        raise ValueError('Expected tangent errors and joint margins on the same ticks')
    def norm(x):
        return np.linalg.norm(x,axis=1)
    safe=(np.isfinite(delta).all(1)&np.isfinite(violation).all(1)&
          (norm(delta[:,:3])<.038)&(norm(delta[:,3:6])<.136)&
          (norm(delta[:,35:38])<.49)&(norm(delta[:,38:41])<2.25)&
          (norm(delta[:,:2]+.145*delta[:,35:37])<.055)&
          (violation.max(1)<.015))
    end=int(np.flatnonzero(~safe)[0]) if not safe.all() else len(delta)
    return max(minimum,end-5)


def committed(balance,i,best,minimum,maximum):
    """Reuse only a stable part of an exact native nonlinear rollout.

    The compensated feedforward cancels the saturated feedback on this
    rollout. Measured feedback is still applied at every live motor tick.
    An incoming shuttle may replace the reservation before it expires.
    """
    obj=balance.obj
    n=reserve_ticks(obj.hits[i:],obj.recoil[i:],min(maximum+4,len(best['U'])))
    if n<=minimum+4:
        return minimum
    x=best['X'][:n+1]
    dx=balance.model.diff(obj.X[i:i+n+1],x)
    lo,hi=balance.p.m.jnt_range[1:].T
    return safe_prefix(dx,np.maximum(lo-x[:,7:36],x[:,7:36]-hi),minimum)
