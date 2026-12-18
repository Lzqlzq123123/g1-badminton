"""Phase-aware rewards for jumps estimated from the retargeted video poses.

Only the requested pose window is processed in advance. No ground impulse,
torque or reset is supplied to the robot in the rollout.
"""
from __future__ import annotations

import numpy as np
import torch


def schedule(height,soles):
    """Infer a launch velocity and a bounded flight interval at 50 Hz.

    Floor-to-pelvis height depends on crouching. Use a local supported
    baseline as well as the visible rise of the lower foot. Knee flexion
    alone is insufficient evidence for a large ballistic jump.
    """
    h,feet=np.asarray(height),np.asarray(soles)
    if (h.ndim!=1 or feet.shape!=(len(h),2) or
            not (np.isfinite(feet).all() and np.isfinite(h).all())):
        raise ValueError('Expected consecutive root heights and paired sole clearances')
    plan=np.zeros((len(h),8),np.float32)
    low=feet.min(axis=1)
    flags=np.diff(np.r_[0,(low>.066).astype(int),0])
    time=np.arange(len(h))
    for a,b in zip(np.flatnonzero(flags==1),np.flatnonzero(flags==-1),strict=True):
        # A short running stride or a clipped launch cannot supervise takeoff.
        if b-a<5 or a<9 or b+3>len(h) or low[a:b].max()<.119:
            continue
        high=low[a:b].max()
        centre=a+int(np.argmax(.55*low[a:b]+.45*h[a:b]))
        support=(low<.035)&(time>=a-22)&(time<=b+22)
        if not support.any() or not support[max(0,a-22):a].any():
            continue
        ground=float(np.median(h[support]).clip(.61,.8))
        rise=np.clip(.73*(h[centre]-ground)+.27*high,.09,.37)
        rise=min(rise,1.115-ground)
        span=np.sqrt(2.*rise/9.81)
        tau=(time-centre)*.02
        # Reference cues stop at the clip boundaries. No episode can
        # borrow a takeoff from the next motion.
        push=np.exp(-.5*((tau+span+.015)/.093)**2)
        flight=np.clip((span+.004-abs(tau))/.07,0.,1.)
        land=np.exp(-.5*((tau-span-.082)/.089)**2)
        lift=(rise-.5*9.81*tau*tau).clip(0.)
        before=np.clip((tau+span+.144)/.144,0.,1.)
        after=np.clip((span+.091-tau)/.091,0.,1.)
        vz=-9.81*tau.clip(-span,span)*np.minimum(before,after)
        goal=np.minimum(low.clip(0.),np.maximum(.025,1.25*lift))
        active=np.maximum.reduce([push,flight,land])
        use=(abs(tau)<span+.398)&(active>plan[:,3])
        plan[use]=np.column_stack([push,flight,land,active,ground+lift,
                                   vz,goal,(-tau).clip(-.5,.5)])[use]
    return plan


def cues(phase):
    """Preview of takeoff, flight and landing. Zero outside a jump window."""
    on=(phase[:,3:4]>0.).to(phase.dtype)
    return torch.cat((phase[:,:4],(phase[:,4:5]-.74*on)*3.5,phase[:,5:6]*.45,
                      phase[:,6:7]*4.,phase[:,7:]*2.),1)


def credit(q,v,feet,reference,phase):
    """Score launch speed, in-air clearance and recovery without body assistance."""
    push,flight,land,_,height,velocity,sole,_=phase.unbind(-1)
    def match(x,scale):
        return 1./(1.+(x/scale).square())
    z=q[:,2]
    vz=v[:,2]
    low=feet[:,:2].amin(1)
    xy=(q[:,:2]-reference[:,:2]).norm(dim=1)
    align=.35+.65*match(xy,.56)
    launch=.69*match(vz-velocity,.74)+.22*match(z-height,.14)
    rise=match(z-height,.115)
    clear=match(low-sole,.095)
    both=((low-.012)/.115).clamp(0.,1.)
    moving=.26*rise+.18*match(vz-velocity,.91)+.24*clear*rise+.47*both*rise
    support=match(low,.048)
    settle=.47*match(vz-velocity,.76)+.21*match(z-height,.15)+.28*support
    return align*(push*launch+flight*moving+land*settle)
