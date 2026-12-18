"""Consistent horizontal targets for video-conditioned motor optimization.

Only the running cost sees these arrays. The forward solver starts from the
original state and uses the original contact schedule, torques and feedback.
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def _limit(a,bound):
    return a/np.maximum(1.,np.linalg.norm(a,axis=-1,keepdims=True)/bound)


def _segment(time,ref,prior,gain,query,span):
    # Fit one displacement curve to all 240 ms measurements in this view.
    # Using differences makes the speed term independent of camera translation.
    dt=.04
    length=len(time)
    velocity=(ref[span:]-ref[:-span])/(span*dt)
    speed=np.linalg.norm(velocity,axis=1)
    active=np.clip((speed-.80)/1.65,0.,1.)
    active=active**2*(3.-2.*active)
    if not active.any():
        return np.zeros((2,len(query),2))
    weight=(.06+.94*active)/.063**2
    eye=diags(np.ones(length),format='csc')
    difference=eye[span:]-eye[:-span]
    first=eye[1:]-eye[:-1]
    second=first[1:]-first[:-1]
    error=(ref-prior)*gain
    reach=_limit(difference@error,.49)
    moving=np.convolve(active,np.ones(span+1),mode='full').clip(max=1.)
    # Allow bounded preparation and braking around a fast window. Still
    # segments have a zero goal even if the camera has a constant offset.
    pose=moving[:,None]*_limit(error,.34)
    neutral=(1.-moving)/.116**2
    w_position=1./.168**2
    H=(difference.T@diags(weight)@difference+first.T@first/(1.8*dt)**2+
       second.T@second/(6.4*dt**2)**2+diags(neutral+w_position))
    rhs=difference.T@(weight[:,None]*reach)+pose*w_position
    correction=np.zeros_like(pose)
    # Zero endpoints and clamped derivative keep both sides of every gap
    # continuous without consulting a single missing frame.
    correction[1:-1]=spsolve(H.tocsc()[1:-1,1:-1],rhs[1:-1])
    spline=CubicSpline(time,correction,bc_type='clamped')
    x=spline(query)
    dx=spline(query,1)
    r2=(x*x).sum(1,keepdims=True)
    # Bound the adjustment radially. Differentiate the same saturation
    # function so position and speed agree through a long diagonal stride.
    c=.265**4
    scale=(1.+r2**2/c)**(-.25)
    speed=scale*(dx-x*(x*dx).sum(1,keepdims=True)*r2/(c+r2**2))
    return scale*x,_limit(speed,2.4)


def integrate(t,q,v,frames,ref,visible,gain):
    """Change only soft pelvis goals, separately in each reliable interval."""
    from .g1_running import TICKS,compare,sample
    if (t.ndim!=1 or len(t)<2 or not np.all(np.diff(t)>0.) or
            q.shape!=(len(t),36) or v.shape!=(len(t),35) or
            not np.isfinite(q).all() or not np.isfinite(v).all() or
            not 0.<gain<=2.5):
        raise ValueError('Expected a finite forward trajectory and a valid pace gain')
    valid=visible & (frames>=t[0]) & (frames<=t[-1])
    if len(compare(frames,ref,ref,valid))<2:
        raise ValueError('Missing full stride windows')
    target,velocity=q.copy(),v.copy()
    edges=np.diff(np.r_[False,valid,False].astype(int))
    for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True):
        if j-i<TICKS+2:
            continue
        f=frames[i:j]
        sel=(t>f[0])&(t<f[-1])
        if not sel.any():
            continue
        prior=sample(t,q[:,:2],f)
        d,u=_segment(f,ref[i:j],prior,gain,t[sel],TICKS)
        target[sel,:2]+=d
        velocity[sel,:2]+=u
    return target,velocity
