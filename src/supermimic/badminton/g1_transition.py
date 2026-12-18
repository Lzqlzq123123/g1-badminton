"""Blend compatible recovery and approach references, never plant states."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def overlap_table(plans,arm_lead,cap,projection_limit=0.):
    """Admissible time savings in 100 Hz ticks. The final row is the opening.

    Require close hips, torso orientation and leg angles around the switch.
    No hitting arm window, impulse or immediate follow-through may overlap.
    A compatible pair is still only a candidate for the balance controller.
    """
    if not (0<=cap<=60 and arm_lead>0):
        raise ValueError('Overlap cap must be between 0 and 60 ticks')
    if not 0.<=projection_limit<=1.:
        raise ValueError('Invalid projected support tolerance')
    n=len(plans)
    allowed=np.zeros((n+1,n),dtype=np.int64)
    if not cap:
        return allowed
    hits=[np.flatnonzero(p['hits'][:,0]) for p in plans]
    if any(len(h)!=1 for h in hits):
        raise ValueError('One stroke per action required')
    for i,old in enumerate(plans):
        finish=len(old['q'])-1
        for j,new in enumerate(plans):
            if np.linalg.norm(old['q'][-1,:3]-new['q'][0,:3])>.09:
                continue
            limit=min(cap,finish-hits[i][0]-23,hits[j][0]-arm_lead-2)
            # The planner can call a skill at any shorter overlap. When
            # screening velocities, admit only a contiguous feasible range.
            lengths=range(4,int(limit)+1) if projection_limit else range(int(limit),3,-1)
            for length in lengths:
                ticks=np.rint(np.array([.33,.5,.67])*(length-1)).astype(int)
                x,y=old['q'][finish-length+ticks],new['q'][ticks]
                if projection_limit:
                    # Compare extrapolated pelvis position over the approximate
                    # pendulum time scale. Two equal poses may be moving fast
                    # in opposite directions and require a braking step.
                    a=old['v'][finish-length+ticks]
                    b=new['v'][ticks]
                    dt=np.sqrt(np.maximum(.2,.5*(x[:,2:3]+y[:,2:3]))/9.81)
                    predicted=x[:,:2]-y[:,:2]+dt*(a[:,:2]-b[:,:2])
                    if (np.linalg.norm(predicted,axis=1).max()>projection_limit or
                            np.max(abs(a[:,6:18]-b[:,6:18]))>5.):
                        break
                if (np.max(np.linalg.norm(x[:,:3]-y[:,:3],axis=1))<.112 and
                        np.min(abs((x[:,3:7]*y[:,3:7]).sum(1)))>np.cos(.14) and
                        np.max(abs(x[:,7:19]-y[:,7:19]))<.57):
                    allowed[i,j]=length
                    if not projection_limit:
                        break
                elif projection_limit:
                    break
    return allowed


def blend(old,new):
    """Interpolate *future* PD setpoints, feedback and nominal motion.

    Only a nominal tangent velocity accompanies the reference pose. Its
    derivative includes the velocity of switching the reference frame.
    The actual root, legs and arm remain under MuJoCo dynamics throughout.
    """
    n=len(old[0])
    if n<4 or any(len(x)!=n for x in (*old,*new)):
        raise ValueError('An overlap needs at least four control updates')
    t=np.linspace(0.,1.,n)[:,None]
    w=t*t*(3.-2.*t)
    dw=6.*t*(1.-t)/(.01*(n-1))
    qa,va,ua,ka=old
    qb,vb,ub,kb=new
    q=qa+w*(qb-qa)
    a=Rotation.from_quat(qa[:,3:7],scalar_first=True)
    b=Rotation.from_quat(qb[:,3:7],scalar_first=True)
    angle=(a.inv()*b).as_rotvec()
    ref=a*Rotation.from_rotvec(w*angle)
    q[:,3:7]=ref.as_quat(scalar_first=True)
    v=va+w*(vb-va)
    offset=qb-qa
    v[:,:3]+=dw*offset[:,:3]
    v[:,3:6]=ref.inv().apply((1.-w)*a.apply(va[:,3:6])+w*b.apply(vb[:,3:6]))+dw*angle
    v[:,6:]+=dw*offset[:,7:]
    return q,v,ua+w*(ub-ua),ka+w[:,:,None]*(kb-ka)
