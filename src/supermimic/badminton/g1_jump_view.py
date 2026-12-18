"""Estimate relative airborne motion where a single-view foot fit stayed planted.

This is only a soft reach prior. A visible ankle is neither a contact sensor
nor evidence of which foot supplied the ground reaction at takeoff.
"""
from __future__ import annotations

import numpy as np


def evidence(t,body,kp,camera,visible,impact):
    """Compare hips and lower ankle to two quiet intervals around an impact."""
    count=len(t)
    if (t.ndim!=1 or count<3 or not np.all(np.diff(t)>0.) or
            body.ndim!=2 or body.shape[0]!=count or body.shape[1]<3 or
            kp.shape!=(count,17,3) or camera.shape!=(3,4) or visible.shape!=(count,)
            or not np.isfinite(impact)):
        raise ValueError('Incorrect time, camera or body observations')
    # Intersect each observed row with the vertical line through the
    # fitted pelvis. Subtract the local pre/post baseline to reduce bias
    # when depth estimates place both feet slightly below the floor.
    xy=np.column_stack((-body[:,1],body[:,0],np.zeros(count),np.ones(count)))
    floor=xy@camera.T
    marks=kp[:,[11,12,15,16]]
    y=marks[:,:,1]
    with np.errstate(invalid='ignore',divide='ignore'):
        height=(floor[:,1:2]-y*floor[:,2:3])/(y*camera[2,2]-camera[1,2])
    ok=(visible.astype(bool)&(marks[:,:,2].min(1)>=.48)&(floor[:,2]>.02)
        &np.isfinite(height).all(1)&(abs(height).max(1)<2.4))
    delta=t-impact
    before=ok&(delta>-.63)&(delta<-.31)
    after=ok&(delta>.31)&(delta<.63)
    group=abs(delta)<=.08
    if (min(before.sum(),after.sum())<3 or group.sum()<3 or not ok[group].all()
            or np.max(np.diff(t[group]))>.065):
        return None
    hips=height[:,:2].mean(1)
    def local_rise(v):
        return v-.5*(np.median(v[before])+np.median(v[after]))
    hip=local_rise(hips)
    # Estimate each leg relative to itself before taking the lower rise.
    # Otherwise a swap of the supporting foot can resemble a jump.
    ankle=np.minimum(local_rise(height[:,2]),local_rise(height[:,3]))
    dh,da=np.median(hip[group]),np.median(ankle[group])
    if dh<.125 or da<.105:
        return None
    active=ok&(hip>.065)&(ankle>.053)&(abs(delta)<.44)
    mid=int(np.argmin(abs(delta)))
    if not active[mid]:
        return None
    i=j=mid
    while i and active[i-1] and t[i]-t[i-1]<.065:
        i-=1
    while j+1<count and active[j+1] and t[j+1]-t[j]<.065:
        j+=1
    if t[j]-t[i]<.078:
        return None
    rise=float(min(dh,da+.085,.57))
    return dict(rise_m=rise,hip_rise_m=float(dh),low_ankle_rise_m=float(da),
                start_s=float(t[i]),end_s=float(t[j]),suggested_m=.755+rise)


def raise_centres(folder,name,raw,obs,times):
    """Allow a new vertical target only on measured overhead returns."""
    from .g1_similarity import masks
    t=(raw['frame']-raw['frame'][0])/float(raw['fps'])
    visible=masks(raw)[1]&raw['wide'].astype(bool)
    centers=obs['centers'].astype(float,copy=True)
    if centers.shape!=(len(times),3) or len(obs['sides'])!=len(times):
        raise ValueError('Mismatched number of turns')
    records=[]
    for s,side in enumerate(('near','far')):
        with np.load(folder/(name+'_'+side+'.npz')) as file:
            q=file['x']
        for k,hit in enumerate(times):
            if not k or obs['sides'][k]!=s or obs['xyz'][k,2]<2.24:
                continue
            event=evidence(t,q,raw['kp'][:,s],raw['camera'],visible,hit)
            if event is not None and event['suggested_m']>centers[k,2]:
                records.append(dict(number=k+1,side=side,previous_m=float(centers[k,2]),**event))
                centers[k,2]=event['suggested_m']
    return centers,sorted(records,key=lambda r:r['number'])


def jump_goals(target,model,guide,side,strength):
    """Seed only inverse controls on video-supported, distinct overheads.

    The duration comes from ankle visibility and an approximate ballistic
    centre-of-mass rise. The forward solver must supply the impulse.
    """
    from .g1_retarget import drive_window,jump_stance,vertical_seed,push_seed,push_velocity
    if side not in ('near','far') or not 0.<strength<=8.:
        raise ValueError('Expected a side and a positive double-support weight')
    t=target.t
    records=[]
    for event in guide.get('aerial_measurements',[]):
        if event['side']!=side:
            continue
        number=event['number']
        shot=guide['hits'][number-1]
        i=int(np.argmin(abs(t-shot['time'])))
        if (number<1 or shot['side']!=int(side=='far') or abs(t[i]-shot['time'])>.0051
                or target.hits[i,0]==0. or target.hits[i,3]<1.72):
            raise ValueError('The jump must match a measured overhead for this player')
        # Begin with the visible airborne window. A posture required by
        # the shorter G1 may need an earlier drive to reach the same ball.
        rise=max(event['rise_m'],target.hits[i,3]-1.96)
        duration=np.clip(max(event['end_s']-event['start_s']+.058,
                             np.sqrt(8.*rise/9.81)),.32,.65)
        center=.5*(event['start_s']+event['end_s'])
        peak=np.clip(center,t[i]-.106,t[i]-.026)
        lift=peak-.5*duration
        land=peak+.5*duration
        start=lift-.267
        if (start<t[0]+.30 or land+.38>=t[-1] or
                (records and start-.30<records[-1]['land']+.38)):
            continue
        if target.drive is None:
            target.drive=np.zeros_like(t)
            if np.max(target.on)<=2.:
                target.on=336.*target.on/target.on.sum(1,keepdims=True).clip(min=1.)
        target.on=jump_stance(t,target.on,target.hits,start,lift,land,1.83)
        target.drive+=drive_window(t,start,lift,strength)
        target.q,target.v=vertical_seed(t,target.q,target.v,start,lift,land,.68)
        target.q=push_seed(t,target.q,target.hits,start,lift,land,.45)
        active=np.flatnonzero((t>=start-.30)&(t<=land+.215))
        target.v=push_velocity(model,t,target.q,target.v,active[1:])
        records.append(dict(number=number,load=float(start),lift=float(lift),land=float(land)))
    return records
