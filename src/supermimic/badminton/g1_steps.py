"""Swing-foot clearance from the step length and available single support.

These are soft inverse targets only. We never apply foot forces or inject a
root transform into the forward dynamics. Distances are in metres.
"""
from __future__ import annotations

import numpy as np


def clearances(t,on,feet,peak):
    """Lift longer steps while preserving the original support sequence."""
    n=len(t)
    if (n<3 or t.shape!=(n,) or not np.all(np.diff(t)>0.) or on.shape!=(n,2)
            or feet.shape!=(n,2,2) or not 0.<peak<=.18
            or not all(np.isfinite(v).all() for v in (t,on,feet))):
        raise ValueError('Need finite foot positions, load targets and swing height')
    targets=np.zeros((n,2))
    for side in (0,1):
        free=on[:,side]<=.5
        edges=np.diff(np.r_[False,free,False].astype(int))
        for i,j in zip(np.flatnonzero(edges>0),np.flatnonzero(edges<0),strict=True):
            if not i or j==n:
                continue
            a=i-1
            dt=t[j]-t[a]
            if dt<.108 or dt>.56:
                continue
            # Never bias a jump or a bilateral landing into a one-leg step.
            support=on[i:j,1-side]>.5
            if support.mean()<.56 or np.count_nonzero(~support)*dt/len(support)>.088:
                continue
            length=np.linalg.norm(feet[j,side]-feet[a,side])
            if length<.13:
                continue
            # Bound peak vertical acceleration, avoiding unrealistically
            # high speed for a very short change of support.
            height=min(peak,peak*(length/.80)**.84,1.65*dt**2)
            phase=(t[i:j]-t[a])/dt
            targets[i:j,side]=height*np.sin(np.pi*phase)**2
    return targets


def step_targets(m,mot,prior,peak,begin=0):
    import mujoco
    feet=mot.foot_capsules
    d=mujoco.MjData(m)
    q=prior['q']
    xy=np.empty((len(q),2,2))
    for k,pos in enumerate(q):
        d.qpos[:]=pos
        mujoco.mj_fwdPosition(m,d)
        xy[k]=d.geom_xpos[feet,:2].mean(1)
    z=clearances(prior['t'][begin:],prior['on'][begin:],xy[begin:],peak)
    out=prior.get('clearance',np.zeros_like(prior['on'],dtype=float)).copy()
    out[begin:]=z
    return out


def _spans(enabled):
    change=np.diff(np.r_[False,enabled,False].astype(int))
    return zip(np.flatnonzero(change>0),np.flatnonzero(change<0),strict=True)


def footfalls(t,feet,sole,load):
    """Return complete support-to-support steps measured by the audit.

    A swing needs two load pulses on the same foot. Exclude jumps and
    periods where the robot only pivots or shuffles in place. Distance is
    the horizontal displacement of the ankle frame between supports.
    """
    n=len(t)
    if (n<3 or t.shape!=(n,) or not np.all(np.diff(t)>0.) or feet.shape!=(n,2,3)
            or sole.shape!=(n,2) or load.shape!=(n,2)
            or not all(np.isfinite(x).all() for x in (t,feet,sole,load))):
        raise ValueError('Invalid sample clock or missing feet')
    duration=np.diff(t,append=2*t[-1]-t[-2])
    if duration.max()>.010001:
        raise ValueError('Footstep detection requires a sample rate of at least 100 Hz')
    impulse=duration[:,None]*np.maximum(load,0.)
    records=[]
    for s in (0,1):
        contact=load[:,s]>=45.
        for i,j in _spans(~contact):
            if i and j<n and t[j]-t[i]<=.018001:
                contact[i:j]=True
        stance=[(i,j) for i,j in _spans(contact)
                if duration[i:j].sum()>=.022 and impulse[i:j,s].sum()>=2.5]
        for (_,a),(b,_) in zip(stance,stance[1:]):
            swing=t[b]-t[a]
            step=np.linalg.norm(feet[b,s,:2]-feet[a-1,s,:2])
            second=impulse[a:b,1-s].sum()
            if not (.093<=swing<=.65 and step>=.175 and second>=4.):
                continue
            high=(sole[a:b].min(axis=1)>.04)&(load[a:b].sum(axis=1)<15.)
            if any(duration[a+i:a+j].sum()>=.08 for i,j in _spans(high)):
                continue
            peak=a+int(np.argmax(sole[a:b,s]))
            records.append(dict(foot=('left','right')[s],begin_s=float(t[a]),end_s=float(t[b]),
                swing_s=float(swing),peak_s=float(t[peak]),ankle_distance_m=float(step),
                clearance_m=float(max(0.,sole[peak,s])),support_ns=float(second),
                swing_load_ns=float(impulse[a:b,s].sum())))
    return sorted(records,key=lambda r:r['begin_s'])


def measured_steps(samples,side):
    return footfalls(*(samples[f'{k}_{side}'] for k in ('t','feet','sole','load')))


def summarize(rows,threshold=.45):
    long=[r for r in rows if r['ankle_distance_m']>=threshold]
    heights=[v['clearance_m'] for v in long]
    return dict(steps=len(rows),long=len(long),long_min_m=threshold,
                long_peak_m=max(heights,default=None),
                long_median_m=float(np.median(heights)) if heights else None,
                above_5cm=sum(x>=.05 for x in heights),
                longest_m=max((x['ankle_distance_m'] for x in rows),default=None))


def main():
    import argparse
    import csv
    import json
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or len({t.name for t in a.trials})!=len(a.trials):
        raise ValueError('Need distinct inputs and a new output')
    reports={}
    rows=[]
    for path in a.trials:
        audit=path.with_name(path.name+'_audit')
        info=json.loads((path/'metrics.json').read_text())
        proof=json.loads((audit/'metrics.json').read_text())
        if (not proof['same_grid'] or proof['max_motor_q_error']!=0.
                or proof['duration']!=info['duration'] or proof['contacts']!=info['contacts']):
            raise ValueError('Require verified motor replay')
        report={}
        with np.load(audit/'samples.npz') as stream:
            for j,hand in enumerate(info['handedness']):
                seq=measured_steps(stream,j)
                rows.extend(dict(trial=path.name,hand=hand,side=j,**r) for r in seq)
                report[hand]=dict(summarize(seq),slip_mps=proof['robots'][j]['loaded_slip_mps'])
        reports[path.name]=report
        print(path.name,report,flush=True)
    a.out.mkdir()
    (a.out/'summary.json').write_text(json.dumps(reports,allow_nan=False,indent=2))
    if rows:
        with (a.out/'steps.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=='__main__':
    main()
