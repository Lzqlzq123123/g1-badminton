"""Loaded-foot and trunk tracking on G1 motor rollouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def credit(q,v,ref,refv,foot,stance,load,soles,trunk,up):
    """Only reward a planted foot when the inverse fit actually requests load.

    The Warp transition supplies geometry after the step, so use sole gaps
    instead of the stale constraint forces from the last substep. Native
    diagnostics below use fresh MuJoCo contact forces.
    """
    w=load.clip(0.,600.)
    w=w/w.sum(1,keepdim=True).clamp_min(115.)
    error=(foot[:,:,:2]-stance[:,:,:2]).square().sum(2)
    contact=1./(1.+((soles-.003)/.024).square())
    base=((.21*contact+.23/(1.+error/.013))*w).sum(1)
    # Keep the trunk orientation relative to the athlete's intended lean.
    # Flat courts and airborne strokes admit different reach directions.
    tilt=(trunk-up).square().sum(1)
    spin=(v[:,3:6]-refv[:,3:6]).square().sum(1)
    drift=q[:,:2]-ref[:,:2]+.23*(v[:,:2]-refv[:,:2])
    residual=drift.square().sum(1)
    return (base+.23/(1.+tilt/.043)+.09/(1.+spin/4.)+.25/(1.+residual/.046))


def summarize(request,actual,up,trunk,stance,feet,start,end):
    if not 0<=end<start or not len(trunk)>end:
        raise ValueError('Expected a nonempty time window before the end of the prefix')
    duration=slice(max(0,len(trunk)-start),len(trunk)-end)
    w=request[duration].clip(0.,600.)
    w[w<45.]=0.
    xy=np.linalg.norm((feet[duration]-stance[duration])[...,:2],axis=2)
    angles=np.degrees(np.arccos((trunk[duration]*up[duration]).sum(-1).clip(-1.,1.)))
    return dict(frames=len(angles),
                support_error_m=float(np.average(xy,weights=w)) if w.sum()>0. else None,
                missed_load=float(np.average(actual[duration]<20.,weights=w)) if w.sum()>0. else None,
                trunk_deg=float(angles.mean()))


def measures(scene,q):
    import mujoco
    m,d,w=scene
    torso=m.body('near/torso_link').id
    up=[]
    feet=[]
    for frame in q:
        d.qpos[:]=frame
        mujoco.mj_fwdPosition(m,d)
        up.append(d.xmat[torso].reshape(3,3)[:,2].copy())
        feet.append(d.geom_xpos[w.foot_capsules].mean(1))
    return np.stack(up),np.stack(feet)


def diagnose(run):
    from .mimic_motor import build
    from .motor_reflex_eval import read_goal
    meta=json.loads((run/'metrics.json').read_text())
    cfg=meta['config']
    hand=cfg['hand']
    scene=build(hand)
    models=[]
    for pack in meta['models']:
        model=pack['model']
        detail=[]
        for i in cfg['ids']:
            p,_,_,name=read_goal(Path(cfg['goals']),Path(cfg['bank']),hand,cfg['split'],i)
            with np.load(run/model/(name+'.npz')) as obs:
                q=obs['q']
                load=obs['load']
                n=len(q)
                fallen=bool(obs['fall'])
            up,stance=measures(scene,p['q'][:n])
            trunk,feet=measures(scene,q)
            support=p['load'][:n,:,:,2].sum(2)
            row=dict(clip=i,fall=fallen,observed=n)
            for a,b in ((70,45),(45,20),(20,5),(5,0)):
                if n<a:
                    continue
                row[str(b)]=summarize(support,load,up,trunk,stance,feet,a,b)
            detail.append(row)
        summary={}
        for end in ('45','20','5','0'):
            # Fixed cohort for a direct comparison of the first and last intervals.
            windows=[row[end] for row in detail if row['fall'] and '45'in row]
            summary[end]=dict(falls=len(windows))
            for k in ('support_error_m','missed_load','trunk_deg'):
                values=[w[k] for w in windows if w[k] is not None]
                summary[end][k]=float(np.median(values)) if values else None
        print(model,'falls',pack['falls'],'eligible',summary['0']['falls'],flush=True)
        models.append(dict(name=model,hand=hand,episodes=detail,summary=summary))
    return models


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',nargs='+',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    entries=[r for path in args.runs for r in diagnose(path)]
    with args.out.open('x') as dest:
        json.dump(entries,dest,allow_nan=False,indent=2)
