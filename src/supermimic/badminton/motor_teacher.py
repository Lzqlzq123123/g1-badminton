"""Project training poses onto free G1 dynamics and collect 50 Hz PD supervision.

The inverse solve estimates contact phases and an initial physical state. The
forward solve can change only the PD targets. Its feedback and torques are
supervision, never part of the observation. No shuttle or opponent is present.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
from scipy.ndimage import median_filter

from . import g1_ddp, g1_fit, motor_eval
from .g1_corpus import split


def contacts(soles):
    """A low ankle may support a change of stride, a raised one may not."""
    if soles.ndim!=2 or soles.shape[1]!=2 or not np.isfinite(soles).all():
        raise ValueError('Expected left and right sole height')
    smooth=median_filter(soles,(3,1),mode='nearest')
    low=smooth.min(axis=1,keepdims=True)
    return ((smooth<=.012)|((smooth<=low+.009)&(low<.036))).astype(float)


def select(meta,subset,hand):
    if subset not in ('train','validation') or hand not in ('left','right'):
        raise ValueError('Only training or development points are used')
    if split(meta)!=subset:
        return None
    hands={'lin_dan':'left','lee_chong_wei':'right'}
    if 'single_hand' in meta:
        if meta['single_hand']!=hand:
            return None
        side=meta['side']
        if meta['use']!='motion_only' or side not in ('near','far') or hands.get(meta[side])!=hand:
            raise ValueError('Unexpected player in movement sample')
        return side
    side,=[side for side in ('near','far') if hands[meta[side]]==hand]
    return side


def make_target(x,scene):
    if x.ndim!=2 or x.shape[1]!=35 or len(x)<4 or not np.isfinite(x).all():
        raise ValueError('Expected 50 Hz video retargets')
    fk=motor_eval.target(x,scene)
    q=fk['q']
    signs=np.where((q[1:,3:7]*q[:-1,3:7]).sum(axis=1)<0.,-1.,1.)
    q[1:,3:7]*=np.cumprod(signs)[:,None]
    v=np.empty((len(x),35))
    for i,row in enumerate(v):
        l,r=max(0,i-1),min(len(x)-1,i+1)
        mujoco.mj_differentiatePos(scene[0],row,(r-l)*.02,q[l],q[r])
    return g1_fit.Target(np.arange(len(x))*.02,q,v,contacts(fk['clearance']),np.zeros((len(x),8)))


def prior_match(record,prior):
    if any(record[k]!=prior.get(k) for k in ('hand','split','clip','side','stamp','sha256')):
        raise ValueError('Cannot resume from a different retarget or dataset split')


def stable_prefix(history,lookback=.52):
    """Roll back several control windows before the first large deviation."""
    if lookback<0.:
        raise ValueError('Lookback must be nonnegative')
    stop=0.
    for row in history:
        if row['max_m']>.065 or row['max_att']>.29:
            break
        stop=row['t']
    return max((row['t'] for row in history if row['t']<=stop-lookback),default=0.)


def teach(target,scene,threads=4,iterations=58,horizon=29,commit=8,loops=4,
          pieces=2,release=.45,carry=False,reuse=None,lookback=.52,stride=0.):
    m,_,w=scene
    if abs(m.opt.timestep-.0005)>1.e-9:
        raise ValueError('Teacher requires 2 kHz native dynamics')
    start=monotonic()
    prior,until,prefix=None,0.,[]
    target.stride=stride
    if reuse is None:
        solver=g1_fit.Solver(m,w,threads)
        plan,history=g1_fit.optimize(solver,target,iterations,(.048,.133,.33,.73,1.32,2.45),
                                     release=release,verbose=iterations)
    else:
        data,meta=reuse
        if meta.get('options',{}).get('stride',0.)!=stride:
            raise ValueError('Cannot reuse references under a different stride objective')
        history=[meta['final_fit']]
        plan={k:data['fit_'+k] for k in ('q','v','load','tau')}
        until=stable_prefix(meta['tracking'],lookback)
        if until:
            prior=data
            prefix=[row for row in meta['tracking'] if row['t']<=until]
    plan.update(t=target.t,hits=target.hits,on=target.on)
    model=g1_ddp.Model(m,w,threads)
    obj=g1_ddp.Objective(model,plan,effort=.26,terminal=10.,racket=0.)
    fit=monotonic()-start
    roll,track=g1_ddp.run(obj,horizon=horizon,commit=commit,loops=loops,pieces=pieces,
                          log=50,carry=carry,prior=prior,until=until)
    track=prefix+track
    n=len(roll['t'])
    err=np.linalg.norm(roll['q'][:,:2]-target.q[:n,:2],axis=1)
    summary=dict(complete=n==len(target.t) and track[-1]['max_m']<=.43 and track[-1]['max_att']<=1.45
                          and float(np.min(roll['q'][:,2]))>=.32,
                 actual=n,planned=len(target.t),fit_s=round(fit,3),wall_s=round(monotonic()-start,3),
                 prefix_s=until,
                 xy_m=float(err.mean()),p95_m=float(np.quantile(err,.95)),
                 peak_mps=float(np.linalg.norm(roll['v'][:,:2],axis=1).max()),
                 max_m=max(v['max_m'] for v in track),max_att=max(v['max_att'] for v in track),
                 final_fit=history[-1],tracking=track)
    return plan,roll,summary


def collect(args):
    from .mimic_motor import build
    scene=build(args.hand)
    args.out.mkdir(parents=True,exist_ok=False)
    keys=['threads','iterations','horizon','commit','loops','pieces','release','carry','lookback','stride']
    opts={key:getattr(args,key) for key in keys}
    rows=[]
    selected=set(args.ids or [])
    for file in sorted(args.bank.glob('point_*.json')):
        meta=json.loads(file.read_text())
        key=meta['index']
        if selected and key not in selected:
            continue
        side=select(meta,args.split,args.hand)
        if not side:
            continue
        stamp=file.stem+'_'+side
        pose=args.bank/(stamp+'.npz')
        record=dict(clip=key,hand=args.hand,side=side,split=args.split,bank=str(args.bank.resolve()),
                    stamp=stamp,sha256=hashlib.sha256(pose.read_bytes()).hexdigest(),options=opts)
        with np.load(pose) as data:
            target=make_target(data['x'],scene)
        reuse=None
        if args.reuse:
            candidates=[path/(stamp+'.json') for path in args.reuse if (path/(stamp+'.json')).exists()]
            if len(candidates)!=1:
                raise ValueError(f'Need exactly one matching source for {stamp}')
            old=json.loads(candidates[0].read_text())
            prior_match(record,old)
            if 'final_fit' in old:
                with np.load(candidates[0].with_suffix('.npz')) as f:
                    reuse=(dict(f),old)
                record['resumed_from']=str(candidates[0].resolve())
        try:
            plan,roll,details=teach(target,scene,reuse=reuse,**opts)
        except ArithmeticError as exc:
            record.update(complete=False,error=str(exc))
        else:
            record.update(details)
            roll['K']=roll['K'].astype('f')
            np.savez_compressed(args.out/(stamp+'.npz'),**roll,fit_q=plan['q'],fit_v=plan['v'],
                                fit_load=plan['load'],fit_tau=plan['tau'])
        (args.out/(stamp+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False))
        short={k:v for k,v in record.items() if k not in ('final_fit','tracking','options','bank','sha256')}
        print('teacher',json.dumps(short,allow_nan=False),flush=True)
        rows.append(short)
    if not rows or (selected and {r['clip'] for r in rows}!=selected):
        raise ValueError('Missing or ineligible clip in selection')
    (args.out/'metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=('train','validation'),default='train')
    p.add_argument('--hand',choices=('left','right'),required=True)
    p.add_argument('--ids',nargs='+',type=int)
    for name,default in dict(threads=4,iterations=58,horizon=29,commit=8,loops=4,pieces=2).items():
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--release',type=float,default=.45)
    p.add_argument('--stride',type=float,default=0.,help='Position and velocity emphasis in the sprint phase')
    p.add_argument('--carry',action='store_true')
    p.add_argument('--reuse',nargs='+',type=Path,help='Resume existing native fits for the requested IDs')
    p.add_argument('--lookback',type=float,default=.52)
    collect(p.parse_args())


if __name__=='__main__':
    main()
