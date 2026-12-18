"""Dynamics-aware goals computed solely from video retargets.

This pass never integrates an episode or reads teacher actions. Load, force
and motion predictions here are targets for the low-level policy. They are
not assigned to the simulation except for the regular episode initial state.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np


def check_plan(plan,n):
    if n<4 or set(plan)!=set(('t','q','v','tau','load')):
        raise ValueError('Expected only times, poses, rates, loads and torques')
    for name,tail in [('t',()),('q',(36,)),('v',(35,)),('load',(2,4,3)),('tau',(35,))]:
        arr=plan[name]
        if arr.shape!=(n,*tail) or not np.isfinite(arr).all():
            raise ValueError(f'Invalid {name} plan')
    if (not np.allclose(plan['t'],np.arange(n)*.02,atol=1.e-7,rtol=0.) or
            not np.allclose(np.linalg.norm(plan['q'][:,3:7],axis=1),1.,atol=1.e-5)):
        raise ValueError('Expected 50 Hz motion with unit quaternions')


def split_side(meta,subset,hand):
    from .g1_corpus import split
    if hand not in ('left','right') or split(meta)!=subset or subset not in ('validation','train','test'):
        raise ValueError('Incorrect hand or data partition')
    who='lin_dan' if hand=='left' else 'lee_chong_wei'
    if 'single_hand' in meta:
        if meta.get('use')!='motion_only' or meta['single_hand']!=hand:
            raise ValueError('Incorrect hand for single-player retarget')
    elif {meta['near'],meta['far']}!={'lin_dan','lee_chong_wei'}:
        raise ValueError('Inconsistent two-player lineup')
    side,=[s for s in ('near','far') if meta[s]==who]
    return side


def fit_poses(x,scene,threads=1,iterations=58,release=.45,stride=0.):
    from .motor_teacher import make_target
    from .g1_fit import Solver,optimize
    m,_,w=scene
    if abs(m.opt.timestep-.0005)>1.e-9 or iterations<1:
        raise ValueError('Invalid scene or fit length')
    t=make_target(x,scene)
    t.stride=stride
    solver=Solver(m,w,threads)
    result,history=optimize(solver,t,iterations,(.048,.133,.33,.73,1.32,2.45),
                            release=release,verbose=iterations)
    return dict(t=t.t,**{k:result[k]for k in ('q','v','tau','load')}),history[-1]


def drive_seed(plan,m,w):
    """Open-loop inverse dynamics, including the motor's viscous damping."""
    tau=plan['tau'][:,6:].copy()
    tau[0]=tau[1]
    tau[-1]=tau[-2]
    kp=m.actuator_gainprm[w.a,0]
    kd=-m.actuator_biasprm[w.a,2]
    seed=plan['q'][:,7:]+(tau+plan['v'][:,6:]*kd)/kp
    return .5*(seed[1:]+seed[:-1])


def collect(args):
    from .mimic_motor import build
    scene=build(args.hand)
    if not args.ids or len(set(args.ids))!=len(args.ids):
        raise ValueError('Supply unique point numbers')
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for i in args.ids:
        stem=f'point_{i:03d}'
        info=json.loads((args.bank/(stem+'.json')).read_text())
        side=split_side(info,args.split,args.hand)
        if info['index']!=i:
            raise ValueError('Retarget index mismatch')
        path=args.bank/(stem+'_'+side+'.npz')
        with np.load(path) as f:
            x=f['x']
        start=monotonic()
        plan,report=fit_poses(x,scene,args.threads,args.iterations,args.release,args.stride)
        check_plan(plan,len(x))
        row=dict(clip=i,side=side,hand=args.hand,split=args.split,frames=len(x),
                 bank=str(args.bank.resolve()),sha256=sha256(path.read_bytes()).hexdigest(),
                 seconds=monotonic()-start,iterations=args.iterations,release=args.release,
                 stride=args.stride,final=report)
        np.savez_compressed(args.out/path.name,**plan)
        (args.out/(path.stem+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False))
        rows.append(row)
        print('plan',i,args.hand,len(x),round(row['seconds'],2),flush=True)
    (args.out/'index.json').write_text(json.dumps(rows,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--ids',type=int,nargs='+',required=True)
    p.add_argument('--hand',choices=('left','right'),required=True)
    p.add_argument('--split',choices=('train','validation','test'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--iterations',type=int,default=58)
    p.add_argument('--release',type=float,default=.45)
    p.add_argument('--stride',type=float,default=0.)
    collect(p.parse_args())


if __name__=='__main__':
    main()
