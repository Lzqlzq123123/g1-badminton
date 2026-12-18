"""Compare arm solvers from the same measured pre-swing state.

Only for diagnostics. Isolates a new arm solve from full points. Scope:
the original receiving skill with its local gains, zero acceleration warm
start and a state collected by independent actuation audit. No future
state, actual launch velocity, or successful control sequence is reused.
An optimizer residual does not constitute a return on a live court.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def recover(samples,shot,decisions,ticks=None):
    side=shot['side']
    first,last=shot['first'],shot['last']
    if ticks is not None:
        first=last-ticks
    times=samples[f't_{side}']
    idx=int(np.searchsorted(times,first*.01-1.e-8))
    matches=[d for d in decisions if d['side']==side and d['decision']!='leave'
             and abs(d['opportunity']-.01*last)<1.e-7]
    if (len(matches)!=1 or idx>=len(times) or abs(times[idx]-.01*first)>1.e-8
            or first<0 or last-first<2):
        raise ValueError('Need one incoming decision and a measurement on the swing clock')
    decision=matches[0]
    if first*.01+1.e-8<max(decision['begin'],decision.get('observed',0.)):
        raise ValueError('The stroke must already have been selected')
    state=np.r_[samples[f'q_{side}'][idx],samples[f'v_{side}'][idx]]
    if state.shape!=(71,) or not np.isfinite(state).all():
        raise ValueError('Invalid G1 state')
    return dict(skill=decision['decision'],state=state.tolist(),ticks=last-first,
                lead=last-round(decision['begin']*100),side=side,
                **{k:shot[k] for k in ('target','position','incoming','flight')})


def candidate(case,books,make=None):
    from .g1_aim import Aim
    from .video_flight import shoot
    if make is None:
        from .g1_rally import Player
        make=Player
    p=make(books[case['skill']])
    last=case['lead']
    first=last-case['ticks']
    if (first<0 or last>=len(p.index) or last<=first+1
            or not p.plan['hits'][last,0] or not np.all(np.diff(p.index[first:last+1])==20)):
        raise ValueError('Mismatched shot and skill')
    p.d.qpos[:]=case['state'][:36]
    p.d.qvel[:]=case['state'][36:]
    position=np.asarray(case['position'])
    incoming=np.asarray(case['incoming'])
    desired=shoot(case['target']-position,case['flight'],steps=56)
    n=desired-incoming
    aim=Aim(position,incoming,desired,n/np.linalg.norm(n))
    return p,aim,first,last


def select(paths,out,limit,seed,ticks=None):
    """Sample difficult and routine requests, without resampling points."""
    groups=[[],[],[]]
    rng=np.random.default_rng(seed)
    for path in sorted(paths):
        for record in sorted(path.glob('p[0-9][0-9][0-9]/metrics.json')):
            data=json.loads(record.read_text())
            f=record.parent.with_name(record.parent.name+'_audit')/'samples.npz'
            if not f.exists() or data.get('interrupted',False):
                continue
            for i,shot in enumerate(data['aim']):
                if 'cost' not in shot:
                    continue
                cost=shot['cost'][-1]
                group=0 if cost>=1. else 1 if shot.get('change',0.)>=1.1 else 2
                groups[group].append((record,i,group,f))
    cases=[]
    by_point={}
    for g,ratio in zip(groups,(.5,.25,.25),strict=True):
        rng.shuffle(g)
        for record,i,group,f in g[:round(ratio*limit)]:
            by_point.setdefault((record,f),[]).append((i,group))
    for (record,f),rows in by_point.items():
        data=json.loads(record.read_text())
        with np.load(f) as stream:
            samples={k:stream[k] for k in stream if k.startswith(('q_','v_','t_'))}
        for i,group in rows:
            shot=data['aim'][i]
            case=recover(samples,shot,data['decisions'],ticks)
            paths=data['config'][('near','far')[case['side']]]
            folder,=[x for x in paths if Path(x).name==case['skill']]
            cases.append(dict(case,index=i,record=str(record),folder=folder,group=group))
    if not cases:
        raise ValueError('No audited shots')
    rng.shuffle(cases)
    with out.open('x') as f:
        json.dump(cases,f,allow_nan=False,indent=2)
    print(len(cases),[len(g) for g in groups])


def solve(args):
    from .g1_aim import Arm
    cases=json.loads(args.cases.read_text())
    with args.out.open('x') as f:
        for i,case in enumerate(cases[:args.limit]):
            p,aim,first,last=candidate(case,{case['skill']:Path(case['folder'])})
            arm=Arm(p,args.threads,args.fraction,args.margin,True,args.budget,args.clock,args.chain,
                    args.follow_through,selective=args.selective_brake,adaptive=args.adaptive_tangent)
            row=arm.select(first,last,aim,args.loops,args.trim,args.retries)
            result=dict(i=i,group=case['group'],skill=case['skill'],**row)
            print(json.dumps(result,allow_nan=False),file=f,flush=True)
            print(i,case['skill'],round(row['cost'][-1],5),round(row['sec'],2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--sources',type=Path,nargs='+')
    mode.add_argument('--cases',type=Path)
    parser.add_argument('--ticks',type=int)
    parser.add_argument('--chain',action='store_true')
    parser.add_argument('--adaptive-tangent',action='store_true')
    parser.add_argument('--selective-brake',type=float,default=0.)
    parser.add_argument('--follow-through',type=int,default=0)
    for k,d in dict(limit=32,seed=37233,clock=4,threads=2,loops=9,trim=8,retries=1).items():
        parser.add_argument('--'+k,type=int,default=d)
    for k,d in dict(fraction=.68,margin=.018,budget=1.86).items():
        parser.add_argument('--'+k,type=float,default=d)
    args=parser.parse_args()
    if args.sources:
        select(args.sources,args.out,args.limit,args.seed,args.ticks)
    else:
        solve(args)


if __name__=='__main__':
    main()
