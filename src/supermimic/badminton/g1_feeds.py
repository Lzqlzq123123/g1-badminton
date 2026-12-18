"""Learn from measured inbound flights and tactical requests across points.

Only the instantaneous state, arm choice, request and target interval enter
the bank. Actual outcomes, future motor commands and post-impact trajectories
are excluded. Whole sessions, rather than correlated frames, are held out.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def swing_starts(path,side):
    """Use independently reconstructed motor states on their original grid."""
    folder=path.parent.with_name(path.parent.name+'_audit')
    audit=json.loads((folder/'metrics.json').read_text())
    if (not audit['same_grid'] or audit['max_motor_q_error']!=0. or audit['max_ball_error']!=0.):
        raise ValueError('Measured starts need an exact audit')
    with np.load(folder/'samples.npz') as trace:
        times=trace[f't_{side}']
        x=np.column_stack((trace[f'q_{side}'],trace[f'v_{side}']))
    if x.shape!=(len(times),71) or not np.isfinite(times).all() or not np.all(np.diff(times)>0.):
        raise ValueError('Invalid measured motor states')
    return times,x


def examples(files,names,hand,lead,*,measured=False):
    pool=[]
    refs=[]
    for path in files:
        doc=json.loads(path.read_text())
        traces={}
        if doc['mode']!='closed_loop_rally':
            raise ValueError('Only free exchanges provide training requests')
        for k,aim in enumerate(doc['aim']):
            if doc['handedness'][aim['side']]!=hand or aim['last']-aim['first']!=lead:
                continue
            matching=[d for d in doc['decisions'] if d['side']==aim['side']
                      and abs(d.get('opportunity',-1)-.01*aim['last'])<1.e-6]
            if len(matching)!=1 or matching[0]['decision'] not in names:
                continue
            j=names.index(matching[0]['decision'])
            row=[j,*aim['position'],*aim['incoming'],*aim['outgoing'],*aim['target'],aim['flight']]
            if not np.isfinite(row).all() or not .21<row[-1]<3.:
                raise ValueError('Bad recorded flight')
            if measured:
                side=aim['side']
                if side not in traces:
                    traces[side]=swing_starts(path,side)
                times,x=traces[side]
                t=.01*aim['first']
                i=np.searchsorted(times,t-1.e-8)
                if (i>=len(times) or abs(times[i]-t)>1.e-8 or not np.isfinite(x[i]).all()
                        or abs(np.linalg.norm(x[i,3:7])-1.)>1.e-5):
                    raise ValueError(f'Missing measured start tick at {t} in {path}')
                row.extend(x[i])
            pool.append(row)
            refs.append((str(path),k))
    if not pool:
        raise ValueError('no eligible swings in the requested sessions')
    return np.array(pool),refs


class Feeds:
    def __init__(self,x,weight=.68):
        if x.ndim!=2 or x.shape[1] not in (14,85) or not len(x):
            raise ValueError('Expected a flight and optionally a 71-component measured reset')
        self.x=x
        i=x[:,0].long()
        p=torch.bincount(i)[i].float().pow(-weight)
        self.cdf=p.cumsum(0)/p.sum()
        self.cdf[-1]=1.

    @classmethod
    def load(cls,files,skills,hand,lead,device,*,measured=False):
        x,refs=examples(files,[p.name for p in skills],hand,lead,measured=measured)
        out=cls(torch.as_tensor(x,dtype=torch.float32,device=device))
        out.refs=refs
        return out

    def draw(self,n,generator):
        z=torch.rand((n,),device=self.x.device,generator=generator)
        return self.x[torch.searchsorted(self.cdf,z)]


def arrival_stats(result,target,t,valid):
    from .g1_swing_warp import integrate
    pos,_=integrate(result[:,:3],result[:,3:],t,steps=60)
    err=(pos-target).norm(dim=1)
    return dict(within_19cm=float((valid&(err<.19)).float().mean()),
                within_8cm=float((valid&(err<.08)).float().mean()),
                arrival_error=float(err[valid].mean()) if valid.any() else None)


def benchmark(opts):
    from .g1_swing_warp import NAMES,Swings,roll
    from .g1_swing_actor import restore
    torch.set_num_threads(1)
    env=None
    if opts.out.exists():
        raise FileExistsError(opts.out)
    for file in opts.files:
        state=torch.load(file,weights_only=True,map_location='cpu')
        c=state['config']
        if set(c.get('feeds') or []).intersection(map(str,opts.feeds or [])):
            raise ValueError('Cannot report training sessions as held-out')
        if env is None:
            first=c
            cfg=dict(c,skills=list(map(Path,c['skills'])),worlds=opts.worlds,feeds=opts.feeds,
                     pupil=Path(c['pupil']) if c['pupil'] else None,
                     blend=1.,share=1.,seed=opts.seed,measured=getattr(opts,'measured',False))
            env=Swings(SimpleNamespace(**cfg))
        keys=('hand','skills','pupil','arm','width','lead','extra','action_scale')
        if any(c[k]!=first[k] for k in keys):
            raise ValueError('Cannot mix incompatible policies')
        net=restore(state).to(env.device)
        models=[(str(file),net.eval())]
        if file==opts.files[0]:
            models.insert(0,('base',None))
        for level in opts.levels:
            for name,model in models:
                scores=roll(env,model,level,opts.seed)[1].tolist()
                row=dict(file=name,hand=c['hand'],seed=opts.seed,worlds=opts.worlds,
                         measured=cfg['measured'],
                         noise=level,examples=len(env.feeds.x) if env.feeds else 0,
                         **dict(zip(NAMES,scores,strict=True)))
                if env.feeds:
                    row.update(arrival_stats(env.record[:,1:7],env.sample[:,10:13],
                               env.sample[:,13:14],env.cleared))
                line=json.dumps(row,allow_nan=False)
                with opts.out.open('a') as f:
                    print(line,file=f)
                print(line,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--files',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--feeds',type=Path,nargs='+')
    parser.add_argument('--measured',action='store_true',
                        help='Start each swing in the actual approaching robot state')
    parser.add_argument('--worlds',type=int,default=4096)
    parser.add_argument('--seed',type=int,default=5527894)
    parser.add_argument('--levels',type=float,nargs='+',default=[1.,2.])
    benchmark(parser.parse_args())
