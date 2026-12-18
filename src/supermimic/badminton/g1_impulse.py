"""Calibrate stochastic training impulses on executed native motor solves.

Training-only simulator. Learn when a *selected* swing misses the shuttle,
or departs from its requested impulse, on held-out opening seed groups.
The native court has no dependency on this model. It still integrates the
actual reacting bodies and the shuttle at every step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .g1_response import encode


def frame(velocity):
    # Both libraries put the long side of the court on world X. Preserve
    # the sign of the lateral component, including on the far half.
    scale=velocity.norm(dim=1,keepdim=True).clamp_min(1.e-7)
    normal=velocity/scale
    s=torch.where(normal[:,0]<0.,-1.,1.)
    a,b,c=normal.unbind(1)
    horizontal=(a*a+b*b).sqrt()
    safe=horizontal.clamp_min(1.e-12)
    x=torch.where(horizontal>0.,-b*s/safe,0.)
    y=torch.where(horizontal>0.,a*s/safe,1.)
    across=torch.stack([x,y,torch.zeros_like(c)],dim=1)
    loft=torch.linalg.cross(normal,across)*s[:,None]
    return torch.stack((normal,across,loft),dim=1),scale


def local(incoming,desired,actual):
    axes,scale=frame(desired-incoming)
    return (axes@(actual-desired).unsqueeze(-1)).squeeze(-1)/scale


def launch(incoming,desired,error):
    axes,scale=frame(desired-incoming)
    return desired+scale*(error[:,None,:]@axes).squeeze(1)


def label(aim,hits):
    matched=[h for h in hits if h['side']==aim['side'] and abs(h['time']-.01*aim['last'])<.044]
    if len(matched)>1:
        raise ValueError('Ambiguous swing')
    if not matched:
        return 3,aim['outgoing']
    actual=np.asarray(matched[0]['outgoing'])
    delta=np.subtract(aim['outgoing'],aim['incoming'])
    if not np.isfinite(delta).all() or not np.isfinite(actual).all() or np.linalg.norm(delta)<.001:
        raise ValueError('Invalid impulse')
    deviation=np.linalg.norm(actual-aim['outgoing'])/np.linalg.norm(delta)
    return int(deviation>.002)+int(deviation>.05),actual.tolist()


def catalog(error,y,size=4096):
    """Sample triples preserving correlation of speed, angle and elevation."""
    if error.shape!=(len(y),3) or size<=0 or not torch.isfinite(error).all():
        raise ValueError('Need finite local impulse errors')
    result=error.new_zeros((4,size,3))
    for j in range(3):
        group=error[y==j]
        if not len(group):
            raise ValueError('Incomplete error classes')
        result[j]=group[torch.randint(len(group),(size,),device=y.device)]
    return result


class Risk(nn.Module):
    def __init__(self,width,bank):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,32),
                                  nn.SiLU(),nn.Linear(32,4))
        self.register_buffer('mean',torch.zeros(width))
        self.register_buffer('std',torch.ones(width))
        self.register_buffer('bank',bank)

    def forward(self,x):
        return self.hidden(((x-self.mean)/self.std).clamp(-5.,5.))

    @classmethod
    def load(cls,path,device):
        state=torch.load(path,map_location='cpu',weights_only=True)
        model=cls(len(state['mean']),state['bank'])
        model.load_state_dict(state)
        return model.requires_grad_(False).to(device).eval()

    @torch.no_grad()
    def sample(self,state,source,face,desired,base,weight):
        if not 0.<=weight<=1.:
            raise ValueError('Choose a mixture probability in [0,1]')
        p=self(encode(state,source,face,desired)).softmax(-1)
        random=torch.rand((len(state),3),device=state.device)
        group=(random[:,:1]>=p.cumsum(1)[:,:3]).sum(1)
        j=(random[:,1]*self.bank.shape[1]).long()
        actual=launch(state[:,3:],desired,self.bank[group,j])
        draw=random[:,2]<weight
        return torch.where(draw[:,None],actual,base),~(draw&(group==3))


def collect(root,holdout):
    # Do not count linked archives, continued matches or repeat treatments
    # of identical requests twice. Hold out entire families of openings.
    groups=[{},{}]
    examples=[{},{}]
    docs={}
    for f in sorted(root.glob('*/p[0-9][0-9][0-9]/metrics.json')):
        m=json.loads(f.read_text())
        cfg=m.get('config',{})
        aims=m.get('aim',[])
        if (m.get('mode')!='closed_loop_rally' or m.get('interrupted') or
                cfg.get('swings') or not cfg.get('actors') or not aims or
                not aims[0].get('evaluations') or 'service' in m):
            continue
        group=int(cfg['seed']//10000 in holdout)
        rows=examples[group]
        before=len(rows)
        for r,a in zip(m['requests'],aims,strict=True):
            if r['who']!=a['side']:
                raise ValueError('Mismatched native action')
            path=Path(cfg[('near','far')[r['who']]][r['skill']])
            if path not in docs:
                meta=json.loads((path/'metrics.json').read_text())
                with np.load(path/'control.npz') as d:
                    docs[path]=[meta['point'],d['hits'][meta['lead'],4:8].tolist()]
            point,face=docs[path]
            measured=a['position']+a['incoming']
            target=a['outgoing']
            key=tuple(np.round(point+face+measured+target,6))
            rows.setdefault(key,(measured,point,face,target,*label(a,m['hits'])))
        if len(rows)>before:
            groups[group][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    # Initial actions can be exactly identical across different seeds.
    for key in examples[0].keys()&examples[1].keys():
        del examples[0][key]
    def tensors(rows):
        if not rows:
            raise ValueError('Missing disjoint motor trials')
        x,s,h,v,y,m=[torch.tensor(t,dtype=torch.float32)
                     for t in zip(*rows.values(),strict=True)]
        return encode(x,s,h,v),y.long(),local(x[:,3:],v,m)
    return [tensors(row) for row in examples],groups


@torch.no_grad()
def metrics(p,y):
    miss=(y==3).float()
    inexact=(y>0).float()
    one=nn.functional.one_hot(y,4).float()
    return dict(count=len(y),counts=torch.bincount(y,minlength=4).tolist(),
                observed=one.mean(0).tolist(),mean_forecast=p.mean(0).tolist(),
                nll=float(nn.functional.nll_loss(p.clamp_min(1.e-8).log(),y)),
                brier=float((p-one).square().sum(1).mean()),
                miss_brier=float((miss-p[:,3]).square().mean()),
                inexact_brier=float((inexact-(1.-p[:,0])).square().mean()))


def train(train,valid,steps):
    x,y,errors=train
    a,b,_=valid
    model=Risk(x.shape[1],catalog(errors,y))
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(.15))
    opt=torch.optim.AdamW(model.parameters(),lr=.0035,weight_decay=.075)
    for i in range(steps):
        j=torch.randint(len(x),(192,))
        opt.zero_grad(set_to_none=True)
        prediction=model(x[j]+torch.randn_like(x[j])*.034*model.std)
        nn.functional.cross_entropy(prediction,y[j]).backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    model.eval()
    baseline=nn.functional.one_hot(y,4).float().mean(0)
    report=dict(train=metrics(model(x).softmax(-1),y),
                valid=metrics(model(a).softmax(-1),b),
                constant=metrics(baseline.expand(len(b),4),b))
    return model,report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--holdout',type=int,nargs='+',required=True)
    p.add_argument('--steps',type=int,default=450)
    p.add_argument('--seed',type=int,default=91264)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    (training,test),source=collect(args.root,args.holdout)
    model,report=train(training,test,args.steps)
    print(json.dumps(report,allow_nan=False),flush=True)
    report.update(sources=source,config=vars(args))
    args.out.mkdir(exist_ok=False,parents=True)
    torch.save(model.state_dict(),args.out/'risk.pt')
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False,default=str))


if __name__=='__main__':
    main()
