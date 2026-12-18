"""Predict whether the real G1 arm solver can meet a proposed request.

Training labels are drawn from completed physical solves, including rejected
alternatives. The actor sees only the measured incoming flight, nominal skill
geometry and the requested outgoing velocity. No final ball, score, recovery
time or opposing action enters the model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def attempts(req,aim):
    probs=req['intents']
    loss=aim['evaluations']
    winner=req['option']
    if (req['who']!=aim['side'] or not 0<=winner<len(loss)<=len(probs)
            or not np.isfinite(loss).all() or min(loss)<0.):
        raise ValueError('Mismatched physical solves')
    intervals=req.get('net_intervals',[p['interval'] for p in probs])
    if (len(intervals)!=len(probs) or abs(aim['flight']-intervals[winner])>1.e-6
            or not np.allclose(aim['target'],probs[winner]['requested'],atol=1.e-6,rtol=0.)):
        raise ValueError('An evaluated command does not match its target')
    return [dict(state=aim['position']+aim['incoming'],target=probs[i]['requested'],
                 interval=intervals[i],success=cost<.012) for i,cost in enumerate(loss)]


def partition(train,valid):
    def read(folders):
        data={}
        for folder in folders:
            for path in sorted(folder.glob('p*/metrics.json')):
                if not path.parent.name[1:].isdigit():
                    continue
                row=json.loads(path.read_text())
                if not row.get('interrupted',False):
                    data[path]=row
        return data
    x,y=read(train),read(valid)
    def seeds(rows):
        return {r['config']['seed'] for r in rows.values()}
    if not x or not y:
        raise ValueError('Require two non-empty samples')
    if seeds(x)&seeds(y):
        raise ValueError('Opening seeds overlap between data partitions')
    return x,y


def encode(state,source,face,desired):
    """Each row is one request or a set of alternative velocities."""
    if desired.ndim==3:
        state,source,face=(x[:,None].expand(-1,desired.shape[1],-1) for x in (state,source,face))
    pos,vel=state[...,:3],state[...,3:]
    d=desired-vel
    normal=nn.functional.normalize(d,dim=-1)
    speed=(normal*vel).sum(-1,keepdim=True)+d.norm(dim=-1,keepdim=True)*.612
    gap=pos-source
    angle=normal-face[...,:3]
    reach=(speed-face[...,3:])*.125
    return torch.cat((source*.45,face[...,:3],face[...,3:]*.08,vel*.18,desired*.058,
                      gap*11.,angle*3.,reach,angle.norm(dim=-1,keepdim=True)*3.,reach.abs(),
                      gap.norm(dim=-1,keepdim=True)*10.),-1).clamp(-5.,5.)


def preference(model,state,source,face,velocity,inverse):
    """Predict each option before the actor commits any continuous offsets."""
    shift=(state[:,:3]-source)[:,None,:,None]
    requested=velocity-(inverse@shift).squeeze(-1)
    return model.score(state,source,face,requested)


def adjust(logits,p,weight):
    """A soft log-prior. A difficult action always remains playable."""
    return (logits+weight*torch.log(.05+.95*p)).log_softmax(-1)


class Response(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),
                                   nn.Linear(24,1))
        self.register_buffer('mean',torch.zeros(width))
        self.register_buffer('std',torch.ones(width))

    def forward(self,x):
        return self.network(((x-self.mean)/self.std).clamp(-4.,4.)).squeeze(-1)

    @classmethod
    def load(cls,state,device):
        obj=cls(len(state['mean']))
        obj.load_state_dict(state)
        obj.requires_grad_(False)
        return obj.to(device).eval()

    def score(self,state,source,face,desired):
        return self(encode(state,source,face,desired)).sigmoid()


def dataset(part):
    from .video_flight import shoot
    refs={}
    examples={}
    for path,d in part.items():
        if d.get('mode')!='closed_loop_rally' or d['config'].get('swings'):
            raise ValueError(f'Require an unmodified physical arm solver at {path}')
        for req,aim in zip(d['requests'],d['aim'],strict=True):
            file=Path(d['config'][('near','far')[req['who']]][req['skill']])
            if file not in refs:
                doc=json.loads((file/'metrics.json').read_text())
                with np.load(file/'control.npz') as f:
                    refs[file]=[doc['point'],f['hits'][doc['lead'],4:8].tolist()]
            for item in attempts(req,aim):
                row=[*refs[file],item['state'],item['target'],item['interval']]
                key=tuple(np.round(np.concatenate([np.atleast_1d(x) for x in row]),6))
                examples.setdefault(key,(*row,item['success']))
    if not examples:
        raise ValueError('No arm alternatives found')
    source,heading,x,target,dt,y=map(np.asarray,zip(*examples.values(),strict=True))
    desired=shoot(target-x[:,:3],dt,steps=56)
    def vec(x):
        return torch.as_tensor(x,dtype=torch.float32)
    features=encode(*map(vec,(x,source,heading,desired)))
    if not torch.isfinite(features).all():
        raise ValueError('Invalid flight geometry')
    return features,vec(y)


@torch.no_grad()
def metrics(pred,y):
    if y.min()==y.max():
        raise ValueError('Both outcomes required in a validation set')
    wins=pred[y>.5,None]-pred[y<.5]
    return dict(count=len(y),positive=float(y.mean()),accuracy=float(((pred>=.5)==y.bool()).float().mean()),
                auc=float((wins.gt(0).float()+wins.eq(0).float()*.5).mean()),
                brier=float((pred-y).square().mean()),
                log_loss=float(nn.functional.binary_cross_entropy(pred,y)))


def fit(x,y,steps):
    model=Response(x.shape[-1])
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(.17))
    optim=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.04)
    for i in range(steps):
        j=torch.randint(len(y),(192,))
        p=model(x[j]+.032*torch.randn_like(x[j])*model.std)
        cost=nn.functional.binary_cross_entropy_with_logits(p,.98*y[j]+.01)
        optim.zero_grad(set_to_none=True)
        cost.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
    return model.eval()


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--train',type=Path,nargs='+',required=True)
    a.add_argument('--valid',type=Path,nargs='+',required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--seed',type=int,default=71291)
    a.add_argument('--steps',type=int,default=240)
    args=a.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train,valid=partition(args.train,args.valid)
    x,y=dataset(train)
    v,z=dataset(valid)
    model=fit(x,y,args.steps)
    report=dict(train=metrics(model(x).sigmoid(),y),valid=metrics(model(v).sigmoid(),z),
                constant=metrics(torch.full_like(z,y.mean()),z),steps=args.steps,seed=args.seed)
    print(json.dumps(report,allow_nan=False),flush=True)
    for name,group in [('train',train),('valid',valid)]:
        report[name]['inputs']={str(k):hashlib.sha256(k.read_bytes()).hexdigest() for k in group}
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2))
    torch.save(model.state_dict(),args.out/'solver.pt')


if __name__=='__main__':
    main()
