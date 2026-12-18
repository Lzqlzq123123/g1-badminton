"""Causal player choices from preceding exchanges in the labelled matches."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .athletes import FAMILIES


STEPS=6
SERVE=7
TRAIN=frozenset(f'match{i:02}.csv' for i in (1,2,3,4,7,8,9))


def history(event,rows,fps):
    """Return chronological (observed family, interval) tokens.

    The target's type, any 'return of ...' qualifier and every later row are
    hidden. Intervals end at the current requested contact, never after it.
    """
    from .fine_intent import LABELS
    i=event['row']-1
    if (not 0<=i<len(rows) or not 20.<=fps<=60. or
            int(rows[i]['start'])!=event['start_frame']):
        raise ValueError('Inconsistent response time or frame rate')
    result=[]
    for j in range(i-1,max(-1,i-STEPS-1),-1):
        a,b=rows[j:j+2]
        name=LABELS.get(a['label'])
        gap=int(b['start'])-int(a['end'])
        dt=(int(b['start'])-int(a['start']))/fps
        if (a['location']==b['location'] or name is None or
                not -4<=gap<=36 or not .16<=dt<=2.4):
            break
        code=SERVE if name=='service' else FAMILIES.index(name)
        result.append((code,dt))
        if code==SERVE:
            break
    return result[::-1]


def samples(events,rows,rates,*,split='train'):
    from .fine_intent import LIN,LEE
    seen=set()
    records=[]
    for e in events:
        if e['split']!=split:
            continue
        key=e['source_member']
        if (key,e['row']) in seen:
            raise ValueError('Duplicate tactical training label')
        seen.add((key,e['row']))
        if split=='train' and key not in TRAIN:
            raise ValueError('Unverified or held-out fixture')
        h=history(e,rows[key],rates[key])
        if h:
            records.append((key,(LIN,LEE).index(e['player']),FAMILIES.index(e['family']),h))
    return records


def blank(n,device):
    return torch.full((n,STEPS,2),-1.,device=device)


def append(h,previous,age):
    tail=torch.where((previous==SERVE)[:,None,None],-1.,h[:,1:])
    return torch.cat([tail,torch.stack([previous.float(),age],1)[:,None]],1)


def context(log,previous,age):
    """Match the training context from the public record of this point only."""
    h=blank(1,'cpu')
    for row in log[-(STEPS-1):]:
        h=append(h,torch.tensor([row['previous_family']]),
                 torch.tensor([row['incoming_seconds']]))
    return append(h,torch.tensor([previous]),torch.tensor([age]))


def tilt(logp,scores,family,weight):
    """Reweight feasible families without changing aim preferences within one."""
    if not 0.<=weight<=1.:
        raise ValueError('Sequence weight must be in [0,1]')
    if weight==0.:
        return logp
    marginal=torch.zeros_like(scores).scatter_add_(1,family,logp.exp())
    correction=(scores.log_softmax(1)-marginal.clamp_min(1.e-9).log()).clamp(-2.4,2.4)
    adjusted=logp+weight*correction.gather(1,family)
    return adjusted.masked_fill(logp < -100.,-1.e4).log_softmax(1)


class Sequence(nn.Module):
    """Finite memory avoids carrying tactical state across a serve or a reset."""
    def __init__(self):
        super().__init__()
        self.register_buffer('types',torch.cat([torch.zeros(1,8),torch.eye(8)]))
        self.register_buffer('centres',torch.tensor([.33,.59,.81,1.09,1.41,1.8]))
        self.encoder=nn.GRU(14,32,batch_first=True)
        self.hand=nn.Embedding(2,8)
        self.current=nn.Sequential(nn.Linear(54,48),nn.SiLU(),nn.Dropout(.13),nn.Linear(48,7))

    def forward(self,h,side):
        code=h[:,:,0].long()+1
        time=h[:,:,1:]
        timing=torch.exp(-((time-self.centres)/.235).square())*(code>0).unsqueeze(2)
        x=torch.cat([self.types[code],timing],2)
        _,hidden=self.encoder(x)
        return self.current(torch.cat([x[:,-1],hidden[0],self.hand(side)],1))


def restore(state,device):
    files=set(state['fixtures'])
    if state['version']!=1 or not files or not files<=TRAIN:
        raise ValueError('Incompatible sequence model or invalid training split')
    model=Sequence()
    model.load_state_dict(state['state'])
    return model.to(device).requires_grad_(False).eval()


def tensors(rows):
    h=blank(len(rows),'cpu')
    for i,row in enumerate(rows):
        h[i,-len(row[3]):]=torch.tensor(row[3])
    return h,torch.tensor([x[1] for x in rows]),torch.tensor([x[2] for x in rows])


def train(records,seed,epochs,validation=(),*,initial=None,anonymous=False):
    torch.manual_seed(seed)
    policy=Sequence()
    if anonymous:
        if initial is not None or any(r[1] is not None for r in records):
            raise ValueError('Anonymous pretraining does not use player assignments')
        policy.hand.weight.requires_grad_(False).zero_()
        records=[(r[0],0,r[2],r[3]) for r in records]
    if initial is not None:
        policy.load_state_dict(initial)
    h,side,y=tensors(records)
    opt=torch.optim.AdamW(policy.parameters(),lr=.004,weight_decay=.033)
    predictions={}
    if validation:
        x,who,_=tensors(validation)
    for e in range(1,max(epochs)+1):
        policy.train()
        for j in torch.randperm(len(y)).split(512):
            # Do not rely on frame-perfect or complete tactical history.
            clip=h[j].clone()
            cut=torch.rand(len(j))<.12
            clip[cut,:-1]=-1.
            clip[:,:,1]+=torch.randn_like(clip[:,:,1])*.026
            loss=nn.functional.cross_entropy(policy(clip,side[j]),y[j],label_smoothing=.028)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(),1.5)
            opt.step()
        if e in epochs and validation:
            policy.eval()
            with torch.no_grad():
                predictions[e]=policy(x,who).log_softmax(1)
    return policy.eval(),predictions


def metrics(rows,lp):
    _,side,y=tensors(rows)
    def score(mask):
        truth=y[mask]
        pred=lp[mask]
        if not len(truth):
            return None
        return dict(n=len(truth),nll=float(nn.functional.nll_loss(pred,truth)),
                    accuracy=float((pred.argmax(1)==truth).float().mean()))
    return dict(both=score(side>=0),left=score(side==0),right=score(side==1))


def baseline(train,validation):
    """Smoothed player-specific transition model fitted on the other matches."""
    n=np.zeros((2,8,7))
    for _,hand,label,h in train:
        n[hand,h[-1][0],label]+=1.
    shared=n.sum(0,keepdims=True)+.35
    adjusted=n+12.*shared/shared.sum(-1,keepdims=True)
    prob=adjusted/adjusted.sum(-1,keepdims=True)
    return torch.tensor(np.array([prob[x[1],x[3][-1][0]] for x in validation])).log().float()


def fit(root,metadata,out,seed=181204):
    from .fine_intent import parse_fine
    torch.set_num_threads(1)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    events,_=parse_fine(root)
    clocks=json.loads(metadata.read_text())
    rates={k:float(Fraction(v['r_frame_rate'])) for k,v in clocks.items()}
    rows={}
    for name in TRAIN:
        with (root/'source'/'fine_badminton'/name).open() as f:
            rows[name]=list(csv.DictReader(f))
    data=samples(events,rows,rates)
    grid=[18,30,43,59,76]
    val=[]
    by_epoch={j:[] for j in grid}
    simple=[]
    fixtures=sorted(set(x[0] for x in data))
    for i,name in enumerate(fixtures):
        a=[x for x in data if x[0]!=name]
        b=[x for x in data if x[0]==name]
        _,pred=train(a,seed+1+i,grid,b)
        for e in grid:
            by_epoch[e].append(pred[e])
        simple.append(baseline(a,b))
        val.extend(b)
        print(name,len(a),len(b),flush=True)
    cross={e:metrics(val,torch.cat(lp)) for e,lp in by_epoch.items()}
    best=min(grid,key=lambda e:cross[e]['both']['nll'])
    full,_=train(data,seed,[best])
    report=dict(steps=STEPS,fixtures=fixtures,seed=seed,epochs=best,train=len(data),
                contexts=np.bincount([len(r[-1]) for r in data],minlength=STEPS+1).tolist(),
                validation=cross,transition=metrics(val,torch.cat(simple)))
    torch.save(dict(version=1,fixtures=fixtures,state=full.state_dict()),out/'sequence.pt')
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(epochs=best,model=cross[best],transition=report['transition'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--metadata',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    fit(args.root,args.metadata,args.out)
