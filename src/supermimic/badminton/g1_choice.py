"""A conditional prior for G1 singles, fitted from paired skeleton sequences.

The observation is available at the swing decision. Labels include the
other player's position at the *next* contact only when there was a reply.
This is an interception zone, never an inferred ground landing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .athletes import FAMILIES

NAMES=('lin_dan','lee_chong_wei')
VERSION='skeleton-choice-1'


def linked(a,b,fps):
    from .fine_intent import LABELS
    return (a['row']+1==b['row'] and a['location']!=b['location'] and
            LABELS.get(b['label'])!='service' and -4<=b['start']-a['end']<=36 and
            .16<=(b['start']-a['start'])/fps<=2.4)


def examples(doc,bodies,lead=17):
    """Canonicalize the observed court end independently of the racket hand."""
    from .fine_intent import LABELS
    if doc.get('actuated') or doc.get('use')=='motion_only':
        return
    if {doc['near'],doc['far']}!=set(NAMES):
        raise ValueError('Missing or inconsistent match identity')
    fps=doc['fps']
    if not 20.<=fps<=60. or not 1<=lead<=40:
        raise ValueError('Invalid response interval')
    if (len(bodies)!=2 or len(bodies[0])!=len(bodies[1]) or
            any(x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x[:,:2]).all() for x in bodies)):
        raise ValueError('Expected a finite synchronized pair of 50 Hz tracks')
    events=doc['events']
    for j in range(1,len(events)):
        prev,curr=events[j-1:j+1]
        if not linked(prev,curr,fps):
            continue
        side=('Lower Half','Upper Half').index(curr['location'])
        hand=NAMES.index(doc[('near','far')[side]])
        sign=1.-2.*side
        family=LABELS.get(curr['label'])
        previous=LABELS.get(prev['label'])
        if family not in FAMILIES or previous not in (*FAMILIES,'service'):
            continue
        age=(curr['start']-prev['start'])/fps
        if age<=lead*.01:
            continue
        # Last available observation on the measured clock. Estimate the
        # root speed by a backward difference, including no future frames.
        frame=int(np.floor(((curr['start']-doc['original_frame'])/fps-lead*.01)*50.+1.e-8))
        if not 5<=frame<len(bodies[0]):
            continue

        def root(slot):
            x=bodies[slot]
            p=x[frame,:2]
            return (sign*np.r_[p,(p-x[frame-5,:2])*10.]).tolist()

        z,dt=-1,None
        if j+1<len(events) and linked(curr,events[j+1],fps):
            reply=events[j+1]
            k=round((reply['start']-doc['original_frame'])*50./fps)
            if 0<=k<len(bodies[0]):
                x,y=sign*bodies[1-side][k,:2]
                if x>0.:
                    z=3*int(np.searchsorted([2.83,4.18],x,side='right'))
                    z+=int(np.searchsorted([-.63,.63],y,side='right'))
                    dt=(reply['start']-curr['start'])/fps
        yield dict(clip=doc['index'],fixture=doc.get('fixture',7),row=curr['row'],
                   hand=hand,own=root(side),other=root(1-side),frame=frame,age=age,
                   previous=(*FAMILIES,'service').index(previous),family=FAMILIES.index(family),
                   zone=z,duration=dt)


def read(bank,lead):
    rows=dict(train=[],validation=[])
    seen=set()
    for path in sorted(bank.glob('point_*.json')):
        doc=json.loads(path.read_text())
        if doc['split'] not in rows or doc.get('actuated') or doc.get('use')=='motion_only':
            continue
        for ev in doc['events']:
            key=(doc.get('fixture',7),ev['row'])
            if key in seen:
                raise ValueError('Same stroke in multiple examples or splits')
            seen.add(key)
        bodies=[]
        for name in ('near','far'):
            with np.load(path.with_name(path.stem+'_'+name+'.npz')) as arr:
                bodies.append(arr['x'][:,:2])
        rows[doc['split']].extend(examples(doc,bodies,lead))
    if not all(rows.values()):
        raise ValueError('Need both training and validation rallies')
    return rows


def features(hand,own,other,age,previous):
    # In the deployed G1 court, left is the near side and right the far side.
    sign=(1.-2.*hand[:,None])
    a,b=sign*own,sign*other
    return torch.cat(((a[:,0:1]+3.5)*.68,a[:,1:2]*.83,a[:,2:]*.54,
                      (b[:,0:1]-3.5)*.68,b[:,1:2]*.83,b[:,2:]*.54,
                      2.*(age[:,None]-.9),
                      (previous[:,None]==torch.arange(8,device=hand.device)).float(),
                      (hand[:,None]==torch.arange(2,device=hand.device)).float()),1).clamp(-3.,3.)


def tempo(seconds):
    return (seconds>=.67).long()+(seconds>=.98).long()+(seconds>=1.29).long()


def partition(family,zone,dt,valid):
    """Precompute the multiplicity of each legal family, zone and tempo."""
    if not (family.shape==zone.shape==dt.shape==valid.shape and valid.any(-1).all()
            and ((family>=0)&(family<7)&(zone>=0)&(zone<9)&(dt>0.)).all()):
        raise ValueError('Invalid action group or no admissible option')
    when=tempo(dt)
    code=(family*9+zone)*4+when
    copies=((code[...,None]==code[...,None,:])&valid[...,None,:]).sum(-1)
    same=family[...,None,:]==torch.arange(7,device=family.device)[:,None]
    return (family,family*13+zone,family*13+9+when,copies.float().clamp_min(1.).log(),
            same&valid[...,None,:],valid)


def project(logits,outcomes,ix):
    family,z,t,duplicates,same,valid=ix
    flat=outcomes.flatten(1)
    # The observed likelihood of each family is preserved across a change
    # in the number of reachable receiving stances.
    score=flat.gather(1,z)+flat.gather(1,t)-duplicates
    mass=score[:,None].masked_fill(~same,-1.e4).logsumexp(-1)
    action=score+(logits-mass).gather(1,family)
    return action.masked_fill(~valid,-1.e4).log_softmax(1)


class Choice(nn.Module):
    """Shared context features and distinct response heads for both players."""
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(19,48),nn.Tanh(),nn.Dropout(.14),
                                nn.Linear(48,32),nn.SiLU())
        self.shared=nn.Linear(32,20)
        self.personal=nn.Linear(32,2*20)
        self.conditional=nn.Parameter(torch.zeros(7,13))
        self.player_adjustment=nn.Parameter(torch.zeros(2,7,13))

    def forward(self,x):
        h=self.body(x)
        who=x[:,-2:]
        pair=self.personal(h).reshape(-1,2,20)
        out=self.shared(h)+.55*(who[...,None]*pair).sum(1)
        targets=out[:,None,7:]+self.conditional[None]
        targets=targets+.50*(who@self.player_adjustment.flatten(1)).reshape(-1,7,13)
        return out[:,:7],targets

    def archive(self,lead):
        return dict(version=VERSION,players=list(NAMES),lead=lead,families=list(FAMILIES),
                    model={k:v.detach().cpu() for k,v in self.state_dict().items()})

    @classmethod
    def restore(cls,doc,device,lead):
        if (doc.get('version')!=VERSION or doc.get('lead')!=lead or
                doc.get('players')!=list(NAMES) or doc.get('families')!=list(FAMILIES)):
            raise ValueError('Mismatched tactical model, handedness or command clock')
        with torch.random.fork_rng(devices=[]):
            model=cls()
        model.load_state_dict(doc['model'])
        return model.eval().requires_grad_(False).to(device)


class Prior:
    """Apply a frozen player prior to a live, unmodified action catalogue."""
    def __init__(self,book,state,weight):
        if not 0.<weight<=1.:
            raise ValueError('Expected a positive mixture no greater than one')
        self.net=Choice.restore(state,book.device,book.lead)
        self.weight=weight
        side=torch.arange(2,device=book.device)[:,None,None]
        dest=book.root[1-side,book.dest]
        x=dest[...,0].abs()
        y=dest[...,1]*(1.-2.*side)
        zone=3*((x>=2.83).long()+(x>=4.18).long())+(y>=-.63).long()+(y>=.63).long()
        self.ix=partition(book.family,zone,book.duration,book.legal)

    def __call__(self,pair,own,other,age,previous,intent):
        x=features(pair[0],own,other,age,previous)
        f,u=self.net(x)
        # Pace is an auxiliary prediction. The measured continuous timing
        # model in g1_rhythm already handles duration in the action prior.
        u=u.clone()
        u[:,:,9:]=0.
        observed=project(f,u,[z[pair] for z in self.ix])
        return torch.lerp(intent,observed,self.weight)


def tensors(rows):
    def values(k,dtype=torch.long):
        return torch.tensor([r[k] for r in rows],dtype=dtype)
    hand=values('hand')
    sign=(1.-2.*hand[:,None])
    x=features(hand,sign*values('own',torch.float32),sign*values('other',torch.float32),
               values('age',torch.float32),values('previous'))
    seconds=torch.tensor([r['duration'] or 0. for r in rows])
    dt=torch.where(seconds>0.,tempo(seconds),-1)
    return x,hand,values('family'),values('zone'),dt


def folds(rows,count,seed):
    clips=np.array(sorted(set(r['clip'] for r in rows)))
    if not 2<=count<=len(clips):
        raise ValueError('Need at least two whole rally groups')
    np.random.default_rng(seed).shuffle(clips)
    group={c:i%count for i,c in enumerate(clips)}
    return np.array([group[r['clip']] for r in rows])


def fit(rows,epochs,seed):
    if epochs<1 or not rows:
        raise ValueError('Training examples and epochs required')
    torch.manual_seed(seed)
    model=Choice().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.014,weight_decay=.085)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.001)
    x,_,family,zone,dt=tensors(rows)
    keep=zone>=0
    order=torch.arange(len(family))
    for _ in range(epochs):
        noisy=x.clone()
        noisy[:,:9]+=torch.randn_like(x[:,:9])*.082
        # During play, incoming families are inferred from flight and are
        # sometimes uncertain. Do not make them a perfect control signal.
        noisy[:,9:17]*=(torch.rand(len(x),1)>.10)
        logits,targets=model(noisy)
        loss=F.cross_entropy(logits,family,label_smoothing=.035)
        if keep.any():
            c=targets[order[keep],family[keep]]
            loss=loss+.76*F.cross_entropy(c[:,:9],zone[keep],label_smoothing=.075)
            loss=loss+.63*F.cross_entropy(c[:,9:],dt[keep],label_smoothing=.06)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        decay.step()
    return model.eval()


def baseline(rows,target):
    """Player-only frequencies. Destination and pace are conditional on shot type."""
    _,hand,f,z,dt=tensors(rows)
    n=torch.zeros((2,7))
    n.index_put_((hand,f),torch.ones(len(f)),accumulate=True)
    answered=z>=0
    counts=torch.zeros(2,7,13)
    for labels in (z,dt+9):
        counts.index_put_((hand[answered],f[answered],labels[answered]),
                          torch.ones(int(answered.sum())),accumulate=True)
    other=tensors(target)[1]
    return (n[other]+.5).log(),(counts[other]+.5).log()


@torch.no_grad()
def quality(rows,logits,prior):
    _,hand,family,zone,dt=tensors(rows)
    output={}
    j=torch.arange(len(hand))
    for h,key in enumerate((*NAMES,'pooled')):
        who=hand==h if h<2 else hand>=0
        stats={}
        for name,label,part in (('family',family,None),('zone',zone,slice(0,9)),
                                 ('tempo',dt,slice(9,13))):
            keep=who&(label>=0)
            if not keep.any():
                continue
            truth=label[keep]
            one={'n':int(keep.sum())}
            for (f,u),prefix in [(logits,''),(prior,'prior_')]:
                value=(f if part is None else u[j,family,part])[keep]
                one[prefix+'nll']=float(F.cross_entropy(value,truth))
                one[prefix+'accuracy']=float((value.argmax(1)==truth).float().mean())
            stats[name]=one
        output[key]=stats
    return output


def evaluate(bank,out,lead,epochs,count,seed):
    torch.set_num_threads(1)
    data=read(bank,lead)
    train,dev=data['train'],data['validation']
    group=folds(train,count,seed)
    pooled=[]
    predictions=[]
    priors=[]
    for i in range(count):
        fit_rows=[r for r,g in zip(train,group,strict=True) if g!=i]
        test_rows=[r for r,g in zip(train,group,strict=True) if g==i]
        model=fit(fit_rows,epochs,seed+i+1)
        with torch.no_grad():
            predictions.append(model(tensors(test_rows)[0]))
            priors.append(baseline(fit_rows,test_rows))
        pooled.extend(test_rows)
    def cat(arr):
        return tuple(torch.cat(p) for p in zip(*arr,strict=True))
    oof=quality(pooled,cat(predictions),cat(priors))
    model=fit(train,epochs,seed)
    with torch.no_grad():
        holdout=quality(dev,model(tensors(dev)[0]),baseline(train,dev))
    source={key:dict(clips=sorted(set(r['clip'] for r in rows)),
                     examples=len(rows),by_player=[sum(r['hand']==h for r in rows) for h in range(2)],
                     answers=sum(r['zone']>=0 for r in rows))
            for key,rows in data.items()}
    metrics=dict(bank=str(bank),source=source,grouped_folds=count,epochs=epochs,seed=seed,
                 lead=lead,version=VERSION,out_of_fold=oof,validation=holdout)
    out.mkdir(parents=True,exist_ok=False)
    (out/'report.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    torch.save(dict(model.archive(lead),training_clips=source['train']['clips'],
                    fixtures=sorted(set(r['fixture'] for r in train)),motion_only_excluded=True,
                    examples=len(train),epochs=epochs,seed=seed),out/'choice.pt')
    print(json.dumps(dict(out_of_fold=oof['pooled'],validation=holdout['pooled']),allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--lead',type=int,default=17)
    parser.add_argument('--epochs',type=int,default=72)
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--seed',type=int,default=8917)
    args=parser.parse_args()
    evaluate(args.bank,args.out,args.lead,args.epochs,args.folds,args.seed)


if __name__=='__main__':
    main()
