"""Learn a two-pulse swing proposal from completed native matches.

The proposal is evaluated alongside the ordinary controller. Only the
controller with lower contact residual on a separate full-rate physical
rollout initializes the online optimizer. The shuttle, pose and clock of
a new match are never obtained from another match.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

LEAD=17


@lru_cache(maxsize=1)
def projector():
    t=(np.arange(LEAD)+.5)/LEAD
    return np.linalg.pinv(np.stack([np.sin(np.pi*t),.5-.5*np.cos(np.pi*t)],1))


def project(hand,command,span):
    if hand not in ('left','right') or command.shape!=(LEAD,29) or span.shape!=(29,):
        raise ValueError('Expected a 170 ms, 29-joint command')
    j=15 if hand=='left' else 22
    return (projector()@(command[:,j:j+7]/span[j:j+7])).reshape(-1)


def encode(state,aim):
    x=state.copy()
    if x.shape!=(71,) or not np.isfinite(x).all():
        raise ValueError('A measured free-base state is required')
    r=x[3:7]
    if r[np.argmax(np.abs(r))]<0.:
        r*=-1.
    speed=float((aim.normal@aim.incoming)+.615*np.linalg.norm(aim.outgoing-aim.incoming))
    return np.r_[aim.position,aim.normal,speed,aim.incoming,aim.outgoing,x]


def samples(folder,spans):
    """Only use time-aligned swings that actually hit at the intended tick."""
    from .g1_aim import Aim
    sub=folder.with_name(folder.name+'_audit')
    info=json.loads((folder/'metrics.json').read_text())
    audit=json.loads((sub/'metrics.json').read_text())
    if (info['mode']!='closed_loop_rally' or info['assisted'] or not audit['same_grid']
            or audit['max_ball_error'] or audit['max_motor_q_error']
            or info.get('config',{}).get('lead')!=LEAD):
        return
    seed=int(info['config']['seed'])
    decisions={(int(round(100*d['opportunity'])),d['side']):d for d in info['decisions']
               if 'opportunity' in d}
    with np.load(folder/'pair.npz')as p, np.load(sub/'samples.npz')as trace:
        for j,h in enumerate(info['handedness']):
            key=str(j)
            xy=trace['q_'+key]
            speed=trace['v_'+key]
            time=trace['t_'+key]
            ticks=p['motor_ticks_'+key]
            command=p['motor_'+key]
            for a in info['aim']:
                if a['side']!=j:
                    continue
                start,end=a['first'],a['last']
                if end-start!=LEAD or a['cost'][-1]>.025 or (end,j) not in decisions:
                    continue
                shot=next((r for r in info['hits'] if r['side']==j and
                           abs(r['time']-.01*end)<.001),None)
                if shot is None or np.linalg.norm(np.subtract(shot['outgoing'],a['outgoing']))>1.:
                    continue
                index=int(np.searchsorted(time,start*.01-1.e-7))
                if (index>=len(time) or abs(time[index]-.01*start)>1.e-7
                        or not np.array_equal(ticks[start:end],np.arange(start,end)*20)):
                    continue
                state=np.r_[xy[index],speed[index]]
                change=np.subtract(a['outgoing'],a['incoming'])
                aim=Aim(*(np.asarray(a[k]) for k in ('position','incoming','outgoing')),
                        change/np.linalg.norm(change))
                skill=decisions[end,j]['decision']
                yield skill,h,seed,encode(state,aim),project(h,command[start:end],spans[h])


def collect(root):
    from .g1_servo import build
    spans={}
    for h in ('left','right'):
        m,_,mot=build(h)
        spans[h]=m.actuator_forcerange[mot.a,1]/m.actuator_gainprm[mot.a,0]
    seen=set()
    data=[]
    visited=0
    for file in sorted(root.glob('arenaV*/p*/pair.npz')):
        folder=file.parent
        audit=folder.with_name(folder.name+'_audit')
        if not (audit/'samples.npz').is_file() or not (audit/'metrics.json').is_file():
            continue
        visited+=1
        for skill,h,seed,x,y in samples(folder,spans):
            # Exclude the new physical validation series even when re-training.
            if seed//10000==242655:
                continue
            digest=sha256(x.round(6).tobytes()+skill.encode()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            data.append((skill,h,seed,x,y))
    if not data:
        raise ValueError('No eligible audited returns')
    print('audited points scanned',visited,'unique successful strokes',len(data),flush=True)
    return dict(zip(('skill','hand','seed','x','y'),map(np.stack,zip(*data)),strict=True))


def network(width):
    return nn.Sequential(nn.Linear(width,160),nn.SiLU(),nn.Linear(160,160),nn.SiLU(),nn.Linear(160,14))


def fit(data,hand,epochs,seed):
    torch.manual_seed(seed)
    i=data['hand']==hand
    skill,x,y,seeds=(data[a][i]for a in ('skill','x','y','seed'))
    # Hold out the entire opening, across policies and CPU restarts.
    train=seeds%7!=3
    ids,counts=np.unique(skill[train],return_counts=True)
    names=ids[counts>=12].tolist()
    if not names:
        raise ValueError('Not enough examples per skill')
    centres=np.stack([x[(skill==s)&train].mean(0)for s in names])
    base=np.stack([y[(skill==s)&train].mean(0)for s in names])
    keep=np.isin(skill,names)
    ix=np.array([names.index(s)for s in skill[keep]])
    src=x[keep]-centres[ix]
    target=y[keep]-base[ix]
    train=train[keep]
    if train.all():
        raise ValueError('No unseen openings')
    scale=src[train].std(0).clip(.001)
    outscale=target[train].std(0).clip(.003)
    # Do not amplify numerical noise in tightly controlled leg joints.
    scale[13:49]=np.maximum(scale[13:49],.034)
    scale[49:]=np.maximum(scale[49:],.44)
    features=np.c_[(src/scale).clip(-5.,5.),3.*np.eye(len(names))[ix]]
    x=torch.as_tensor(features,dtype=torch.float32)
    y=torch.as_tensor(target/outscale,dtype=torch.float32)
    net=network(x.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.012)
    ids=torch.nonzero(torch.as_tensor(train)).flatten()
    for epoch in range(epochs):
        for j in ids[torch.randperm(len(ids))].split(96):
            pred=net(x[j]+.015*torch.randn_like(x[j]))
            loss=nn.functional.smooth_l1_loss(pred,y[j],beta=.48)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred=net(x).numpy()*outscale
    def error(delta):
        return np.quantile(np.linalg.norm(delta[~train],axis=1),[.5,.9]).tolist()
    score=dict(hand=hand,train=int(train.sum()),unseen=int((~train).sum()),skills=len(names),
               excluded=int((~keep).sum()),per_skill_error=error(target),learned_error=error(target-pred))
    print(score,flush=True)
    return dict(names=names,centres=torch.from_numpy(centres),base=torch.from_numpy(base),
                scale=torch.from_numpy(scale),output=torch.from_numpy(outscale),policy=net.state_dict()),score


class Proposal:
    def __init__(self,archive,hand):
        data=archive[hand]
        self.hand=hand
        self.names=data['names']
        self.centres=data['centres'].numpy()
        self.base=data['base'].numpy()
        self.scale=data['scale'].numpy()
        self.output=data['output'].numpy()
        self.net=network(len(self.scale)+len(self.names))
        self.net.load_state_dict(data['policy'])
        self.net.eval()

    @torch.no_grad()
    def __call__(self,skill,state,aim,base,span):
        if skill not in self.names or len(base)!=LEAD:
            return None
        j=self.names.index(skill)
        x=((encode(state,aim)-self.centres[j])/self.scale).clip(-5.,5.)
        x=np.r_[x,3.*np.eye(len(self.names))[j]]
        delta=self.net(torch.as_tensor(x,dtype=torch.float32)).numpy()*self.output
        return self.base[j]+delta-project(self.hand,base,span)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--data',type=Path)
    ap.add_argument('--epochs',type=int,default=96)
    ap.add_argument('--seed',type=int,default=551516)
    args=ap.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False,parents=True)
    data=dict(np.load(args.data)) if args.data else collect(args.root)
    np.savez_compressed(args.out/'returns.npz',**data)
    pack={}
    report={}
    for h in ('left','right'):
        pack[h],report[h]=fit(data,h,args.epochs,args.seed)
    torch.save(pack,args.out/'proposal.pt')
    (args.out/'metrics.json').write_text(json.dumps(dict(epochs=args.epochs,seed=args.seed,
                                observations=len(data['x']),**report),indent=2))
