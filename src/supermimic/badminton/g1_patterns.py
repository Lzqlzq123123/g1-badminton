"""Estimate opponent movement and response timing from paired match skeletons.

A sample is A strikes, B replies, A reaches the next shot. It is attributed
to B. A's displacement is a distance between pelvis positions on two actual
contacts, never a requested landing point or the path taken between them.
These distributions provide an auxiliary PPO reward during match practice.
They never supply a reference pose, an action or a future state to the actor.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

NAMES=('lin_dan','lee_chong_wei')
FORMAT='paired-movement-1'
GROUPS=('time_displacement','depth_transition','receiver_zone')
SIZES=(16,9,9)


def intervals(doc,bodies):
    from .fine_intent import LABELS
    fps=doc['fps']
    if not 20<=fps<=60 or {doc['near'],doc['far']}!=set(NAMES):
        raise ValueError('Expected an identified head-to-head match')
    events=doc['events']
    for a,b,c in zip(events,events[1:],events[2:]):
        if any(right['row']!=left['row']+1 or right['location']==left['location']
               or not -4<=right['start']-left['end']<=36
               or LABELS.get(right['label'])=='service'
               or not .16<=(right['start']-left['start'])/fps<=2.4
               for left,right in [(a,b),(b,c)]):
            continue
        if a['location']!=c['location']:
            continue
        slot=('Lower Half','Upper Half').index(a['location'])
        player=NAMES.index(doc[('far','near')[slot]])
        # Retargeted bank uses a uniform 50 Hz clock starting at original_frame.
        i,j=[round((v['start']-doc['original_frame'])*50/fps) for v in (a,c)]
        if not 0<=i<j<len(bodies[slot]):
            continue
        start,end=bodies[slot][[i,j],:2]
        if not np.isfinite([start,end]).all():
            raise ValueError('Non-finite receiver position')
        mid=round((b['start']-doc['original_frame'])*50/fps)
        yield (player,(b['start']-a['start'])/fps,(c['start']-b['start'])/fps,
               bodies[slot],i,mid,j)


def triplets(doc,bodies):
    for player,_,dt,body,i,_,j in intervals(doc,bodies):
        yield player,dt,body[i,:2].tolist(),body[j,:2].tolist()


def clips(bank):
    seen=set()
    for p in sorted(Path(bank).glob('point_*.json')):
        doc=json.loads(p.read_text())
        if doc['split']!='train':
            continue
        # Original paired bank archives without a fixture field are match 07.
        for e in doc['events']:
            key=(doc.get('fixture',7),e['row'])
            if key in seen:
                raise ValueError(f'duplicate strike {key}')
            seen.add(key)
        bodies=[]
        for side in ('near','far'):
            with np.load(p.with_name(p.stem+'_'+side+'.npz')) as data:
                bodies.append(data['x'])
        yield doc,bodies


def observations(bank):
    for doc,bodies in clips(bank):
        yield from triplets(doc,bodies)


def measured(paths):
    """Native trajectories, interpolated at measured contacts, never at an aim."""
    for trial in paths:
        doc=json.loads((trial/'metrics.json').read_text())
        if doc['mode']!='closed_loop_rally' or doc.get('assisted',True):
            raise ValueError('Expected closed-loop trials')
        with np.load(trial/'pair.npz') as data:
            t,q=data['t'],data['q']
        hits=doc['hits']
        for a,b,c in zip(hits,hits[1:],hits[2:]):
            s=a['side']
            if s!=c['side'] or s==b['side']:
                raise ValueError('Touches did not alternate')
            xy=np.array([np.interp([a['time'],c['time']],t,q[:,s,k]) for k in (0,1)]).T
            actor=('left','right').index(doc['handedness'][b['side']])
            yield actor,c['time']-b['time'],*xy.tolist()


def labels(dt,origin,arrival):
    """Disjoint labels, canonicalizing the receiver to face positive X."""
    def depth(d):
        x=d[:,0].abs()
        return (x>=2.83).long()+(x>=4.18).long()
    t=(dt>=.67).long()+(dt>=.98).long()+(dt>=1.29).long()
    dx=(arrival-origin).norm(dim=1)
    dist=(dx>=.8).long()+(dx>=1.55).long()+(dx>=2.35).long()
    z=depth(arrival)
    y=-arrival[:,0].sign()*arrival[:,1]
    lateral=(y>=-.63).long()+(y>=.63).long()
    return torch.stack((4*t+dist,16+3*depth(origin)+z,25+3*z+lateral),1)


def profile(rows):
    if not rows:
        raise ValueError('No answered shots')
    who,dt,origin,arrival=map(np.asarray,zip(*rows,strict=True))
    if (not np.isin(who,[0,1]).all() or (dt<=0).any() or
            not all(np.isfinite(x).all() for x in (dt,origin,arrival))):
        raise ValueError('Invalid paired movements')
    ix=labels(*(torch.tensor(x,dtype=torch.float32) for x in (dt,origin,arrival)))
    counts=np.zeros((2,sum(SIZES)),dtype=int)
    np.add.at(counts,(who[:,None],ix.numpy()),1)
    stats=[]
    dist=np.linalg.norm(origin-arrival,axis=1)
    for j in range(2):
        use=who==j
        if not use.any():
            raise ValueError('Need examples of both hitters')
        stats.append(dict(count=int(use.sum()),median_s=float(np.median(dt[use])),
                          displacement_m=float(dist[use].mean()),
                          at_least_235cm=float((dist[use]>=2.35).mean()),
                          quick=float((dt[use]<.67).mean())))
    return dict(version=FORMAT,players=list(NAMES),counts=counts.tolist(),stats=stats)


def distribution(counts):
    return torch.cat([x/x.sum(1,keepdim=True).clamp_min(1.) for x in counts.split(SIZES,1)],1)


class Feedback:
    def __init__(self,doc,device,rate=.021):
        if doc['version']!=FORMAT or tuple(doc['players'])!=NAMES or not 0.<rate<=1.:
            raise ValueError('Invalid movement statistics')
        n=torch.tensor(doc['counts'],device=device,dtype=torch.float32)
        mass=torch.stack([x.sum(1) for x in n.split(SIZES,1)])
        if (n.shape!=(2,sum(SIZES)) or not torch.all(n>=0) or not torch.all(mass>0)
                or not torch.all(mass==mass[:1])):
            raise ValueError('Inconsistent movement counts')
        self.goal=distribution(n)
        self.actual=self.goal.clone()
        self.rate=rate

    def distance(self):
        return (self.goal-self.actual).abs().sum(1)/(2*len(SIZES))

    @torch.no_grad()
    def credit(self,side,dt,origin,arrival,skip):
        ix=labels(dt,origin,arrival)+side[:,None]*sum(SIZES)
        count=torch.zeros_like(self.goal).flatten()
        weight=(~skip[:,None]).expand_as(ix).float().reshape(-1)
        count.scatter_add_(0,ix.reshape(-1),weight)
        freq=distribution(count.reshape_as(self.goal))
        self.actual.lerp_(torch.where(freq.sum(1,keepdim=True)>0.,freq,self.actual),self.rate)
        ratio=((self.goal+.008)/(self.actual+.008)).log().clamp(-1.3,2.)
        value=ratio.flatten()[ix].mean(1)
        return torch.where(skip,0.,value)


def compare(reference,data):
    fb=Feedback(reference,'cpu')
    current=Feedback(data,'cpu')
    scores=(fb.goal-current.goal).abs()*.5
    return {name:v.sum(1).tolist() for name,v in zip(GROUPS,scores.split(SIZES,1),strict=True)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--bank',type=Path)
    group.add_argument('--matches',type=Path,nargs='+')
    p.add_argument('--reference',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.bank:
        data=profile(list(observations(args.bank)))
        data['bank']=str(args.bank.resolve())
    else:
        trials=[]
        for folder in args.matches:
            settings=json.loads((folder/'settings.json').read_text())
            rows=[json.loads(x) for x in (folder/'points.jsonl').read_text().splitlines()]
            if len(rows)!=settings['points']:
                raise ValueError('Incomplete match evaluation')
            trials.extend(folder/f"p{row['n']:03d}" for row in rows)
        data=profile(list(measured(trials)))
        data['trials']=len(trials)
        data['folders']=list(map(str,args.matches))
    if args.reference:
        data['total_variation']=compare(json.loads(args.reference.read_text()),data)
    print(data['stats'],data.get('total_variation',''))
    with args.out.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
