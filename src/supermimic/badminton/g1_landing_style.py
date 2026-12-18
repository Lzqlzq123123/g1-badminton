"""Learn landing, net and height distributions from measured training flights.

The distributions concern projected destinations of answered shots. The last
winning or losing stroke is excluded, as is the service. A live point is
scored only by the court, and the policy never sees an unplayed landing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .g1_patterns import NAMES

SIZES=(9,4,4)
FORMAT='answered-flight-1'
NET=(.20,.60,1.45)
PEAK=(2.15,3.,4.2)
DEPTH=(1.98,4.72)
WIDTH=(-2.59/3.,2.59/3.)


def validate(meta):
    from .g1_corpus import split
    if (split(meta)!='train' or meta.get('use')=='motion_only' or
            {meta['near'],meta['far']}!=set(NAMES)):
        raise ValueError('Use identified training rallies with tactic supervision')


def bins(depth,width,margin,peak):
    def rank(v,edges):
        return int(np.searchsorted(edges,v))
    return (3*rank(depth,DEPTH)+rank(width,WIDTH),9+rank(margin,NET),13+rank(peak,PEAK))


def profile(bank,folder):
    from .g1_depth import project
    counts=np.zeros((2,sum(SIZES)),dtype=int)
    seen=set()
    used={}
    rejected=0
    for file in sorted(folder.glob('point_*.json')):
        fit=json.loads(file.read_text())
        if not fit['qualified']:
            continue
        doc=json.loads((bank/file.name).read_text())
        validate(doc)
        source=file.with_suffix('.npz')
        with np.load(source) as data:
            pos,v,k,side=[data[key] for key in ('xyz','velocity','drag','sides')]
        labels=doc['events']
        if (fit['index']!=doc['index'] or len(labels)!=len(pos) or len(pos)!=len(v)+1 or
                not np.array_equal(side,[int(e['location']=='Upper Half') for e in labels])):
            raise ValueError(f'Flight and label clocks differ at {file}')
        used[file.stem]=hashlib.sha256(source.read_bytes()).hexdigest()
        for i in range(len(v)):
            if 'serve' in labels[i]['label'].lower():
                continue
            key=(doc.get('fixture',7),labels[i]['row'])
            if key in seen:
                raise ValueError('Duplicated training flight')
            seen.add(key)
            player=doc[('near','far')[side[i]]]
            row=project(pos[i],v[i],drag=float(k[i]))
            if not row['inside']:
                rejected+=1
                continue
            idx=bins(row['depth'],row['width'],row['margin'],row['peak'])
            counts[NAMES.index(player),list(idx)]+=1
    if (counts[:,:9].sum(1)==0).any():
        raise ValueError('Missing landing observations for one side')
    return dict(version=FORMAT,players=list(NAMES),counts=counts.tolist(),rejected=rejected,
                flights=len(seen),inputs=used,bank=str(bank.resolve()),source=str(folder.resolve()))


def indices(flight,side):
    """A 180 degree rotation makes the far player's lateral axis consistent."""
    sign=1.-2.*side
    depth,width=flight[:,9]*sign,flight[:,10]*sign
    def rank(x,edges):
        return sum((x>t).long() for t in edges)
    zone=3*rank(depth,DEPTH)+rank(width,WIDTH)
    result=torch.stack((zone,9+rank(flight[:,12],NET),13+rank(flight[:,13],PEAK)),1)
    inside=(flight[:,8]>.5)&(depth>0.)&(depth<=6.7)&(width.abs()<=2.59)&(flight[:,12]>0.)
    return result,inside


def probabilities(counts):
    return torch.cat([x/x.sum(1,keepdim=True).clamp_min(1.) for x in counts.split(SIZES,1)],1)


class Feedback:
    """Bounded per-player likelihood ratios for actual returned arcs."""
    def __init__(self,data,device,rate=.024):
        self.rate=rate
        freq=torch.tensor(data['counts'],device=device,dtype=torch.float32)
        if (freq.shape!=(2,sum(SIZES)) or not 0.<rate<=1. or not torch.isfinite(freq).all()
                or (freq<0.).any() or (freq[:,:9].sum(1)==0.).any()):
            raise ValueError('Expected positive landing totals and a valid smoothing rate')
        self.goal=probabilities(freq+.5)
        self.actual=self.goal.clone()

    def credit(self,side,flight,done):
        local,inside=indices(flight,side)
        flat=local+side[:,None]*sum(SIZES)
        count=torch.zeros_like(self.goal).flatten()
        eligible=inside&~done
        weight=eligible[:,None].expand_as(flat).float()
        count.scatter_add_(0,flat.flatten(),weight.flatten())
        p=probabilities(count.reshape_as(self.goal))
        self.actual.lerp_(torch.where(p.sum(1,keepdim=True)>0.,p,self.actual),self.rate)
        log=((self.goal+.006)/(self.actual+.006)).log().clamp(-1.14,2.)
        zone,margin,peak=log.flatten()[flat].unbind(-1)
        return torch.where(eligible,.57*zone+.26*margin+.17*peak,0.)

    def distance(self):
        return (.5/len(SIZES))*(self.actual-self.goal).abs().sum(1)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bank',type=Path,required=True)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    result=profile(args.bank,args.source)
    with args.out.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print({k:result[k] for k in ('flights','counts','rejected')})


if __name__=='__main__':
    main()
