"""Estimate conditional shot timing from annotated singles matches.

A record contains the response time to the previous stroke and, when another
player returned it, the time to that next contact. Only the former can be
observed in play. The latter scores the proposed duration of an action. Rows
with no subsequent contact do not contribute to the outgoing time estimate.
"""
from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from .athletes import FAMILIES


STEP=.04
GRID=np.arange(61)*STEP
FORMAT='g1-timing-1'


def observations(events,rows,rates,split='train'):
    from .fine_intent import LIN,LEE,LABELS
    for e in events:
        if e['split']!=split:
            continue
        src=e['source_member']
        match=rows[src]
        i=e['row']-1
        rate=rates[src]
        if not (0<=i<len(match) and 20.<=rate<=60.):
            raise ValueError('Invalid match row or frame rate')
        if int(match[i]['start'])!=e['start_frame']:
            raise ValueError('Source row not aligned with attribution')
        def gap(j):
            if j<0 or j+1>=len(match):
                return None
            a,b=match[j:j+2]
            if (a['location']==b['location'] or
                    LABELS.get(b['label'])=='service' or
                    not -4<=int(b['start'])-int(a['end'])<=36):
                return None
            dt=(int(b['start'])-int(a['start']))/rate
            return dt if .16<=dt<=2.4 else None
        previous=(*FAMILIES,'service',None).index(e['previous'])
        incoming=gap(i-1) if e['previous'] is not None else None
        yield ((LIN,LEE).index(e['player']),previous if previous<8 else -1,
               FAMILIES.index(e['family']),incoming,gap(i))


def fit(samples):
    """Partial pooling across preceding strokes, then across the players."""
    n=np.zeros((2,9,7,2),np.int64)
    hist=np.zeros((*n.shape,len(GRID)))
    for hand,prev,fam,before,after in samples:
        if hand not in (0,1) or not -1<=prev<=7 or not 0<=fam<=6:
            raise ValueError('Invalid serve or response category')
        for j,t in enumerate((before,after)):
            if t is None:
                continue
            if not .16<=t<=2.4:
                raise ValueError('Check timestamp scale')
            ix=hand,prev,fam,j
            n[ix]+=1
            sigma=.138 if j==0 else .112
            w=np.exp(-.5*((GRID-t)/sigma)**2)
            hist[ix]+=w/w.sum()
    own=hist.sum(1,keepdims=True)
    total=own.sum(0,keepdims=True)
    def freq(x):
        return x/x.sum(-1,keepdims=True).clip(min=1.e-12)
    each=freq(own+14.*freq(total))
    out=freq(hist[:,:8]+18.*each)
    # The neutral value for an unsupported family is zero log adjustment.
    prob=out[:,:,:,1]
    peak=prob.max(-1,keepdims=True)
    score=np.log((prob+.0035)/(peak+.0035)).clip(min=-2.65)
    # The existing athlete model already has a response prior conditioned
    # on the preceding family. Only add the timing likelihood *ratio*.
    local=hist[:,:8,:,0]
    base=freq(local.sum(2,keepdims=True))
    p=freq(local+32.*base)
    adjustment=np.log((p+.004)/(base+.004)).clip(-1.05,1.05)
    adjustment[:,7]=0.  # Feed time in a drill is unrelated to serve time.
    return dict(version=FORMAT,families=list(FAMILIES),samples=n.tolist(),
                duration=score.tolist(),response=adjustment.swapaxes(2,3).tolist())


def project(r,family,dt):
    """Precompute all action scores once when the skill library is loaded."""
    if r.get('version')!=FORMAT or tuple(r['families'])!=tuple(FAMILIES):
        raise ValueError('Invalid timing checkpoint')
    tempo,react=map(np.asarray,(r['duration'],r['response']))
    if (tempo.shape!=(2,8,7,len(GRID)) or react.shape!=(2,8,len(GRID),7) or
            not np.isfinite(tempo).all() or not np.isfinite(react).all()):
        raise ValueError('Malformed timing distributions')
    x=np.clip(dt[:,None]/STEP,0,len(GRID)-1)
    ix=x.astype(int)
    base=(np.arange(2)[:,None,None,None],np.arange(8)[None,:,None,None],family[:,None])
    score=(1.-(x-ix))*tempo[(*base,ix)]+(x-ix)*tempo[(*base,(ix+1).clip(max=len(GRID)-1))]
    return score.astype('f'),react.astype('f')


def apply(tempo,react,side,slot,previous,age,fam):
    ix=(age/STEP).round().long().clamp(0,len(GRID)-1)
    return tempo[side,previous,slot]+react[side,previous,ix].gather(1,fam)


def infer_family(initial,end_x,seconds,*,strict_net=False):
    """Classify the incoming shuttle using only its observed flight geometry.

    The duration and depth refer to the current player's estimated contact.
    No access to the opponent's requested trajectory or hidden skill is needed.
    """
    p,v=initial[..., :3],initial[...,3:]
    front=end_x.abs()<2.65
    above=p[...,2]>1.43
    f=torch.where(v[...,2]>5.,FAMILIES.index('lift'),FAMILIES.index('drive'))
    f=torch.where(above&(v[...,2]>6.),FAMILIES.index('clear'),f)
    if strict_net:
        from .g1_touch import net_mask
        close=net_mask(p,v,end_x,seconds)
    else:
        close=front&(p[...,0].abs()<2.65)&(seconds<=1.08)
    f=torch.where(close,FAMILIES.index('net'),f)
    f=torch.where(front&above&(seconds<=1.18),FAMILIES.index('drop'),f)
    return torch.where(above&(v.norm(dim=-1)>25.)&(v[...,2]<-.3),FAMILIES.index('smash'),f)


def build(root,metadata):
    from .fine_intent import parse_fine
    events,_=parse_fine(root)
    names=sorted({e['source_member'] for e in events if e['split']=='train'})
    frames=json.loads(metadata.read_text())
    rates={name:float(Fraction(frames[name]['r_frame_rate'])) for name in names}
    rows={}
    for name in names:
        with (root/'source'/'fine_badminton'/name).open() as f:
            rows[name]=list(csv.DictReader(f))
        if max(int(row['end']) for row in rows[name])>int(frames[name]['nb_frames']):
            raise ValueError('Annotation outside the video')
    r=list(observations(events,rows,rates))
    result=fit(r)
    return dict(result,rates=rates,rows=len(r),timed=sum(v[-1] is not None for v in r))


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--metadata',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    r=build(args.root,args.metadata)
    with args.out.open('x') as f:
        json.dump(r,f,allow_nan=False)
    print(r['rows'],r['timed'],r['rates'])


if __name__=='__main__':
    main()
