"""Audit projected landings from measured contacts in a rally.

Each trajectory starts at the physical contact and is continued separately
without an opponent. Never feed these projections back to the simulation.
A projection outside the lines is not a lost point if it was intercepted.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .video_pair import Air,HALF_LENGTH,HALF_WIDTH,CORK,DRAG


def project(point,outgoing,next_hit=None,*,drag=DRAG):
    p,v=map(lambda x:np.asarray(x,dtype=float),(point,outgoing))
    if (p.shape!=(3,) or v.shape!=(3,) or p[2]<CORK or p[0]==0. or
            not np.isfinite(p+v).all()):
        raise ValueError('Invalid outgoing flight')
    air=Air(0.,p,v,duration=3.6,drag=drag)
    t,kind=air.fault()
    if kind=='timeout':
        raise ValueError('Incomplete projected flight')
    if next_hit is not None:
        elapsed,expected=next_hit
        if not 0.<elapsed<t or not np.allclose(air.state(elapsed),expected,atol=.00001,rtol=0.):
            raise ValueError('Following contact differs from unassisted flight')
    cross=air.net()
    margin=None
    if cross is not None and cross<=t:
        _,y,z=air.state(cross)[:3]
        margin=float(z-CORK-1.524-.026*(y/3.05)**2)
    hit=air.state(t)
    apex=0. if v[2]<=0. else (t if hit[5]>=0. else brentq(lambda s:air.state(s)[5],0.,t))
    height=float(air.state(apex)[2])
    depth=width=None
    if kind=='ground':
        # The receiver faces the hitter. Use one fixed court view in which
        # the hitter is at negative X for both length and width.
        depth,width=map(float,-np.sign(p[0])*hit[:2])
    inside=bool(depth is not None and 0.<depth<=HALF_LENGTH and abs(width)<=HALF_WIDTH)
    short=inside and depth<=1.98
    return dict(ground=kind=='ground',margin=margin,depth=depth,width=width,seconds=float(t),
                peak=height,inside=inside,short=short,
                tight=bool(short and margin is not None and 0.<margin<=.20),
                long_clear=bool(inside and depth>=4.72 and p[2]>1.43 and height>=3.))


def trial(info):
    hits=info['hits']
    if len(hits)!=info['contacts']:
        raise ValueError('Missing contact')
    records=[]
    for i,h in enumerate(hits):
        check=None
        if i+1<len(hits):
            after=hits[i+1]
            if h['side']==after['side']:
                raise ValueError('Consecutive touches by the same player')
            check=after['time']-h['time'],np.r_[after['point'],after['incoming']]
        records.append(dict(index=i+1,time=h['time'],hand=info['handedness'][h['side']],
                            intercepted=check is not None,
                            **project(h['point'],h['outgoing'],check)))
    return records


def summary(rows):
    counts={k:sum(r[k] for r in rows) for k in
            ('ground','inside','intercepted','short','tight','long_clear')}
    xy=[[r['depth'],r['width']] for r in rows if r['inside']]
    if xy:
        lengths,widths=np.asarray(xy).T
        counts['bins']=np.histogram2d(lengths,widths,bins=([0.,1.98,4.72,6.70],
                  [-2.59,-2.59/3.,2.59/3.,2.59]))[0].astype(int).tolist()
        counts['std_m']=np.std(xy,axis=0).tolist()
    return dict(count=len(rows),**counts)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--trials',type=Path,nargs='+',required=True)
    args=ap.parse_args()
    rows=[]
    for path in args.trials:
        r=trial(json.loads((path/'metrics.json').read_text()))
        rows.extend(dict(trial='/'.join(path.parts[-2:]) if path.name.startswith('p')
                         else path.name,**x) for x in r)
    if not rows:
        raise ValueError('No physical contacts')
    results={'all':summary(rows)}
    for hand in ('left','right'):
        results[hand]=summary([x for x in rows if x['hand']==hand])
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'projection.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out/'summary.json').write_text(json.dumps(results,allow_nan=False,indent=2))
    print(results['all'])


if __name__=='__main__':
    main()
