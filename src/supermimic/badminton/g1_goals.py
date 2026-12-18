"""Construct labelled imitation targets with limited G1 reach corrections.

The resulting file is a list of tasks. It is never supplied to the live
contact or aerodynamics solver. Preserve the original recording, timebase
and old goal positions to audit the distance to the source.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .video_flight import shoot,face_velocity
from .video_pair import Air,CORK


def landing_point(point,last,t,*,same_side=False):
    x=np.asarray(point,dtype=float)
    sign=1. if same_side else -1.
    if (x.shape!=(4,) or not np.isfinite(x).all() or x[3]<=t or sign*x[0]*last[0]<=0.
            or abs(x[2]-CORK)>.00001):
        raise ValueError('Invalid XYZ, time or half-court for ground contact')
    return x


class BlockedArc(ValueError):
    """No legal flight to the requested next contact or fixed landing."""
    def __init__(self,number):
        self.number=number
        super().__init__(f'Trajectory from stroke {number} cannot reach next contact')


def goals(hits,edits,landing=None,*,same_side=False):
    if same_side and landing is None:
        raise ValueError('An own-side finish needs an observed landing')
    rows=copy.deepcopy(hits)
    for index,value in edits.items():
        i=int(index)-1
        if not 0<i<len(rows) or len(value)!=3 or not np.isfinite(value).all():
            raise ValueError('Expected an existing non-serve shot and finite XYZ')
        if value[0]*rows[i]['point'][0]<=0. or value[2]<=CORK:
            raise ValueError('The return must remain on the original side and above ground')
        rows[i]['point']=list(value)
    p=np.asarray([r['point'] for r in rows])
    t=np.asarray([r['time'] for r in rows])
    if landing is not None:
        end=landing_point(landing,p[-1],t[-1],same_side=same_side)
        p=np.vstack((p,end[:3]))
        t=np.r_[t,end[3]]
    velocities=shoot(np.diff(p,axis=0),np.diff(t),steps=80)
    incoming=np.asarray(rows[0].get('incoming',np.zeros(3)),float)
    for i,row in enumerate(rows):
        outgoing=velocities[i] if i<len(velocities) else np.asarray(row['outgoing'])
        normal,face=face_velocity(incoming,outgoing)
        row.update(incoming=incoming.tolist(),outgoing=outgoing.tolist(),normal=normal.tolist(),
                   face=face.tolist(),approach=float((face-incoming)@normal))
        row.pop('offset',None)
        if i==len(velocities):
            continue
        air=Air(t[i],p[i],outgoing)
        net=air.net()
        last_ground=landing is not None and i+1==len(rows)
        fault,kind=air.fault()
        crossing=net is not None and net<t[i+1]
        if crossing==bool(same_side and last_ground) or (kind!='ground' if last_ground else fault<t[i+1]):
            raise BlockedArc(i+1)
        arrival=air.state(t[i+1])
        if np.linalg.norm(arrival[:3]-p[i+1])>1.e-5:
            raise ArithmeticError('Unexpected numerical shooting error')
        incoming=arrival[3:]
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--edit',type=float,nargs=4,action='append',default=[])
    args=ap.parse_args()
    source=json.loads((args.source/'metrics.json').read_text())
    edits={int(i):xyz for i,*xyz in args.edit}
    own=source.get('same_side',False)
    from .g1_flightfit import arm_landing
    target=arm_landing(source.get('landing'),source)
    hits=goals(source['hits'],edits,target,same_side=own)
    delta=np.asarray([np.subtract(a['point'],b['point'])
                      for a,b in zip(hits,source['hits'],strict=True)])
    err=np.linalg.norm(delta,axis=1)
    print('translation',float(err.mean()),float(err.max()))
    for i in edits:
        print(i,hits[i-1]['point'],np.round(hits[i-1]['outgoing'],3))
    result=dict(mode='imitation_goals',handedness=source['handedness'],hits=hits,
                source=str(args.source),edits=edits,mean_delta_m=float(err.mean()),
                max_delta_m=float(err.max()),original_positions=[h['point'] for h in source['hits']])
    if 'opening' in source:
        result['opening']=source['opening']
    if source.get('landing') is not None:
        result['landing']=source['landing']
        result['same_side']=own
        for key in ('target_landing','target_extra_s','landing_observed','landing_delay_s','landing_prior'):
            if key in source:
                result[key]=source[key]
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'metrics.json').write_text(json.dumps(result,allow_nan=False,indent=2))


if __name__=='__main__':
    main()
