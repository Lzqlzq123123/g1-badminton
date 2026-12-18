"""Recover shot evidence across training rallies from the camera detections.

The annotations delimit *approximate* frame windows. Fit a continuous corner
between two short arcs, then jointly solve positions and velocities with drag.
The first and last nodes are never extended with guessed stroke labels.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .g1_corpus import split
from .video_flight import estimate, flight


def corner(detection,frame):
    """Robust local estimate of a turn in 2-D, in native frame units."""
    t=np.arange(len(detection),dtype=float)
    good=(abs(t-frame-.5)<=6.6)&(detection[:,2]>.26)&(detection[:,2]>detection[:,3]*1.14)
    good&=np.isfinite(detection).all(1)
    if good.sum()<3:
        raise ValueError(f'Not enough shuttle observations near {frame}')
    t=t[good]
    y=detection[good,:2]
    conf=np.sqrt(np.clip(detection[good,2],.35,1.))
    grid=np.arange(-2.25,3.31,.125)+frame
    grid=grid[(grid>=0.)&(grid<=len(detection)-1)]
    if not len(grid):
        raise ValueError('Contact outside camera interval')
    dt=t[None,:]-grid[:,None]
    # One common intercept, separate left and right velocity and curvature.
    a=np.stack([np.ones_like(dt),dt.clip(max=0.),dt.clip(min=0.),
                dt.clip(max=0.)**2,dt.clip(min=0.)**2],axis=-1)
    # Limit the influence of a spurious ball peak before robust regression.
    line=y[1:-1]-(y[:-2]+(y[2:]-y[:-2])*((t[1:-1]-t[:-2])/(t[2:]-t[:-2]))[:,None])
    conf[1:-1]/=np.maximum(1.,np.linalg.norm(line,axis=1)/25.)**3
    w=conf[None,:]
    reg=np.diag([0.,.002,.002,.73,.73])
    for _ in range(5):
        at=a.transpose(0,2,1)*w[:,None,:]
        x=np.linalg.solve(at@a+reg,at@y)
        err2=np.sum((a@x-y)**2,axis=2)
        w=conf[None,:]/(1.+err2/20.)**1.25
    loss=((20.*err2/(20.+err2))@conf)+.53*((grid-frame-.52)/1.65)**2
    loss+=np.einsum('ijk,ijk->i',reg@x,x)
    left=(dt<0.).sum(1)
    right=(dt>=0.).sum(1)
    if len(t)>=6 and frame>=4 and frame<len(detection)-4:
        loss+=6.*np.maximum(0.,2-np.minimum(left,right))**2
    j=loss.argmin()
    return float(grid[j]),x[j,0]


def markers(meta,detection):
    sides=np.asarray([{'Upper Half':1,'Lower Half':0}[e['location']] for e in meta['events']])
    if len(sides)<2 or (np.diff(sides)==0).any():
        raise ValueError('Need alternating measured shots')
    start=meta['original_frame']
    marks=[corner(detection,e['start']-start) for e in meta['events']]
    t,uv=map(np.asarray,zip(*marks))
    if (np.diff(t)<4.).any():
        raise ValueError('Overlapping impacts')
    return t,uv,sides


def fit(meta,raw,bodies):
    if split(meta)!='train':
        raise ValueError('Use training points only')
    fps=meta['fps']
    detection=raw['shuttle']
    initial,uv,sides=markers(meta,detection)
    if bodies.shape!=(2,len(detection),3):
        raise ValueError('Body and video frame bases differ')
    centers=bodies[sides,np.rint(initial).astype(int)]
    record,stats=estimate(raw['camera'],detection,centers,initial,fps,
                          initial_uv=uv,radius=1.42)
    dt=np.diff(record['frame'])/fps
    _,incoming=flight(record['velocity'],dt,record['drag'])
    record.update(sides=sides,centers=centers,incoming=incoming,
                  corner_frame=initial,corner_uv=uv)
    stats['min_dt']=float(dt.min())
    stats['max_out']=float(np.linalg.norm(record['velocity'],axis=-1).max())
    stats['opposite_courts']=bool(((2*sides-1)*record['xyz'][:,0]>0.).all())
    if not all(np.isfinite(record[k]).all() for k in ('xyz','velocity','net','incoming')):
        raise ValueError('Unresolved trajectory')
    return record,stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--raw',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ids',nargs='+',type=int)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    bank=json.loads((args.bank/'bank.json').read_text())
    subset=bank['splits']['train']['ids']
    ids=args.ids or subset
    if not set(ids)<=set(subset) or len(set(ids))!=len(ids):
        raise ValueError('Repeated point or non-training material')
    for idx in ids:
        name=f'point_{idx:03d}'
        meta=json.loads((args.bank/(name+'.json')).read_text())
        path,=[d/(name+'.npz') for d in args.raw if (d/(name+'.npz')).exists()]
        raw=dict(np.load(path))
        bodies=np.stack([np.load(args.bank/(name+'_'+side+'.npz'))['x'][::2,:3]
                          for side in ('near','far')])
        if meta.get('actuated'):
            # The last 20 ms tick can be missing from a motor-only demonstration.
            bodies=np.pad(bodies,((0,0),(0,meta['frames']-bodies.shape[1]),(0,0)),mode='edge')
        try:
            record,stats=fit(meta,raw,bodies)
            stats['index']=idx
            stats['qualified']=bool(stats['converged'] and stats['opposite_courts'] and
                    stats['p90_px']<8. and stats['median_px']<3. and stats['min_net_z']>1.29
                    and stats['min_dt']>.18 and stats['max_gap']<.055 and stats['max_out']<105.)
            np.savez_compressed(args.out/(name+'.npz'),**record)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            stats=dict(index=idx,qualified=False,error=str(exc))
        print(json.dumps(stats,allow_nan=False),flush=True)
        (args.out/(name+'.json')).write_text(json.dumps(stats,allow_nan=False,indent=2))


if __name__=='__main__':
    main()
