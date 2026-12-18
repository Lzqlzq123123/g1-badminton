"""Compare motion on the native court with identical opening feeds.

Use both robots' entire in-play clock, including time spent waiting or
missing a shuttle. No selected highlights or post-point recovery. Report
time-weighted totals and equal-weight paired differences separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def motion(t,q,contacts):
    """Measure smoothed translation and heading on a fixed 100 Hz clock.

    A run-in requires at least 60 cm of horizontal displacement to impact
    within the last 640 ms. This is a movement measure, not a gait label.
    Speed and yaw use 240 ms windows to suppress chatter and count actual
    changes of direction without accumulating each raw integration step.
    """
    t,q,contacts=map(np.asarray,(t,q,contacts))
    if (t.ndim!=1 or len(t)<2 or q.shape!=(len(t),36) or contacts.ndim!=1
            or not np.isfinite(t).all() or not np.isfinite(q).all()
            or np.diff(t).min()<=0. or np.diff(t).max()>.01+1.e-8
            or not np.isfinite(contacts).all() or (contacts<t[0]-.001).any()
            or (contacts>t[-1]+.001).any()):
        raise ValueError('Invalid root or contact history')
    def xy(clock):
        return np.stack([np.interp(clock,t,col) for col in q[:,:2].T],axis=-1)
    width=min(t[-1]-t[0],.24)
    ticks=np.linspace(t[0],t[-1],max(1,round((t[-1]-t[0])*100))+1)
    dt=np.diff(ticks)
    start=np.clip(ticks[:-1]+dt/2-width/2,t[0],t[-1]-width)
    speed=np.linalg.norm(xy(start+width)-xy(start),axis=1)/width
    w,x,y,z=q[:,3:7].T
    yaw=np.unwrap(np.arctan2(2*(w*z+x*y),1.-2*(y*y+z*z)))
    turn=abs(np.interp(start+width,t,yaw)-np.interp(start,t,yaw))/width
    end=xy(contacts)
    track=xy(contacts[:,None]-np.arange(65)*.01)
    approach=np.linalg.norm(track-end[:,None],axis=2).max(axis=1)
    return dict(fast_s=float(dt[speed>=1.5].sum()),active_s=float(dt[speed>=.75].sum()),
                travel_m=float(dt@speed),turn_degrees=float(np.rad2deg(dt@turn)),
                peak_mps=float(speed.max()),run_ins=int((approach>=.60).sum()),
                contacts=len(contacts))


def point(folder):
    meta=json.loads((folder/'metrics.json').read_text())
    cfg=meta['config']
    if (meta['mode']!='closed_loop_rally' or meta['assisted'] or cfg['cooperate']
            or meta['interrupted'] or len(meta['hits'])!=meta['contacts']):
        raise ValueError('Expected a complete unassisted native trial')
    with np.load(folder/'pair.npz') as src:
        t,q=src['t'],src['q']
        serve=src['serve'].tolist()
    if (q.shape!=(len(t),2,36) or abs(t[0])>1.e-8 or
            abs(t[-1]-meta['duration'])>.0041 or len(serve)!=6):
        raise ValueError('Incomplete native trace')
    sides=[motion(t,q[:,i],[h['time'] for h in meta['hits'] if h['side']==i]) for i in range(2)]
    if sum(v['contacts'] for v in sides)!=meta['contacts']:
        raise ValueError('Unknown player')
    both={k:sum(s[k] for s in sides) for k in sides[0]}
    both['peak_mps']=max(v['peak_mps'] for v in sides)
    service=meta.get('service',{})
    return dict(trial=folder.parent.name+'/'+folder.name,seed=cfg['seed'],serve=serve,
                server=service.get('server'),valid_serve=service.get('valid'),
                slot=cfg['feed_at'],receiver=cfg['first'],seconds=float(t[-1]-t[0]),
                hits=meta['contacts'],crossings=meta['net_crossings'],
                timeout=int(meta['point']['winner'] is None),falls=int(meta['fault']=='fall'),
                posts=int(any(meta['point']['post_falls'])),sides=sides,**both)


def summarize(rows):
    def total(key):
        return sum(row[key] for row in rows)
    if not rows or total('seconds')<=0:
        raise ValueError('Empty motion batch')
    exposure=total('seconds')*2
    return dict(points=len(rows),hits=total('hits'),hits_per_point=total('hits')/len(rows),
                crossings=total('crossings'),clock_s=exposure/2,falls=total('falls'),
                post_falls=total('posts'),undecided=total('timeout'),
                active_fraction=total('active_s')/exposure,fast_fraction=total('fast_s')/exposure,
                run_ins=total('run_ins'),run_in_fraction=total('run_ins')/max(1,total('contacts')),
                smoothed_mps=total('travel_m')/exposure,
                turning_deg_s=total('turn_degrees')/exposure,
                peak_mps=max(r['peak_mps'] for r in rows))


def paired(a,b):
    """Give each feed equal weight, even when one rally ends immediately."""
    def index(rows):
        data={row['seed']:row for row in rows}
        if len(data)!=len(rows) or not rows:
            raise ValueError('Missing or duplicate seeds')
        return data
    left,right=map(index,(a,b))
    if left.keys()!=right.keys() or any(left[i][k]!=right[i][k] for i in left
                                         for k in ('serve','receiver','slot')):
        raise ValueError('Inconsistent initial feeds')
    keys=('hits_per_point','active_fraction','fast_fraction','run_ins','smoothed_mps',
          'turning_deg_s','falls','post_falls')
    delta=[]
    for i in sorted(left):
        m,n=summarize([left[i]]),summarize([right[i]])
        delta.append({key:n[key]-m[key] for key in keys})
    return dict(points=len(left),first=summarize(a),second=summarize(b),
                deltas={k:float(np.mean([row[k] for row in delta])) for k in keys},
                increased={k:sum(row[k]>1.e-9 for row in delta) for k in keys})


def group(folder):
    """Use all feeds. In scored games check each row, omit void rallies."""
    entries=[json.loads(s) for s in (folder/'points.jsonl').read_text().splitlines()]
    rows=[]
    for entry in entries:
        r=point(folder/f"p{entry['n']:03d}")
        if (r['seed']!=entry['seed'] or r['hits']!=entry['hits']
                or r['crossings']!=entry['cross']):
            raise ValueError('Trace and point summary disagree')
        if r.get('server') is not None:
            if (r['server']!=entry.get('server') or r['server']!=1-r['receiver']
                    or r['receiver']!=entry.get('opening_receiver')
                    or type(r['valid_serve']) is not bool
                    or r['valid_serve']!=entry.get('valid_serve')):
                raise ValueError('Trace and service summary disagree')
            if not r['valid_serve']:
                continue
        elif r['slot']!=entry.get('slot'):
            raise ValueError('Trace and feed slot disagree')
        rows.append(r)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('first',type=Path)
    ap.add_argument('second',nargs='?',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    groups=[group(root) for root in (args.first,args.second) if root]
    result=paired(*groups) if args.second else summarize(groups[0])
    print(json.dumps(result,allow_nan=False))
    if args.out:
        args.out.write_text(json.dumps(dict(summary=result,groups=groups),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
