"""Attribute missed intercepts in the native court to distance, stance or time.

This is a counterfactual on the motion catalogue, before the arm solve. A
geometric opportunity does not imply that a robot could execute the swing.
Only the state measured when the receiving policy was called is propagated.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


def diagnose(ticks,distances,lead,delay,active,reach):
    """Separate skill lead time from delay imposed by the preceding action."""
    if (ticks.ndim!=1 or lead.ndim!=1 or not len(lead) or not len(ticks)
            or distances.shape!=(len(ticks),len(lead)) or active.shape!=lead.shape
            or delay.shape!=lead.shape or not np.isfinite(distances).all()
            or min(ticks.min(),lead.min(),delay.min(),distances.min())<0
            or not np.isfinite(reach) or reach<=0.):
        raise ValueError('Invalid interception grid')
    latest=ticks[:,None]-lead
    spatial=distances<reach
    eligible=spatial&active
    ready=active&(latest>=delay)
    near=np.where(ready,distances,np.inf)
    i,j=np.unravel_index(near.argmin(),near.shape)
    result=dict(ready_slot=int(j) if ready.any() else None,
                ready_distance_m=float(near[i,j]) if ready.any() else None,
                ready_tick=int(ticks[i]) if ready.any() else None,
                closest_m=float(distances.min()))
    if (spatial&ready).any():
        reason='available'
    elif (eligible&(latest>=0)).any():
        reason='recovery'
    elif eligible.any():
        reason='lead'
    elif spatial.any():
        reason='stance'
    else:
        reason='distance'
    if reason in ('distance','stance'):
        a,b=np.unravel_index(distances.argmin(),distances.shape)
        count=None
    else:
        # Count no free recovery ticks in a pure approach shortfall.
        shortfall=np.maximum(0,(0 if reason=='lead' else delay)-latest)
        select=eligible&((latest>=0) if reason=='recovery' else True)
        best=np.min(shortfall[select])
        a,b=np.unravel_index(np.argmin(np.where(select&(shortfall==best),distances,np.inf)),distances.shape)
        count=int(best)
    result.update(reason=reason,slot=int(b),tick=int(ticks[a]),missing_ticks=count,
                  full_shortfall_ticks=max(0,int(delay[b]-latest[a,b])),
                  recovery_ticks=int(delay[b]),approach_ticks=int(lead[b]))
    return result


def localize(book,service,side):
    """Reconstruct the service-side translation without mutating cached skills."""
    if not service:
        return book,None,0
    start=np.asarray(service['stations'][side],dtype=float)
    delta=start-np.array([d['home']for d in book])
    shift=delta[np.linalg.norm(delta,axis=1).argmin()]
    if not np.isfinite(shift).all() or np.linalg.norm(shift)>.081:
        raise ValueError('No skill at the saved service stance')
    moved=[]
    for d in book:
        copy=dict(d,point=np.asarray(d['point'])+np.r_[shift,0.])
        for key in ('home','finish_home'):
            if key in d:
                copy[key]=np.asarray(d[key])+shift
        moved.append(copy)
    free=0
    if service['server']==side:
        doc=json.loads((Path(service['folder'])/'metrics.json').read_text())
        free=round(100*doc['service']['fall_seconds'])+doc['follow']
        if 'recovery_home' in service:
            start=np.asarray(service['recovery_home'])
            if (not np.allclose(start,doc['finish_home'],rtol=0.,atol=1.e-7)
                    or round(service['recovery_until_s']*100)!=free
                    or not any(np.linalg.norm(start-d['home'])<1.e-6 for d in moved)):
                raise ValueError('Inconsistent service recovery')
    return moved,start,free


def previous_action(history,side,now,book,overlap,station=None,free=0):
    last=next((d for d in reversed(history) if d['side']==side and d['decision']!='leave'),None)
    start=np.asarray([d['home'] for d in book])
    if last is None:
        active=start[0] if station is None else station
        delay=np.maximum(0,free-int(np.ceil(now*100.-1.e-8))-overlap[-1])
    else:
        j=[d['name'] for d in book].index(last['decision'])
        active=book[j].get('finish_home',start[j])
        release=last.get('free_until',last['opportunity']+.01*book[j]['follow'])
        duration=round((release-now)*100)
        delay=np.maximum(0,duration-overlap[j])
    return np.linalg.norm(start-active,axis=1)<1.e-6,delay


def motion_files(config,side):
    from .g1_variants import per_hand
    extra,_=per_hand(('left','right')[side],*(
        list(map(Path,config.get(key) or ())) for key in ('variants','hand_variants','pickups')))
    return tuple(config[('near','far')[side]])+tuple(map(str,extra))


@lru_cache(maxsize=32)
def catalogue(files,lead,cap,projection,exit_folder=None):
    from .g1_transition import overlap_table
    book=[]
    plans=[]
    for file in files:
        path=Path(file)
        record=json.loads((path/'metrics.json').read_text())
        record['name']=path.name
        book.append(record)
        with np.load(path/'control.npz') as f:
            plans.append({k:f[k] for k in ('q','v','hits')})
        if len(plans[-1]['q'])!=record['lead']+record['follow']+1:
            raise ValueError('Inconsistent skill timing')
    overlap=overlap_table(plans,lead,cap,projection)
    if exit_folder and cap:
        folder=Path(exit_folder)
        station=json.loads((folder/'metrics.json').read_text())['home']
        delta=station-np.array([d['home']for d in book])
        shift=delta[np.linalg.norm(delta,axis=1).argmin()]
        for plan in plans:
            plan['q'][:,:2]+=shift
        with np.load(folder/'control.npz') as file:
            service={k:file[k] for k in ('q','v','hits')}
        overlap[-1]=overlap_table([service,*plans],lead,cap,projection)[0,1:]
    return book,overlap


def reply_history(history,config):
    """Read the longer recovery of previously saved two-contact replies."""
    output=[]
    for event in history:
        if 'serve_reply' in event and 'free_until' not in event:
            folder,=[Path(p) for p in config['serve_replies'] if Path(p).name==event['serve_reply']]
            origin=json.loads((folder/'metrics.json').read_text())['origin']
            with np.load(folder/'control.npz') as data:
                event=dict(event,free_until=.01*(len(data['steps'])-origin))
        output.append(event)
    return output


def review(data):
    from .video_pair import Air
    config=data['config']
    history=data['decisions']
    event=history[-1]
    if event['decision']!='leave':
        return None
    side=event['side']
    now=event['observed']
    y=event['state']
    air=Air(now,y[:3],y[3:])
    end,kind=air.fault()
    grid=np.arange(int(np.ceil(now*100.-1.e-8)),int(np.ceil(end*100.-1.e-8)))
    if not len(grid) or kind!='ground':
        return None
    files=motion_files(config,side)
    service=data.get('service') or {}
    move=service['folder'] if 'recovery_home' in service and service['server']==side else None
    book,overlap=catalogue(files,config['lead'],
                           config.get('overlap',0),config.get('projection_limit',0.),move)
    book,start,free=localize(book,data.get('service'),side)
    active,delay=previous_action(reply_history(history[:-1],config),side,now,book,overlap,start,free)
    lead=np.array([d['lead'] for d in book])
    centres=np.array([d['point'] for d in book])
    path=air.state(grid*.01)
    dist=np.linalg.norm(path[:,None,:3]-centres,axis=2)
    report=diagnose(grid-grid[0],dist,lead,delay,active,config['reach'])
    previous=next((d for d in reversed(history[:-1]) if d['side']==side),None)
    report.update(side=side,observed=now,opening=previous is None,
                  stance=next(np.asarray(b['home']).tolist() for b,on in zip(book,active)if on),
                  nearest_point=centres[report['slot']].tolist(),
                  predicted=path[report['tick'],:3].tolist(),
                  previous=previous['decision'] if previous else None,
                  nearest=book[report['slot']]['name'],
                  ready=book[report['ready_slot']]['name'] if report['ready_slot'] is not None else None,
                  missed_point=data['point']['winner']!=side)
    return report


def audit(roots):
    cases=[]
    for root in roots:
        for path in sorted(root.glob('p[0-9][0-9][0-9]/metrics.json')):
            data=json.loads(path.read_text())
            if not data.get('decisions') or data.get('interrupted') or data['fault']!='ground':
                continue
            row=review(data)
            if row is not None:
                cases.append(dict(path=str(path),**row))
    losses=[row for row in cases if row['missed_point']]
    return dict(ground_leaves=len(cases),points_lost=len(losses),
                reasons=Counter(row['reason'] for row in losses),cases=cases)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roots',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=audit(args.roots)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print({k:v for k,v in result.items() if k!='cases'})


if __name__=='__main__':
    main()
