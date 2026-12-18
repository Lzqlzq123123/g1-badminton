"""Score a complete native self-play evaluation and trace unreturned shots.

The counterfactuals below query only the measured flight and the same contact
grid used by the player. Passing a grid check does not imply the robot would
have achieved the required balance or racket speed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


def jump_smash(hit,jump):
    v=hit['outgoing']
    return bool(jump['both_feet_airborne'] and jump['flight_s']>=.20
                and min(jump['left_m'],jump['right_m'])>.05
                and hit['point'][2]>1.42 and v[2]<-.30 and np.linalg.norm(v)>=25.)


def why_leave(decision,skills,stance,free,reach,savings=None):
    from .g1_exchange import contact_grid
    now=decision['observed']
    clock=round(now*100.)
    state=decision['state']
    pos=np.asarray([v['point'] for v in skills])
    leads=np.array([v['lead'] for v in skills])*.01
    valid=np.linalg.norm(np.asarray([v['home'] for v in skills])-stance,axis=1)<1.e-6
    saved=np.zeros(len(pos)) if savings is None else np.asarray(savings)
    if saved.shape!=(len(pos),) or not np.all((saved>=0)&(saved<=60)&(saved==np.floor(saved))):
        raise ValueError('Invalid overlap window')
    openings=np.maximum(free-saved,clock).astype(int)
    def grid(busy,allowed,delay=leads,radius=reach):
        return contact_grid(now,state,pos,delay,np.maximum(busy,clock),radius,allowed)
    if grid(openings,valid):
        raise ValueError('There was a playable slot on the recorded clock')
    for reason,busy,mask,delay in (
            ('recovery',clock,valid,leads),('stance',openings,None,leads),
            ('stance_and_recovery',clock,None,leads),('lead',clock,None,np.zeros_like(leads))):
        options=grid(busy,mask,delay)
        if options:
            break
    else:
        reason='uncovered'
        options=grid(clock,None,np.zeros_like(leads),np.inf)
    row=dict(reason=reason,busy_s=round(max(0,free-clock)*.01,3))
    if options:
        dist,tick,j,at=options[0]
        row.update(nearest_m=float(dist),slot=j,busy_s=round((int(openings[j])-clock)*.01,3),
                   required_earlier_s=max(0,int(openings[j])+skills[j]['lead']-tick)*.01,
                   intercept_x=float(at[0]),intercept_y=float(at[1]),intercept_z=float(at[2]))
    return row


@lru_cache(maxsize=256)
def skill(folder):
    return json.loads((Path(folder)/'metrics.json').read_text())


@lru_cache(maxsize=32)
def switches(paths,lead,overlap,projection):
    from .g1_transition import overlap_table
    library=[]
    for folder in paths:
        with np.load(Path(folder)/'control.npz') as data:
            library.append({k:data[k] for k in ('q','hits','v')})
    return overlap_table(library,lead,overlap,projection)


def diagnosis(info):
    point=info['point']
    if point['fault']!='ground':
        return dict(reason=point['fault'])
    if point['last']!=point['winner']:
        return dict(reason='out')
    decisions=info['decisions']
    if not decisions or len(decisions)<=len(info['hits']):
        return dict(reason='no_decision')
    miss=decisions[-1]
    if miss['decision']!='leave':
        return dict(reason='swing_missed')
    j=miss['side']
    cfg=info['config']
    paths=list(cfg[('near','far')[j]])
    base=len(paths)
    hand=('left','right')[j]
    paths.extend(f'{prefix}_{hand}' for prefix in cfg.get('variants') or ())
    docs=[skill(f) for f in paths]
    names=[Path(f).name for f in paths]
    free,stance=0,docs[0]['home']
    previous=-1
    for choice in decisions[:-1]:
        if choice['side']==j and choice['decision']!='leave':
            previous=names.index(choice['decision'])
            old=docs[previous]
            free=round(choice['opportunity']*100.)+old['follow']
            stance=old.get('finish_home',old['home'])
    savings=None
    if cfg.get('overlap'):
        savings=switches(tuple(paths),cfg['lead'],cfg['overlap'],cfg.get('projection_limit',0.))[previous,:base]
    # A longer variant is considered only once its base contact is possible.
    return why_leave(miss,docs[:base],stance,free,cfg['reach'],savings)


def aggregate(rows):
    if not rows or len({v['seed'] for v in rows})!=len(rows):
        raise ValueError('Require nonempty independent trials with unique seeds')
    if any(r['winner'] is not None and r['fault'] in ('end','interrupted','timeout') for r in rows):
        raise ValueError('Invalid decided result on a truncated point')
    done=[v for v in rows if v['winner'] is not None]
    n=[v['hits'] for v in rows]
    m=[v['hits'] for v in done]
    def total(key):
        return sum(v[key] for v in rows)
    return dict(attempted=len(n),decided=len(m),capped=sum(v['fault']=='end' for v in rows),
                wins=[sum(v['winner']==j for v in done) for j in (0,1)],
                contacts=sum(n),crossings=total('cross'),all_max=max(n),
                all_median=float(np.median(n)),all_mean=float(np.mean(n)),
                decided_max=max(m,default=None),decided_mean=float(np.mean(m)) if m else None,
                falls=sum(v['fault']=='fall' for v in rows),post_falls=total('post_fall'),
                alternatives=total('alternatives'),requests=total('requests'),
                reasons=dict(Counter(v['reason'] for v in rows)),seconds=total('seconds'),
                work_s=total('wall_s'),jump_smashes=total('jump_smashes'),
                shots_at_least_20=sum(x>=20 for x in n))


def check(info,audit,summary):
    if (info['mode']!='closed_loop_rally' or info['assisted'] or info['config']['cooperate']
            or info['interrupted'] or not audit['same_grid'] or audit['max_motor_q_error']!=0.
            or audit['max_ball_error']!=0. or summary['hits']!=info['contacts']
            or summary['cross']!=info['net_crossings'] or summary['winner']!=info['point']['winner']
            or summary['seed']!=info['config']['seed'] or summary['fault']!=info['fault']
            or summary['duration']!=info['duration'] or len(info['hits'])!=info['contacts']
            or any(info[k]!=audit[k] for k in ('contacts','net_crossings','fault','duration'))):
        raise ValueError('Native trial and independent audit disagree')


def attribution(info):
    """Map physical contacts to actual requests, including incidental touches.

    A swing request is issued partway through a decision, and may miss. A
    recovering racket can still contact a shuttle after a leave. Neither
    event should shift the request indices assigned to later collisions.
    """
    issued={}
    for k,(r,a) in enumerate(zip(info['requests'],info['aim'],strict=True)):
        key=(a['side'],a['last'])
        if r['who']!=a['side'] or key in issued:
            raise ValueError('Ambiguous or inconsistent shot request')
        issued[key]=(k,.01*a['first'])
    result=[]
    consumed=set()
    for h in info['hits']:
        d=next((v for v in reversed(info['decisions']) if v['observed']<=h['time']),None)
        if not d or h['side']!=d['side']:
            result.append(('incidental',None))
            continue
        key=(d['side'],round(100*d.get('opportunity',-1.)))
        k,when=issued.get(key,(None,np.inf))
        if when>h['time'] or k in consumed:
            k=None
        if k is not None:
            consumed.add(k)
        result.append((d['decision'],k))
    return result


def load_group(folder):
    from .g1_review import contacts,takeoffs
    summary=json.loads((folder/'summary.json').read_text())
    trials=[json.loads(t) for t in (folder/'points.jsonl').read_text().splitlines()]
    if (len(trials)!=summary['attempted'] or len(trials)!=json.loads((folder/'settings.json').read_text())['points']
            or len({r['n'] for r in trials})!=len(trials)):
        raise ValueError('The requested batch is incomplete')
    rows,details=[],[]
    for row in trials:
        name=f"p{row['n']:03d}"
        info=json.loads((folder/name/'metrics.json').read_text())
        audit=json.loads((folder/(name+'_audit')/'metrics.json').read_text())
        check(info,audit,row)
        trial=f'{folder.name}/{name}'
        labels=contacts(info,audit)
        with np.load(folder/(name+'_audit')/'samples.npz') as data:
            labels=takeoffs(labels,audit,data)
        strict=0
        decisions=attribution(info)
        for contact,label,hit,(action,k) in zip(audit['strokes'],labels,info['hits'],decisions,strict=True):
            is_jump=jump_smash(hit,contact['jump'])
            strict+=int(is_jump)
            policy=info['requests'][k] if k is not None else {}
            details.append(dict(trial=trial,seed=row['seed'],**label,strict_jump=is_jump,
                        two_foot_smash=bool(is_jump and label['bilateral']),
                        skill=action,commanded=k is not None,proposal=policy.get('receiver_target'),
                        selected=policy.get('selected'),fallback=policy.get('option')))
        x,y,z=row['final_position']
        roster=audit['robots']
        req=info['requests']
        rows.append(dict(trial=trial,seed=row['seed'],winner=row['winner'],fault=row['fault'],
             hits=row['hits'],cross=row['cross'],seconds=info['duration'],wall_s=info['wall_s'],
             opening=row['opening_receiver'],start_slot=row['slot'],last=row['last'],
             final_x=x,final_y=y,final_z=z,post_fall=any(row['post_falls']),
             jump_smashes=strict,requests=len(req),alternatives=sum(r['option']>0 for r in req),
             peak_left=roster[0]['horizontal_peak_mps'],peak_right=roster[1]['horizontal_peak_mps'],
             distance_left=roster[0]['path_m'],distance_right=roster[1]['path_m'],
             max_slip_mps=max(r['loaded_slip_mps'] for r in roster),
             max_limit_rad=max(r['max_joint_excess_rad'] for r in roster),
             max_nonfoot_floor_m=max(r['nonfoot_floor']['depth_m'] for r in roster),
             **diagnosis(info)))
    return rows,details


def export(folders,out):
    rows,details=[],[]
    for folder in folders:
        a,b=load_group(folder)
        rows.extend(a)
        details.extend(b)
    stats=aggregate(rows)
    stats['uncommanded_contacts']=sum(not r['commanded'] for r in details)
    stats['types']=dict(Counter(r['shot'] for r in details))
    stats['by_side']=[]
    for j in (0,1):
        shots=[r for r in details if r['side']==j]
        stats['by_side'].append(dict(contacts=len(shots),jumps=sum(r['strict_jump'] for r in shots),
                                    types=dict(Counter(r['shot'] for r in shots))))
    out.mkdir(exist_ok=False,parents=True)
    for name,data in (('points',rows),('contacts',details)):
        columns=list(dict.fromkeys(k for r in data for k in r))
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns)
            w.writeheader()
            w.writerows(data)
    (out/'summary.json').write_text(json.dumps(stats,allow_nan=False,ensure_ascii=False,indent=2))
    print(json.dumps(stats,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--audit',action='store_true',
                        help='Replay missing point audits before computing aggregate scores')
    options=parser.parse_args()
    if options.audit:
        from .g1_audit import audit
        for group in options.source:
            for line in (group/'points.jsonl').read_text().splitlines():
                name=f"p{json.loads(line)['n']:03d}"
                dest=group/(name+'_audit')
                if not dest.exists():
                    print('Checking',group.name,name,flush=True)
                    audit(group/name,dest)
    export(options.source,options.out)
