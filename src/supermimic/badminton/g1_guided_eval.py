"""Reconcile a multi-rally guided policy with motor, contact and camera audits.

These scores describe reference-conditioned tracking. A two-handed model pair
can appear in either court orientation. Contact labels from the recordings are
kept separate from the operational, post-impact shot classification.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


def speed_bouts(t,speed,threshold=2.5,minimum=.2):
    """Integrate linear speed across threshold crossings on a variable time grid."""
    t,s=np.asarray(t,float),np.asarray(speed,float)
    if (t.ndim!=1 or t.shape!=s.shape or len(t)<2 or not np.isfinite(t+s).all()
            or (s<0.).any() or (np.diff(t)<=0.).any() or min(threshold,minimum)<=0.):
        raise ValueError('Invalid time series for sustained movement')
    moving=s>=threshold
    edges=np.diff(np.r_[False,moving,False].astype(int))
    def edge(i,j):
        return t[i]+(threshold-s[i])*(t[j]-t[i])/(s[j]-s[i])
    bouts=[]
    for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True):
        start=t[a] if a==0 else edge(a-1,a)
        end=t[-1] if b==len(t) else edge(b-1,b)
        if end-start+1.e-9<minimum:
            continue
        # A clipped first/last interval has zero length outside the observed grid.
        duration=np.diff(np.r_[start,t[a:b],end])
        values=np.r_[threshold,s[a:b],threshold]
        distance=duration@((values[1:]+values[:-1])*.5)
        bouts.append(dict(start_s=float(start),end_s=float(end),distance_m=float(distance),
                          peak_mps=float(s[a:b].max())))
    return bouts


def shared_pair(scenes):
    @lru_cache(None)
    def checksum(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()
    pair={}
    for info in scenes:
        hands=info['handedness']
        files=info['config'].get('pupils')
        if len(hands)!=2 or set(hands)!={'left','right'} or not files:
            raise ValueError('Each scene must identify two hands and two policies')
        for hand,file in zip(hands,files,strict=True):
            path=Path(file).resolve()
            digest=checksum(path)
            if pair.setdefault(hand,dict(file=str(path),sha256=digest))['sha256']!=digest:
                raise ValueError('Rallies use different weights for the same hand')
    if not pair:
        raise ValueError('Empty comparison')
    return pair


def classify_hit(hit,jump,bilateral):
    from .g1_benchmark import jump_smash
    from .g1_exchange import classify
    low=min(jump['left_m'],jump['right_m']) if jump['both_feet_airborne'] else 0.
    actual=classify(hit['point'],hit['incoming'],hit['outgoing'],low)
    air=jump_smash(hit,jump)
    return dict(actual=actual,air_smash=air,two_foot_smash=air and bool(bilateral))


def pooled_mean(items):
    values=[r for r in items if r['n']]
    if not values:
        raise ValueError('No measured samples')
    return sum(r['n']*r['mean'] for r in values)/sum(r['n'] for r in values)


def load(path):
    return json.loads((path/'metrics.json').read_text())


def report(path,info):
    from .g1_review import contacts,takeoffs,footwork,align_reference
    audit=path.with_name(path.name+'_audit')
    comparison=path.with_name(path.name+'_similarity')
    a,s=load(audit),load(comparison)
    if (info['mode']!='actuated_guided' or not info['assisted'] or
            any(info[k]!=a[k] for k in ('contacts','net_crossings','fault','duration')) or
            info['contacts']!=len(info['hits']) or info['net_crossings']!=len(info['nets']) or
            s['strokes']['observed']!=info['contacts'] or len(info['recovery'])!=2 or
            a['recovery_error']!=0.):
        raise ValueError(f'Inconsistent guided trial {path}')
    rows=contacts(info,a)
    bouts=[]
    with np.load(audit/'samples.npz') as samples:
        rows=footwork(takeoffs(rows,a,samples),samples)
        for j,hand in enumerate(info['handedness']):
            speed=np.linalg.norm(samples[f'v_{j}'][:,:2],axis=1)
            for run in speed_bouts(samples[f't_{j}'],speed):
                bouts.append(dict(trial=path.name,hand=hand,**run))
    with (comparison/'contacts.csv').open(encoding='utf-8-sig',newline='') as stream:
        source=list(csv.DictReader(stream))
    rows=align_reference(rows,source)
    shots=[]
    for hit,entry,row,ref in zip(info['hits'],a['strokes'],rows,source,strict=True):
        label=classify_hit(hit,entry['jump'],row['bilateral'])
        shots.append(dict(trial=path.name,reference=ref['reference_label'],**label,
                          delta_ms=float(ref['delta_ms']),**row))
    errors=s['strokes']['errors_m']
    d=s['robots']
    robots=a['robots']
    summary=dict(trial=path.name,near=info['handedness'][0],fault=info['fault'],
        hits=info['contacts'],cross=info['net_crossings'],reference=s['strokes']['reference'],
        seconds=info['duration'],missing=s['strokes']['missing'],
        falls=int(info['fault']=='fall'),post_falls=sum(h['fell'] for h in info['recovery']),
        air_smashes=sum(h['air_smash'] for h in shots),
        bilateral_smashes=sum(h['two_foot_smash'] for h in shots),
        rapid_bouts=len(bouts),peak_mps=max(r['horizontal_peak_mps'] for r in robots),
        stance_m=max(r['max_feet_separation_m'] for r in robots),
        path_m=sum(r['path_m'] for r in robots),max_self_m=max(r['self_penetration_m'] for r in robots),
        max_sole_m=max(r['max_sole_penetration_m'] for r in robots),
        max_limit_rad=max(r['max_joint_excess_rad'] for r in robots),
        nonfoot_ground_m=max(r['nonfoot_floor']['depth_m'] for r in robots),
        replay_error=max(a['max_motor_q_error'],a['max_ball_error']),
        ballistic_error_m=a['flight']['max_position_error_m'],
        avg_hit_error_m=errors['mean'],max_hit_error_m=errors['max'],
        avg_timing_error_ms=s['strokes']['errors_ms']['mean'],
        avg_pelvis_m=pooled_mean(r['video_fit']['horizontal_m'] for r in d),
        avg_joints_px=pooled_mean(r['projected_px']['all'] for r in d),
        shuttle_samples=s['shuttle_px']['n'],median_shuttle_px=s['shuttle_px']['median'])
    return summary,shots,bouts,s


def export(paths,out):
    if len({p.name for p in paths})!=len(paths):
        raise ValueError('Duplicate rally IDs')
    scenes=[load(p) for p in paths]
    pair=shared_pair(scenes)
    if len({Path(s['config']['source']).resolve() for s in scenes})!=len(scenes):
        raise ValueError('Repeated input rally')
    rows,strokes,runs,comparisons=[],[],[],[]
    for path,info in zip(paths,scenes,strict=True):
        row,shots,bouts,s=report(path,info)
        rows.append(row)
        strokes.extend(shots)
        runs.extend(bouts)
        comparisons.append(s)
    resolution={tuple(r['resolution']) for r in comparisons}
    if len(resolution)!=1:
        raise ValueError('Do not mix camera resolutions in a pixel average')
    def total(key):
        return sum(r[key] for r in rows)
    pooled={k:total(k) for k in ('reference','hits','missing','cross','seconds','falls','post_falls',
                 'air_smashes','bilateral_smashes','rapid_bouts','path_m','shuttle_samples')}
    pooled.update({k:max(r[k] for r in rows) for k in ('peak_mps','stance_m','max_self_m',
                  'max_sole_m','max_limit_rad','nonfoot_ground_m','replay_error','ballistic_error_m')})
    robots=[r for s in comparisons for r in s['robots']]
    pooled.update(avg_hit_error_m=pooled_mean(s['strokes']['errors_m'] for s in comparisons),
                  avg_timing_error_ms=pooled_mean(s['strokes']['errors_ms'] for s in comparisons),
                  avg_pelvis_m=pooled_mean(r['video_fit']['horizontal_m'] for r in robots),
                  avg_joints_px=pooled_mean(r['projected_px']['all'] for r in robots),
                  avg_shuttle_px=pooled_mean(s['shuttle_px'] for s in comparisons))
    stats=dict(mode='actuated_guided',models=pair,rallies=len(rows),resolution=resolution.pop(),
               terminals=dict(Counter(r['fault'] for r in rows)),totals=pooled,
               source_labels=dict(Counter(r['reference'] for r in strokes)),
               inferred_labels=dict(Counter(r['actual'] for r in strokes)))
    out.mkdir(parents=True,exist_ok=False)
    for name,table in (('rallies',rows),('strokes',strokes),('runs',runs)):
        if not table:
            continue
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (out/'summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False,allow_nan=False))
    print(json.dumps(pooled,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    export(args.source,args.out)
