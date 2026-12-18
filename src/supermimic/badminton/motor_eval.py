"""Score native G1 motor tracking over the entire video, including missed frames.

Distances are capped at 2 m. The first failed frame and the unobserved suffix
receive this cap and zero credit for every timely action. Joint, yaw and
path statistics describe only the executed prefix. All rates are micro means.
Shot readiness is a reference tracking proxy, never a shuttle hit count.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def geometry(q,scene):
    import mujoco
    m,d,mot=scene
    site=m.site('near/sweet_spot').id
    span,spot,normal,soles=[],[],[],[]
    for row in q:
        d.qpos[:]=row
        mujoco.mj_fwdPosition(m,d)
        feet=d.geom_xpos[mot.foot_capsules].mean(axis=1)
        span.append(np.linalg.norm(feet[0,:2]-feet[1,:2]))
        spot.append(d.site_xpos[site].copy())
        normal.append(d.site_xmat[site].reshape(3,3)[:,2].copy())
        soles.append(mot.sole_clearance(d))
    return dict(span=np.array(span),spot=np.array(spot),normal=np.array(normal),
                clearance=np.array(soles))


def target(x,scene):
    q=np.column_stack([x[:,:3],Rotation.from_euler('xyz',x[:,3:6]).as_quat(scalar_first=True),x[:,6:]])
    return dict(q=q,index=np.arange(len(q)),**geometry(q,scene))


def heading(q):
    mat=Rotation.from_quat(q[:,3:7],scalar_first=True).as_matrix()
    return np.unwrap(np.arctan2(mat[:,1,0],mat[:,0,0]))


def velocity(q):
    if len(q)<2:
        return np.zeros((len(q),2))
    return np.gradient(q[:,:2],axis=0)*50.


def path(q):
    return np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()


def rate(a,b):
    return float(a/b) if b else None


def score(ref,act,hand,shots,fall):
    q=np.asarray(act['q'])
    goal=np.asarray(ref['q'])
    n=len(goal)
    k=len(q)-int(fall)
    shots=np.asarray(shots,dtype=int)
    if (not 1<=len(q)<=n or (len(q)<n and not fall) or hand not in ('left','right')
            or not np.array_equal(act['index'],np.arange(len(q)))
            or np.any((shots<0)|(shots>=n))):
        raise ValueError('Inconsistent rollout length, hand or event index')
    for a,size in ((ref,n),(act,len(q))):
        for name,tail in [('q',(36,)),('spot',(3,)),('normal',(3,)),('span',()),('clearance',(2,))]:
            if a[name].shape!=(size,*tail) or not np.isfinite(a[name]).all():
                raise ValueError(f'Invalid {name} samples')
    if act['load'].shape!=(len(q),2) or not np.isfinite(act['load']).all():
        raise ValueError('Invalid load')
    q=q[:k]
    xy=np.linalg.norm(q[:,:2]-goal[:k,:2],axis=1)
    gap=np.linalg.norm(act['spot'][:k]-ref['spot'][:k],axis=1)
    cos_angle=np.sum(act['normal'][:k]*ref['normal'][:k],axis=1)
    ready=(gap<=.25)&(cos_angle>=np.cos(np.radians(25.)))&(xy<=.35)
    air=ref['clearance'].min(axis=1)>.06
    jumped=(act['clearance'][:k].min(axis=1)>.06)&(act['load'][:k].max(axis=1)<1.)
    wide=ref['span']>=.65
    v=velocity(goal)
    speed=np.linalg.norm(v,axis=1)
    burst=speed>=2.5
    actual=velocity(q)
    projected=np.sum(actual*v[:k],axis=1)/speed[:k].clip(.01)
    def capped(x):
        return float((np.minimum(x,2.).sum()+2.*(n-k))/n)
    def fraction(mask,ok):
        return rate((mask[:k]&ok).sum(),mask.sum())
    angle=heading(q) if k else np.empty(0)
    delta=angle-heading(goal)[:k]
    first=26 if hand=='left' else 33
    return dict(clips=1,falls=int(fall),planned=n,tracked=k,coverage=k/n,
                xy_capped_m=capped(xy),spot_capped_m=capped(gap),
                within_50cm=float((xy<=.50).sum()/n),
                shots=len(shots),shot_ready=rate(ready[shots[shots<k]].sum(),len(shots)),
                burst_frames=int(burst.sum()),burst_match=fraction(burst,projected>=.8*speed[:k]),
                wide_frames=int(wide.sum()),wide_match=fraction(wide,act['span'][:k]>=.65),
                air_frames=int(air.sum()),air_match=fraction(air,jumped),
                yaw_deg=rate(np.degrees(abs(np.arctan2(np.sin(delta),np.cos(delta)))).sum(),k),
                turns_deg=float(np.degrees(np.ptp(angle))) if k else 0.,
                wrist_rad=rate(abs(q[:,first:first+3]-goal[:k,first:first+3]).sum(),3*k),
                path_m=float(path(q)),goal_path_m=float(path(goal)),
                peak_mps=float(np.linalg.norm(actual,axis=1).max(initial=0.)))


def combine(rows):
    if not rows:
        raise ValueError('Empty cohort')
    summed=('clips','planned','tracked','falls','shots','burst_frames','wide_frames','air_frames',
            'path_m','goal_path_m')
    out={key:sum(row[key] for row in rows) for key in summed}
    for key,weight in [('xy_capped_m','planned'),('spot_capped_m','planned'),('within_50cm','planned'),
                       ('coverage','planned'),('shot_ready','shots'),('burst_match','burst_frames'),
                       ('wide_match','wide_frames'),('air_match','air_frames'),
                       ('yaw_deg','tracked'),('wrist_rad','tracked')]:
        out[key]=rate(sum((row[key] or 0)*row[weight] for row in rows),out[weight])
    for key in ['peak_mps','turns_deg']:
        out[key]=max(row[key] for row in rows)
    return out


def evaluate(bank,runs,split):
    from .mimic_motor import build
    scenes,cache,groups,rows={},{},{},[]
    for run in runs:
        for row in json.loads((run/'metrics.json').read_text()):
            model=Path(row['model'])
            tag=model.parent.name+'/'+model.stem
            side,hand,clip=row['side'],row['hand'],row['clip']
            name=f'point_{clip:03d}'
            meta=json.loads((bank/(name+'.json')).read_text())
            if meta['split']!=split:
                continue
            if hand not in scenes:
                scenes[hand]=build(hand)
            scene=scenes[hand]
            stem=f'{name}_{side}'
            key=hand,stem
            if key not in cache:
                with np.load(bank/(stem+'.npz')) as f:
                    x=f['x']
                location='Lower Half' if side=='near' else 'Upper Half'
                shots=[round(50*(e['start']-meta['original_frame'])/meta['fps'])
                       for e in meta['events'] if e['location']==location]
                cache[key]=(target(x,scene),[s for s in shots if 0<=s<len(x)])
            ref,shots=cache[key]
            with np.load(run/f'{model.parent.name}_{model.stem}_{stem}.npz') as f:
                act=dict(f)
            act['span']=geometry(act['q'],scene)['span']
            record=score(ref,act,hand,shots,row['fall'])
            group=groups.setdefault((tag,hand),{})
            if clip in group:
                raise ValueError(f'Duplicate clip {clip} in {tag}')
            group[clip]=record
            rows.append(dict(model=tag,hand=hand,side=side,clip=clip,**record))
    if not groups:
        raise ValueError('No rollouts in this split')
    roster=set(next(iter(groups.values())))
    if any(set(g)!=roster for g in groups.values()):
        raise ValueError('Models are missing different clips')
    totals=[dict(model=tag,hand=hand,**combine(list(group.values())))
            for (tag,hand),group in groups.items()]
    return dict(split=split,ids=sorted(roster),models=totals,clips=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--split',choices=('train','validation','test'),default='validation')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=evaluate(a.bank,a.runs,a.split)
    for row in result['models']:
        print(json.dumps(row,allow_nan=False))
    with a.out.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)


if __name__=='__main__':
    main()
