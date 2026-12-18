"""Repair horizontal drift in 50 Hz skeleton references before motor training.

The only variables are two horizontal translations on each video frame.
Feet, racket and COM move together. Vertical travel, orientations, joint
motions and impact times stay exactly as tracked. The original archive is
also the scoring target for every evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation


def add(ab,rhs,coeff,weight,residual):
    """Accumulate D.T W D and -D.T W e in symmetric banded storage."""
    n=len(weight)
    for j,c in enumerate(coeff):
        rhs[j:j+n]-=c*weight[:,None]*residual
        for k in range(j,len(coeff)):
            ab[k-j,j:j+n]+=c*coeff[k]*weight


def correct(centre,feet,clearance,impact):
    """Use foot contact and momentum to separate motion from depth jitter.

    The flight objective assumes constant horizontal COM velocity. In stance
    the acceleration cost is softened. An iteratively reweighted hinge makes
    large acceleration spikes expensive without penalizing sustained speed.
    """
    n=len(centre)
    if (n<4 or centre.shape!=(n,2) or feet.shape!=(n,2,2) or clearance.shape!=(n,2) or
            impact.shape!=(n,) or not all(np.isfinite(x).all() for x in
                                         (centre,feet,clearance,impact))):
        raise ValueError('Expected a synchronized 50 Hz skeleton and sole track')
    dt=.02
    centre=centre.astype(float)
    ab=np.zeros((4,n))
    ab[0]=(1.+1.15*impact.clip(0.,1.))/.062**2
    rhs=np.zeros_like(centre)
    # Discount uncertain rolling contacts. Never count a swinging foot
    # merely because the other foot is planted.
    near=np.clip((.032-clearance)/.024,0.,1.)
    for j in range(2):
        v=np.diff(feet[:,j],axis=0)/dt
        ground=np.minimum(near[1:,j],near[:-1,j])
        confidence=ground**2/(1.+(np.linalg.norm(v,axis=1)/1.1)**4)
        add(ab,rhs,[-1./dt,1./dt],confidence/.39**2,v)
    jerk=np.diff(centre,3,axis=0)/dt**3
    add(ab,rhs,np.array([-1.,3.,-3.,1.])/dt**3,np.full(n-3,1./164.**2),jerk)
    flight=(clearance.min(1)>.038)
    air=flight[:-2]&flight[1:-1]&flight[2:]
    weight=np.where(air,1./1.28**2,1./11.9**2)
    D=np.array([1.,-2.,1.])/dt**2
    acc=np.diff(centre,2,axis=0)/dt**2
    pressure=np.zeros(n-2)
    for k in range(6):
        a,b=ab.copy(),rhs.copy()
        add(a,b,D,weight+pressure,acc)
        delta=solveh_banded(a,b,lower=True,check_finite=False)
        actual=acc+np.diff(delta,2,axis=0)/dt**2
        factor=np.maximum(0.,1.-13.5/np.maximum(np.linalg.norm(actual,axis=1),.001))
        pressure=.64*pressure+.36*factor/3.18**2
    return delta


def measure(x,scene):
    import mujoco
    m,d,w=scene
    q=np.column_stack([x[:,:3],Rotation.from_euler('xyz',x[:,3:6]).as_quat(scalar_first=True),x[:,6:]])
    centre,feet,sole=[],[],[]
    for row in q:
        d.qpos[:]=row
        mujoco.mj_fwdPosition(m,d)
        centre.append(d.subtree_com[w.pelvis,:2].copy())
        feet.append(d.geom_xpos[w.foot_capsules,:2].mean(1))
        sole.append(w.sole_clearance(d))
    return np.array(centre),np.array(feet),np.array(sole)


def evidence(x,com,delta):
    adjusted=x[:,:2]+delta
    speed=lambda p:np.linalg.norm(np.gradient(p,.02,axis=0),axis=1)
    acc=lambda p:np.r_[0.,np.linalg.norm(np.diff(p,2,axis=0)/.02**2,axis=1),0.]
    return np.c_[speed(x[:,:2]),speed(adjusted),acc(com),acc(com+delta),
                 np.linalg.norm(delta,axis=1)]


def summary(stacks):
    a=np.vstack(stacks)
    return dict(tracks=len(stacks),poses=len(a),columns=['hip_speed','new_speed','com_acceleration',
                'new_com_acceleration','horizontal_adjustment'],average=a.mean(0).tolist(),
                p95=np.quantile(a,.95,axis=0).tolist(),p99=np.quantile(a,.99,axis=0).tolist(),
                maximum=a.max(0).tolist(),sprint_frames=(a[:,:2]>=2.5).sum(0).tolist(),
                over_25_mps2=(a[:,2:4]>25.).sum(0).tolist())


def export(source,out):
    from .mimic_motor import build
    from .motor_teacher import select
    scenes={h:build(h) for h in ('left','right')}
    report={}
    records=[]
    out.mkdir(parents=True,exist_ok=False)
    for meta in sorted(source.glob('point_*.json')):
        doc=json.loads(meta.read_text())
        split=doc['split']
        if split not in ('train','validation'):
            continue
        shutil.copy2(meta,out/meta.name)
        for hand,scene in scenes.items():
            side=select(doc,split,hand)
            if not side:
                continue
            path=meta.with_name(meta.stem+'_'+side+'.npz')
            with np.load(path) as z:
                arr=dict(z)
            x=arr['x']
            if x.shape[1]!=35 or x.dtype.kind!='f' or not np.isfinite(x).all():
                raise ValueError('Invalid G1 skeleton')
            com,feet,sole=measure(x,scene)
            if doc.get('actuated'):
                # This motor trace has already been physically integrated.
                delta=np.zeros_like(com)
            else:
                delta=correct(com,feet,sole,arr['impact'])
            y=x.copy()
            y[:,:2]+=delta
            delta=y[:,:2]-x[:,:2]
            report.setdefault(split,[]).append(evidence(x,com,delta))
            item=dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      actuated=bool(doc.get('actuated')),split=split,
                      shift_m=float(np.linalg.norm(delta,axis=1).mean()))
            records.append(item)
            if doc.get('actuated'):
                shutil.copy2(path,out/path.name)
            else:
                arr['x']=y
                np.savez_compressed(out/path.name,**arr)
    if not records:
        raise ValueError('No usable tracks')
    result={k:summary(v) for k,v in report.items()}
    manifest=dict(source=str(source.resolve()),tracks=records,stats=result)
    (out/'path_stats.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(export(a.source,a.out),allow_nan=False))


if __name__=='__main__':
    main()
