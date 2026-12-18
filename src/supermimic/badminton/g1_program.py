"""Separate motion references for full-rally imitation from motor supervision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


FIELDS={'q','v','t','steps','hits','recoil'}


def reference(plan):
    """Strip teacher motor outputs and simulator warm starts."""
    n=len(plan['steps'])
    for k,shape in dict(q=(n+1,36),v=(n+1,35),t=(n+1,),steps=(n,),
                        hits=(n+1,8),recoil=(n,35)).items():
        if plan[k].shape!=shape or not np.isfinite(plan[k]).all():
            raise ValueError('Invalid reference '+k)
    if (n<3 or np.min(plan['steps'])<1 or np.max(plan['steps'])>24
            or not np.allclose(np.diff(plan['t']),plan['steps']*.0005,atol=1.e-10,rtol=0.)):
        raise ValueError('Invalid control clock')
    return {k:plan[k].copy() for k in sorted(FIELDS)}


def execute(data,policy):
    if set(data)!=FIELDS:
        raise ValueError('Use only a reference with no teacher controls')
    plan=reference(data)
    n=len(plan['steps'])
    u,K=policy.infer(plan['q'],plan['v'])
    if u.shape!=(n,29) or K.shape!=(n,29,70) or not np.isfinite(u).all() or not np.isfinite(K).all():
        raise ValueError('Invalid motor predictions')
    return dict(plan,ctrl=u,K=K)


def verified(meta,trial):
    from .g1_corpus import verify_teacher
    info=json.loads((trial/'metrics.json').read_text())
    audit=json.loads((trial.with_name(trial.name+'_audit')/'metrics.json').read_text())
    verify_teacher(json.loads(meta.read_text()),info,audit)
    return info


def teacher(info,side):
    from .g1_finish import join
    folder=Path(info['plans'][side])
    meta=json.loads((folder/'metrics.json').read_text())
    if meta['hand']!=info['handedness'][side] or meta['side']!=('near','far')[side]:
        raise ValueError('Wrong side in full-rally policy')
    if (folder/'finish.npz').exists():
        with np.load(Path(meta['original'])/'control.npz') as a,np.load(folder/'finish.npz') as b:
            return join(dict(a),dict(b))
    with np.load(folder/'control.npz') as f:
        return dict(f)


def prepare(meta,trial,out):
    info=verified(meta,trial)
    out.mkdir(parents=True,exist_ok=False)
    for j,hand in enumerate(info['handedness']):
        plan=teacher(info,j)
        ref=reference(plan)
        target=out/hand
        target.mkdir()
        np.savez_compressed(target/'reference.npz',**ref)
        data=dict(hand=hand,side=('near','far')[j],teacher_rally=str(trial.resolve()),
                  annotations=str(meta.resolve()),controls=len(ref['steps']))
        (target/'metrics.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
        print(data['side'],hand,data['controls'],sorted(ref))


def labels(folder,info):
    """Training only. Enforce the match-level split before reading controls."""
    proof=verified(Path(info['annotations']),Path(info['teacher_rally']))
    plan=teacher(proof,proof['handedness'].index(info['hand']))
    with np.load(folder/'reference.npz') as f:
        if set(f)!=FIELDS or any(not np.array_equal(f[k],plan[k]) for k in FIELDS):
            raise ValueError('Rally reference changed since preparation')
    return plan


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--meta',type=Path,required=True)
    p.add_argument('--trial',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    prepare(args.meta,args.trial,args.out)
