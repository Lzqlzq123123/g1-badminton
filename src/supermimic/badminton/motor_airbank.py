"""Build handedness-balanced 50 Hz jump practice for the G1 motor policy.

Keep the original tactical identity and train/evaluation split intact. Only
the pose reference and a contact emphasis mask can be transformed. The other
arm must learn its own commands in physics. These rows are never matches.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def windows(height,feet):
    """Require evidence of a two-foot flight, rise and preceding support."""
    height,feet=np.asarray(height),np.asarray(feet)
    if (height.ndim!=1 or feet.shape!=(len(height),2) or
            not np.isfinite(height).all() or not np.isfinite(feet).all()):
        raise ValueError('Invalid flight measurements')
    low=feet.min(1)
    flags=np.diff(np.r_[0,(low>.066).astype(int),0])
    clips=[]
    for a,b in zip(np.flatnonzero(flags==1),np.flatnonzero(flags==-1),strict=True):
        if b-a<6 or a<29 or b+14>len(height) or low[a:b].max()<.125:
            continue
        start=max(0,a-58)
        support=(low[start:a]<.022)
        if support.sum()<8 or not support[:-11].any():
            continue
        base=np.median(height[start:a][support])
        if height[a:b].max()-base<.095:
            continue
        clips.append((int(start),int(min(b+44,len(height)))))
    return clips


def export(out,index,file,meta,side,hand,segment):
    from .g1_skills import orient
    if meta.get('split')!='train':
        raise ValueError('Never augment a sealed rally')
    if (side not in ('near','far') or hand not in ('left','right')
            or meta.get(side)!={'left':'lin_dan','right':'lee_chong_wei'}[hand]
            or meta.get('single_hand',hand)!=hand
            or file.stem!=f"point_{meta['index']:03d}_{side}"):
        raise ValueError('Source and arm disagree')
    a,b=segment
    with np.load(file) as f:
        poses=f['x']
        if not 0<=a<b<=len(poses):
            raise ValueError('Invalid crop')
        x=poses[a:b]
        impact=f['impact'][a:b]
    if (x.shape!=(b-a,35) or impact.shape!=(b-a,)
            or not np.isfinite(x).all() or not np.isfinite(impact).all()):
        raise ValueError('Bad pose data')
    name=f'point_{index:03d}'
    doc=dict(index=index,split='train',use='motion_only',augmentation='paired_jump_v1',
             source_index=meta['index'],source_hand=hand,source_side=side,
             source=str(file.resolve()),source_hash=hashlib.sha256(file.read_bytes()).hexdigest(),
             fixture=meta.get('fixture',7),crop=[a,b],clock_hz=50)
    for j,(role,destination) in enumerate([('left','near'),('right','far')]):
        y,_=orient(x,int(side=='far'),hand,j,role)
        np.savez_compressed(out/f'{name}_{destination}.npz',x=y,impact=impact)
    (out/(name+'.json')).write_text(json.dumps(doc,indent=2,ensure_ascii=False))
    return doc


def build_bank(roots,out,include):
    from .mimic_motor import build
    from .motor_eval import target
    from .motor_ppo import provenance
    from .g1_corpus import split
    scenes={hand:build(hand) for hand in ('left','right')}
    out.mkdir(parents=True,exist_ok=False)
    clips=[]
    if include:
        for meta in sorted(include.glob('point_*.json')):
            row=json.loads(meta.read_text())
            if row['split']!='train' or row.get('use')!='motion_only' or 'motor_contacts' not in row:
                raise ValueError('Expected the paired training corpus')
            for suffix in ('.json','_near.npz','_far.npz'):
                f=include/(meta.stem+suffix)
                shutil.copyfile(f,out/f.name)
            clips.append(row['index'])
    seen=set()
    samples=[]
    for root in roots:
        for path in sorted(root.glob('point_*.json')):
            meta=json.loads(path.read_text())
            if meta['split']!='train' or meta.get('augmentation'):
                continue
            if 'source_index' not in meta and split(meta)!='train':
                raise ValueError(f'Bad training split at {path}')
            hands=[meta['single_hand']] if 'single_hand' in meta else ['left','right']
            for hand in hands:
                side=provenance(path,hand,True)
                file=root/(path.stem+'_'+side+'.npz')
                with np.load(file) as archive:
                    x=archive['x']
                if np.ptp(x[:,2])<.095:
                    continue
                data=target(x,scenes[hand])
                for a,b in windows(x[:,2],data['clearance']):
                    key=hashlib.sha256(x[a:b].tobytes()).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    number=8200000+len(samples)
                    doc=export(out,number,file,meta,side,hand,(a,b))
                    samples.append(doc)
                    clips.append(number)
        print(root.name,len(samples),flush=True)
    result=dict(clips=clips,jump_windows=len(samples),
                sources=Counter(d['source_hand'] for d in samples),
                frames_per_hand=sum(d['crop'][1]-d['crop'][0] for d in samples),
                samples=samples)
    (out/'bank.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print({k:v for k,v in result.items() if k not in ('samples','clips')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots',type=Path,nargs='+',required=True)
    parser.add_argument('--include',type=Path,help='Also retain full paired training references')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    build_bank(args.roots,args.out,args.include)
