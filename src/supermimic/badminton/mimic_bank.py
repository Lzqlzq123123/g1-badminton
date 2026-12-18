"""Convert a train-only PHUMA selection to mjlab G1 tracking motions at 50 Hz."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation,Slerp


def convert(rows,fps):
    """Rows are world xyz, xyzw and native G1 joints. Keep clips independent."""
    if (rows.ndim!=2 or rows.shape[1]!=36 or len(rows)<3 or not 15<=fps<=120
            or not np.isfinite(rows).all()):
        raise ValueError("bad G1 reference")
    t=np.arange(len(rows))/fps
    time=np.arange(int(np.floor(t[-1]*50+1e-7))+1)/50
    time[-1]=min(time[-1],t[-1])
    if len(time)<3:
        raise ValueError("reference is too short")
    pos=interp1d(t,rows,axis=0)(time)
    root=pos[:,:3].copy()
    root[:,:2]-=root[0,:2].copy()
    q=pos[:,7:].copy()
    rot=Slerp(t,Rotation.from_quat(rows[:,3:7]))(time)
    quat=rot.as_quat(scalar_first=True)
    changes=(quat[1:]*quat[:-1]).sum(1)<0.
    quat[1:]*=np.cumprod(np.where(changes,-1.,1.))[:,None]
    w=np.empty_like(root)
    w[1:-1]=(rot[2:]*rot[:-2].inv()).as_rotvec()*25.
    w[0]=(rot[1]*rot[0].inv()).as_rotvec()*50.
    w[-1]=(rot[-1]*rot[-2].inv()).as_rotvec()*50.
    values=dict(root_pos_w=root,root_quat_w=quat,root_lin_vel_w=np.gradient(root,axis=0)*50.,
                root_ang_vel_w=w,joint_pos=q,joint_vel=np.gradient(q,axis=0)*50.)
    return {k:np.ascontiguousarray(a,dtype=np.float32) for k,a in values.items()}


def select(rows,n):
    groups=("sprint","running","jump_candidate","fast_lateral","braking_candidate",
            "backward","left","right","turn_left","turn_right","forward")
    reserved={r['source'] for r in rows if r['split']!='train'}
    candidates=[r for r in rows if r['split']=='train' and r['source'] not in reserved and r['seconds']>=1.15
        and set(groups).intersection(r['skills'])]
    def rank(r):
        group=min(i for i,k in enumerate(groups) if k in r['skills'])
        return group,hashlib.sha256(('g1-sm-v1/'+r['clip']).encode()).digest()
    candidates.sort(key=rank)
    used=set()
    distinct=[]
    more=[]
    for r in candidates:
        (more if r['source'] in used else distinct).append(r)
        used.add(r['source'])
    return (distinct+more)[:n]


def pack(root,out,n,lafan):
    from .agility_motion import read_clip
    from .footwork import JOINTS
    out.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(l) for l in (root/'phuma/locomotion_v1/clips.jsonl').read_text().splitlines()]
    selected=select(rows,n)
    bank=[]
    manifest=[]
    checks=set()
    def add(data,row):
        code=hashlib.sha256(b''.join(a.tobytes() for a in data.values())).hexdigest()
        if code not in checks:
            bank.append(data)
            checks.add(code)
            manifest.append(dict(**row,frames=len(data['joint_pos']),sha256=code))
    if lafan:
        for f in sorted((root/'lafan1/g1').glob("*.csv")):
            if f.name.startswith(('walk','run','sprint','jumps')) and 'subject4' not in f.name:
                add(convert(np.loadtxt(f,delimiter=','),30),
                    dict(source='lafan1/'+f.stem,clip=f.name,skills=[f.stem.split('_')[0]],split='train'))
    with zipfile.ZipFile(root/"phuma/data.zip") as z:
        for i,row in enumerate(selected):
            with z.open(row['clip']) as f:
                item=read_clip(f)
            data=convert(np.column_stack([item['root_trans'],item['root_ori'],item['dof_pos']]),float(item['fps']))
            add(data,row)
            if i%1500==0:
                print(i,len(selected),flush=True)
    for key in bank[0]:
        np.save(out/(key+'.npy'),np.concatenate([d[key] for d in bank]))
    np.save(out/'fps.npy',np.array(50.))
    np.save(out/'motion_ends.npy',np.cumsum([r['frames'] for r in manifest]))
    (out/'joint_names.json').write_text(json.dumps([j+'_joint' for j in JOINTS]))
    (out/'motion_names.json').write_text(json.dumps([r['clip'] for r in manifest]))
    (out/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest))
    report=dict(clips=len(manifest),sources=len({r['source'] for r in manifest}),
        frames=sum(r['frames'] for r in manifest),fps=50,
        counts=Counter(k for r in manifest for k in r['skills']))
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('../athlete_data/g1_agility_20261206'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--n',type=int,default=12000)
    p.add_argument('--lafan',action='store_true')
    args=p.parse_args()
    print(pack(**vars(args)))


if __name__=='__main__':
    main()
