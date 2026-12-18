"""Retain continuous, jointly observed parts of World Final rallies.

Each exported clip stays on its parent's train/development side. Never join
detections across a camera cut, move a shot or count it as a new tactic.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .g1_corpus import coverage,split


def chunks(raw):
    """Trim unobserved edges. Break at lost views or a long gap in either hip track."""
    frames=raw['frame']
    if float(raw['fps'])!=25. or np.any(np.diff(frames)!=1):
        raise ValueError('Input must preserve the 25 Hz source clock')
    both=raw['wide'] & (raw['kp'][:,:,11:13,2].mean(axis=2)>.40).all(axis=1)
    ids=np.flatnonzero(both)
    if not len(ids):
        return
    # A cut loses the camera itself. A short keypoint dropout can still
    # leave the other player and all six lines observed.
    cuts=(np.diff(ids)>7) | (np.diff(np.cumsum(~raw['wide'])[ids])>0)
    for run in np.split(ids,np.flatnonzero(cuts)+1):
        start,end=int(run[0]),int(run[-1])+1
        if end-start>=50 and coverage(subsequence(raw,start,end)) is None:
            yield start,end


def subsequence(raw,lo,hi):
    return {k:v if k in ('camera','fps') else v[lo:hi] for k,v in raw.items()}


def export(folders,out,parents=None):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(dir=out.parent,prefix='.'+out.name+'.'))
    seen,labels=set(),set()
    totals={}
    try:
        for folder in folders:
            for path in sorted(folder.glob('point_*.json')):
                m=json.loads(path.read_text())
                i=m['index']
                if parents is not None and i not in parents:
                    continue
                if (m['fixture']!=5 or m['use']!='motion_only' or i in seen or
                        not 0<=i<67 or path.stem!=f'point_{i:03d}'):
                    raise ValueError('Unrecognized or repeated parent '+str(path))
                seen.add(i)
                file=path.with_suffix('.npz')
                sha=hashlib.sha256(file.read_bytes()).hexdigest()
                with np.load(file) as z:
                    raw=dict(z)
                if not np.array_equal(raw['frame'],np.arange(m['frames'])+m['original_frame']):
                    raise ValueError('Incorrect source time '+str(path))
                for j,(lo,hi) in enumerate(chunks(raw)):
                    if j>=100:
                        raise ValueError('Too many clips in one parent')
                    index=50000+100*i+j
                    data=subsequence(raw,lo,hi)
                    start=int(data['frame'][0])
                    events=[e for e in m['events'] if start<=e['start']<start+hi-lo]
                    if not events:
                        continue
                    for e in events:
                        if e['row'] in labels:
                            raise ValueError('Repeated source event')
                        labels.add(e['row'])
                    meta=dict(m,index=index,parent=i,parent_sha256=sha,
                              source=str(file.resolve()),original_frame=start,frames=hi-lo,
                              events=events,split=split(m),court_fraction=float(data['wide'].mean()),
                              identified=(data['kp'][:,:,11,2]>.40).mean(0).tolist(),
                              detected_ball=int((data['shuttle'][:,2]>.35).sum()))
                    p=stage/f'point_{index:03d}'
                    np.savez_compressed(p.with_suffix('.npz'),**data)
                    p.with_suffix('.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
                    totals.setdefault(meta['split'],Counter()).update(
                        clips=1,frames=hi-lo,events=len(events))
        if not totals:
            raise ValueError('No reliable intervals')
        result=dict(parents=sorted(seen),splits=totals)
        (stage/'sources.json').write_text(json.dumps(result,indent=2))
        stage.rename(out)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,nargs='+',required=True)
    ap.add_argument('--range',type=int,nargs=2,metavar=('FIRST','STOP'))
    ap.add_argument('--out',type=Path,required=True)
    cfg=ap.parse_args()
    print(json.dumps(export(cfg.source,cfg.out,range(*cfg.range) if cfg.range else None)))
