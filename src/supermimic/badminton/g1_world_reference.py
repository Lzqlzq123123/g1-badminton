"""Re-estimate motion timing for a reviewed match 05 training rally.

Frame offsets below are coarse measurements of the image trajectory at
direction changes, including the final unlabelled attempt. The fitted times
are continuous. The tactical annotations and partitions stay unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .g1_corpus import split
from .video_flight import estimate


# Native frame numbers relative to frame 3643 in the 25 Hz release.
TURN=np.array([6.,34.2,50.,75.45,102.6,109.6,126.3,146.,164.,172.,184.,190.])
# Weak evidence under the smash. Use image estimates for initialization only.
# Frame 103 through 105 includes an advertising board during camera motion.
UV={5:[237.,95.],6:[315.,121.]}


def review(meta,t):
    if (meta.get('fixture')!=5 or meta['index']!=50600 or meta['parent']!=6 or
            meta['original_frame']!=3643 or meta['frames']!=199 or meta['fps']!=25. or
            split(meta)!='train' or (meta['near'],meta['far'])!=('lin_dan','lee_chong_wei') or
            meta['use']!='motion_only' or [r['row'] for r in meta['events']]!=list(range(55,66))):
        raise ValueError('Incorrect recording, source clock, or split')
    if (t.shape!=TURN.shape or not np.all(np.isfinite(t)) or
            np.max(abs(t-TURN))>1.361 or np.any(np.diff(t)<4.)):
        raise ValueError('Unexpected reviewed impact times')
    marks=np.rint(t).astype(int)+meta['original_frame']
    events=[]
    for i,(e,a,b) in enumerate(zip(meta['events'],marks[:-1],marks[1:],strict=True)):
        if e['location']!=('Upper Half' if i%2 else 'Lower Half'):
            raise ValueError('Incorrect playing end')
        events.append(dict(e,annotation_start=e['start'],annotation_end=e['end'],
                           start=int(a),end=int(b)))
    return dict(meta,events=events,unlabelled_frame=int(marks[-1]),
                reviewed_turn_priors=TURN.tolist(),reviewed_turns=t.tolist(),
                excluded_shuttle_offsets=[103,104,105])


def reconstruct(source,fit,out):
    name='point_50600'
    file=source/(name+'.npz')
    meta=json.loads(file.with_suffix('.json').read_text())
    body=json.loads((fit/(name+'.json')).read_text())
    review(meta,TURN)
    if (meta['original_sha256']!=body['sha256'] or not meta['stabilized'] or
            split(body)!='train' or meta['events']!=body['events']):
        raise ValueError('Mismatched body poses or tracking pass')
    raw=dict(np.load(file))
    if not np.array_equal(raw['frame'],3643+np.arange(199)):
        raise ValueError('Incomplete trajectory')
    sides=np.arange(len(TURN))%2
    q=np.stack([np.load(fit/'body'/f'{name}_{s}.npz')['x'] for s in ('near','far')])
    centers=q[sides,np.rint(TURN).astype(int),:3]
    d=raw['shuttle'].copy()
    valid=d[:,2]>.26
    uv=np.stack([np.interp(TURN,np.flatnonzero(valid),x[valid]) for x in d[:,:2].T],axis=1)
    for number,xy in UV.items():
        uv[number-1]=xy
    d[103:106,2:]=0.
    record,stats=estimate(raw['camera'],d,centers,TURN,25.,initial_uv=uv,radius=1.36)
    if (not stats['converged'] or stats['median_px']>=3. or stats['p90_px']>=8. or
            stats['max_gap']>=.055 or stats['observations']<140 or stats['min_net_z']<1.54):
        raise ValueError('Weak flight reconstruction')
    revised=review(meta,record['frame'])
    revised.update(observation_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    out.mkdir(exist_ok=False,parents=True)
    (out/(name+'.json')).write_text(json.dumps(revised,indent=2,allow_nan=False))
    np.savez_compressed(out/(name+'.npz'),**record,centers=centers,sides=sides)
    (out/'fit.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','fit','out'):
        p.add_argument('--'+k,required=True,type=Path)
    args=p.parse_args()
    reconstruct(args.source,args.fit,args.out)
