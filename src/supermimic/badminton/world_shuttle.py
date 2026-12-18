"""Select moving cork observations in court coordinates for a panning camera.

Save every candidate peak, the raw winner and the confidence of the runner-up.
No interpolation and no person, shot, speed, flight or outcome labels are used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .video_motion import heat_features


def peaks(h,count=5):
    """Extract distinct islands in the native probability map."""
    row=np.zeros((count,3),np.float32)
    clean=h.copy()
    for i in range(count):
        k=int(clean.argmax())
        y,x=divmod(k,h.shape[1])
        if clean[y,x]<.105:
            break
        row[i]=heat_features(clean)[:3]
        clean[max(0,y-8):y+9,max(0,x-8):x+9]=0.
    return row


def select(candidates):
    """Suppress repeat peaks on rigid scenery, then require local motion support."""
    from scipy.spatial import cKDTree
    c=candidates.copy()
    if c.ndim!=3 or c.shape[2]!=3 or not np.isfinite(c).all():
        raise ValueError('Expected finite coordinates and confidence')
    n,k,_=c.shape
    if k<2:
        raise ValueError('Multiple candidates required')
    t,j=np.where(c[:,:,2]>.11)
    x=c[t,j,:2]
    groups=cKDTree(x).query_ball_point(x,r=2.25)
    for i,g in enumerate(groups):
        age=abs(t[g]-t[i])
        if (age>3).sum()>=7 or len(g)>=10:
            c[t[i],j[i],2]=0.
    xy=c[:,:,:2]
    conf=c[:,:,2].copy()
    valid=conf>.13
    evidence=np.zeros((n,k,2))
    for delta in (1,2,3):
        d=np.linalg.norm(xy[delta:,:,None]-xy[:-delta,None,:],axis=-1)/delta
        linked=(d/1.65).clip(.35,1.)*np.exp(-(d/54.)**2)
        weight=linked*(valid[delta:,:,None]&valid[:-delta,None,:])
        evidence[delta:,:,0]=np.maximum(evidence[delta:,:,0],weight.max(axis=2))
        evidence[:-delta,:,1]=np.maximum(evidence[:-delta,:,1],weight.max(axis=1))
    evidence[0,:,0]=evidence[0,:,1]
    evidence[-1,:,1]=evidence[-1,:,0]
    rank=conf*(.20+.80*evidence.mean(axis=2))
    ids=np.argsort(-rank,axis=1)[:,:2]
    best=c[np.arange(n),ids[:,0]]
    alt=c[np.arange(n),ids[:,1]]
    result=np.c_[best,alt[:,2]]
    result[rank.max(axis=1)<.208]=[-1.,-1.,0.,0.]
    return result


def stabilized(frames,pan):
    """Resample each frame in the same reference projection as the pose labels."""
    out=[]
    for im,m in zip(frames,pan,strict=True):
        src=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA)
        out.append(cv2.warpAffine(src,m,(640,360),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP))
    return out


def retrack(cfg,session,capture,folder,i):
    from .video_rallies import heatmaps
    name=f'point_{i:03d}'
    file=folder/(name+'.npz')
    meta=json.loads(file.with_suffix('.json').read_text())
    data=dict(np.load(file))
    if (meta['fixture']!=5 or meta['index']!=i or meta['use']!='motion_only' or
            not data['wide'].all() or not np.array_equal(data['frame'],
            meta['original_frame']+np.arange(meta['frames']))):
        raise ValueError('A single continuous match 05 interval is required')
    capture.set(cv2.CAP_PROP_POS_FRAMES,meta['original_frame'])
    frames=[]
    for _ in data['frame']:
        ok,bgr=capture.read()
        if not ok:
            raise ValueError('Truncated source video')
        frames.append(bgr)
    if cfg.original:
        from .world_video import compensate
        multi=np.stack([peaks(h) for h in heatmaps(session,frames)])
        multi=compensate(multi,data['pan'],data['wide'])
    else:
        multi=np.stack([peaks(h) for h in heatmaps(session,stabilized(frames,data['pan']))])
    selected=select(multi)
    old=data['shuttle']
    data.update(shuttle=selected,candidates=multi,previous=old)
    meta.update(original_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                stabilized=not cfg.original,detected_ball=int((selected[:,2]>.35).sum()))
    path=cfg.out/name
    np.savez_compressed(path.with_suffix('.npz'),**data)
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    good=lambda x:int(((x[:,2]>.26)&(x[:,2]>x[:,3]*1.14)).sum())
    print(i,len(data['frame']),good(old),good(selected),flush=True)


def main():
    import onnxruntime as ort
    import torch
    from .world_video import digest
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--source',type=Path,nargs='+',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--original',action='store_true')
    ap.add_argument('--ids',type=int,nargs='+')
    cfg=ap.parse_args()
    model=cfg.base/'weights/tracknet3_fp32.onnx'
    video=cfg.base/'m05_full.mp4'
    if (digest(model)!='c0a4248e4626cb14c90375d8304d710caff0ef039590db9e3f515908fb19c513'
        or digest(video)!='b210dc39a219d5ec5bb87ef980f5bce0d3ed1ebf1234d21d5342b24273a1f913'):
        raise ValueError('Unknown recording or model')
    cv2.setNumThreads(1)
    torch.cuda.init()
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    session=ort.InferenceSession(str(model),sess_options=options,
                     providers=['CUDAExecutionProvider','CPUExecutionProvider'])
    capture=cv2.VideoCapture(str(video))
    cfg.out.mkdir(parents=True,exist_ok=False)
    try:
        ids=cfg.ids or sorted(int(p.stem[6:]) for src in cfg.source for p in src.glob('point_*.json'))
        if len(set(ids))!=len(ids):
            raise ValueError('Repeated ID')
        for i in ids:
            folder,=[src for src in cfg.source if (src/f'point_{i:03d}.npz').is_file()]
            retrack(cfg,session,capture,folder,i)
    finally:
        capture.release()


if __name__=='__main__':
    main()
