"""Unseen-fixture evaluation inputs from the 2010 final.

Only use the verified ends of the first two games. Reserve the entire
competition for reporting. Racket reach from pose tracking is not ball contact.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def groups(rows):
    from .video_motion import segments
    serve={'发高远球':'High Serve','发小球':'Short Serve','发平高球':'Flat Serve'}
    known={**serve,'中场腾空抽杀球':'Jump Smash','短杀':'Short Smash',
           '长杀':'Smash(Full-length)','接发球击杀球':'Smash Return of Serve',
           '平高球':'Flat Clear','高远球':'High Clear','接发球击高远球':'Clear Return of Serve'}
    ends={'下半区':'Lower Half','上半区':'Upper Half'}
    events=[]
    for row in rows:
        if row['location'] not in ends or int(row['start'])>int(row['end']):
            raise ValueError('Unknown half court or invalid event')
        s=row['label']
        events.append(dict(row,location=ends[row['location']],label=known.get(s,s),source_label=s))
    return segments(events)


def sides(indices):
    from .fine_intent import FIXTURES
    _,players,_,spans,phase,*_=FIXTURES[6]
    if phase!='holdout':
        raise ValueError('Unrecognized roster')
    for a,b,upper in spans:
        if indices and min(indices)>=a and max(indices)<b:
            return next(p for p in players if p!=upper),upper
    return None


def calibrate_view(frames):
    from .footwork_data import calibrate,check_lines,line_evidence
    from .video_motion import projection
    from .video_extract import gray
    best=None
    # Seed with broadcast court lines. Refine with paint pixels on the
    # current rally, then check the inner court markings in every frame.
    initial=np.array([[209.,122.],[448.,122.],[512.,337.],[154.,338.]])
    for im in frames[::max(len(frames)//4,1)]:
        g=gray(im)
        for dx,dy in ((0.,0.),(-3.,1.),(3.,-1.),(0.,-3.),(0.,3.)):
            try:
                corners,mat,probe=calibrate(g,'m06',initial=initial+[dx,dy])
                camera=projection(np.linalg.inv(mat))
            except (IndexError,ValueError,np.linalg.LinAlgError):
                continue
            if not check_lines(g,probe)[0]:
                continue
            e=line_evidence(g,probe)
            score=float(np.mean((abs(e.argmax(axis=2)-3)<=1)&(e.max(2)>12)))
            if best is None or score>best[0]:
                best=score,camera,corners,probe
    if best is None:
        return
    score,camera,corners,probe=best
    wide=np.array([check_lines(gray(im),probe)[0] for im in frames],dtype=bool)
    return score,camera,corners,wide


def main():
    import cv2
    from .world_video import digest
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('../athlete_data'))
    ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--camera-only',action='store_true')
    ap.add_argument('--ids',type=int,nargs='+')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    video=args.base/'m06_full.mp4'
    table=args.data/'source/fine_badminton/match06.csv'
    model=args.data/'source/yolo11s-pose.pt'
    weights=args.base/'weights/tracknet3_fp32.onnx'
    hashes={f.name:digest(f) for f in (video,table,model,weights)}
    if (hashes[video.name]!='3857ef3cdd5e52b2badb5c0fc1432cc5359ed9a3df8e08036988be59baf9d5a2'
        or hashes[table.name]!='26a610d291c0c98a6134f646625ce07fb82a35d2b39759bef870089b342c1d2e'
        or hashes[weights.name]!='c0a4248e4626cb14c90375d8304d710caff0ef039590db9e3f515908fb19c513'
        or hashes[model.name]!='1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba'):
        raise ValueError('Different fixture or pose estimator')
    with table.open(encoding='utf-8-sig') as f:
        rallies=groups(csv.DictReader(f))
    cap=cv2.VideoCapture(str(video))
    if (cap.get(cv2.CAP_PROP_FPS)!=25. or cap.get(cv2.CAP_PROP_FRAME_COUNT)!=130420
            or cap.get(cv2.CAP_PROP_FRAME_WIDTH)!=1280):
        raise ValueError('Unexpected video grid')
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'sources.json').write_text(json.dumps(hashes,indent=2))
    if not args.camera_only:
        import torch
        import onnxruntime as ort
        from ultralytics import YOLO
        from .video_rallies import players,ball
        torch.set_num_threads(1)
        torch.cuda.init()
        net=YOLO(str(model))
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=1
        track=ort.InferenceSession(str(weights),sess_options=opt,
                                   providers=['CUDAExecutionProvider','CPUExecutionProvider'])
    for i,seq in enumerate(rallies):
        if args.ids and i not in args.ids:
            continue
        which=sides([s['row'] for s in seq])
        if not which:
            continue
        near,far=which
        lo,hi=seq[0]['start']-4,seq[-1]['end']+10
        if hi-lo<50:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES,lo)
        frames=[]
        for _ in range(hi-lo):
            ok,frame=cap.read()
            if not ok:
                raise ValueError('Truncated footage')
            frames.append(frame)
        view=calibrate_view(frames)
        if view is None or view[3].mean()<.95:
            print(i,'uncalibrated',0. if view is None else round(view[3].mean(),3),flush=True)
            continue
        strength,cam,corners,active=view
        print(i,'calibrated',lo,hi,len(seq),near,round(active.mean(),3),flush=True)
        if args.camera_only:
            continue
        poses=players(net,frames,cam,near,kits=('yellow','yellow'))
        flight=ball(track,frames)
        report=dict(index=60000+i,fixture=6,parent=i,original_frame=lo,frames=len(frames),
                    split='test',near=near,far=far,fps=25.,events=seq,corners=corners.tolist(),
                    court_fraction=float(active.mean()),paint_score=strength,
                    identified=(poses[:,:,11,2]>.4).mean(0).tolist(),
                    detected_ball=int((flight[:,2]>.35).sum()))
        stem=args.out/f'point_{60000+i:03d}'
        stem.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        np.savez_compressed(stem.with_suffix('.npz'),kp=poses,camera=cam,
                            wide=active,frame=lo+np.arange(len(frames)),fps=25.,shuttle=flight)
        print(i,'tracked',np.round(report['identified'],3),report['detected_ball'],flush=True)
    cap.release()


if __name__=='__main__':
    main()
