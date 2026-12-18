"""Run dense pose estimation on verified training-only wide-camera segments."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from supermimic.scripts.extract_additional_badminton_pose import shirt_fraction
from .footwork_data import calibrate, check_lines
from .video_motion import projection, track_sections, unproject

ATHLETES=('lin_dan','lee_chong_wei')


def gray(image):
    return cv2.cvtColor(cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)


def detections(frame,result,cfg,p):
    if result.keypoints is None:
        return {}
    kps=result.keypoints.data.cpu().numpy().astype(np.float32)
    scale=np.array([640/frame.shape[1],360/frame.shape[0],1.])
    found={}
    for kp in kps:
        if kp[[5,6,11,12],2].min()<.35 or max(kp[15:17,2])<.28:
            continue
        xy=kp*scale
        hips=xy[11:13,:2].mean(0)
        world=unproject(p,hips,.94)
        if abs(world[0])>3.65 or abs(world[1])>8.1 or abs(world[1])<.08:
            continue
        side='near' if world[1]<0 else 'far'
        name,color=cfg[side]
        if name not in ATHLETES:
            continue
        fraction=shirt_fraction(frame,kp,color)
        if fraction<.21:
            continue
        feet=max(xy[15:17,1])/360
        low,high=cfg[side+'_feet']
        if not low-.055<feet<high+.01:
            continue
        found.setdefault(name,[]).append((xy,fraction))
    return {k:v[0] for k,v in found.items() if len(v)==1}


def extract(cfg,root,out,model,batch,size):
    assert cfg['split']=='train'
    source=root/'source'/(cfg['clip']+'.mp4')
    cap=cv2.VideoCapture(str(source))
    fps=cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_MSEC,1000*cfg['wide_reference_s'])
    valid,image=cap.read()
    if not valid:
        raise ValueError(source)
    corners,mat,probes=calibrate(gray(image),cfg["match_id"])
    p=projection(np.linalg.inv(mat))
    assert check_lines(gray(image),probes)[0]
    cap.release()
    cap=cv2.VideoCapture(str(source))
    start,stop=(round(s*fps) for s in cfg['accepted_local_s'])
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    wide=0
    records={}
    inputs=[]
    numbers=[]
    def infer():
        if not inputs:
            return
        outputs=model.predict(inputs,imgsz=size,conf=.21,classes=[0],device=0,
                              half=True,verbose=False,save=False)
        for frame,k,pred in zip(inputs,numbers,outputs,strict=True):
            pairs=detections(frame,pred,cfg,p)
            for who,(kp,color) in pairs.items():
                records.setdefault(who,[]).append((k,kp,color))
        inputs.clear()
        numbers.clear()
    for k in range(start,stop):
        ok,image=cap.read()
        if not ok:
            break
        if not check_lines(gray(image),probes)[0]:
            continue
        wide+=1
        inputs.append(image)
        numbers.append(k)
        if len(inputs)==batch:
            infer()
    infer()
    cap.release()
    report=dict(clip=cfg['clip'],match=cfg['match_id'],split=cfg['split'],fps=fps,wide_frames=wide,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),players={})
    for who,rows in records.items():
        ids,kp,color=map(np.array,zip(*rows,strict=True))
        side='near' if who==cfg['near'][0] else 'far'
        sections=track_sections(ids,kp,fps)
        target=out/(cfg['clip']+'_'+who+'.npz')
        np.savez_compressed(target,frame=ids,fps=fps,near=(side=='near'),player=who,clip=cfg['clip'],
            kp=kp.astype(np.float32),shirt=color,camera=p,corners=corners,match=cfg['match_id'])
        report['players'][who]=dict(side=side,frames=len(ids),sections=len(sections),
            coherent_frames=sum(map(len,sections)),file=target.name,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (out/(cfg['clip']+'.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('../athlete_data'))
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--size',type=int,default=1280)
    ap.add_argument('--batch',type=int,default=16)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    models=YOLO(str(args.root/'source/yolo11s-pose.pt'))
    clips=json.loads((args.root/'expanded_video_sources.json').read_text())['matches']
    for cfg in sorted(clips,key=lambda c:c['clip']):
        if cfg['split']=='train':
            extract(cfg,args.root,args.out,models,args.batch,args.size)

if __name__=="__main__":
    main()
