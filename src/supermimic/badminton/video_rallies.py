"""Synchronize both G1 training targets to Fine-Badminton training fixture 7."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from .footwork_data import calibrate,check_lines,CORNERS,line_evidence
from .video_motion import heat_features,projection,segments,unproject,admissible
from .video_extract import gray
from supermimic.scripts.extract_additional_badminton_pose import shirt_fraction

# Coarse hand measurements used to fit the actual camera from court paint.
CAMERAS=[[188,138,95,345],[191,142,101,342],[188,139,99,341],[192,143,105,340],
         [186,136,95,342],[183,132,89,345],[187,138,98,344],[190,139,99,344]]


def camera(frames,expanded=False):
    candidates=[]
    # The end-court broadcast lens was re-framed between points. These are
    # starting boxes only. Fit the four outer and check the six inner lines
    # in the original pixels before accepting any additional view.
    boxes=CAMERAS
    if expanded:
        boxes=boxes+[[183,131,87,345],[184,134,90,345],[185,140,98,342],
                     [187,140,98,342],[185,138,95,343],[182,129,84,347],
                     [183,134,89,347],[191,141,100,342],[185,134,92,344],
                     [190,139,96,346],[187,137,98,346],[183,136,90,346]]
    for image in frames[::max(1,len(frames)//5)]:
        frame=gray(image)
        for x,y,x0,y0 in boxes:
            CORNERS['m07']=[[x,y],[640-x,y],[640-x0,y0],[x0,y0]]
            try:
                corners,mat,probe=calibrate(frame,'m07')
                p=projection(np.linalg.inv(mat))
            except (IndexError,ValueError,np.linalg.LinAlgError):
                continue
            if not check_lines(frame,probe)[0]:
                continue
            e=line_evidence(frame,probe)
            strength=np.mean((abs(e.argmax(axis=2)-3)<=1)&(e.max(2)>12))
            penalty=.015*np.sum(np.abs(corners[[0,2],1]-corners[[1,3],1]))
            candidates.append((strength-penalty,p,corners,probe))
    if not candidates:
        return None
    score,p,corners,probe=max(candidates,key=lambda g:g[0])
    ok=np.array([check_lines(gray(im),probe)[0] for im in frames])
    return p,corners,ok,float(score)


def heatmaps(session,frames,*,batch=6):
    """TrackNetV3 FP32, RGB median and eight frames, remaining channels zero."""
    small=np.stack([cv2.resize(f,(512,288),interpolation=cv2.INTER_AREA)[:,:,::-1] for f in frames])
    median=np.median(small[::max(1,len(small)//60)],axis=0).astype(np.float32)/255.
    total=np.zeros(small.shape[:3],np.float32)
    scale=np.zeros(len(frames),np.float32)
    windows=np.unique(np.r_[np.arange(0,len(frames)-7,2),len(frames)-8])
    wi=np.array([1,2,3,4,4,3,2,1],np.float32)
    for j in range(0,len(windows),batch):
        starts=windows[j:j+batch]
        x=np.zeros((len(starts),32,288,512),np.float32)
        x[:,:3]=median.transpose(2,0,1)
        for i,k in enumerate(starts):
            x[i,3:27]=small[k:k+8].transpose(0,3,1,2).reshape(24,288,512)/255.
        result=session.run(None,{'input':x})[0]
        for k,h in zip(starts,result,strict=True):
            total[k:k+8]+=wi[:,None,None]*h
            scale[k:k+8]+=wi
    if len(frames)<8 or not np.all(scale>0):
        raise ValueError('Need a complete eight-frame window for every observation')
    total/=scale[:,None,None]
    return total


def ball(session,frames,*,batch=6):
    return np.asarray([heat_features(h) for h in heatmaps(session,frames,batch=batch)])


def players(model,video,cam,near,kits=None):
    """Use half-court, projection, kit and confidence. Leave occlusions blank."""
    tracks=np.zeros((len(video),2,17,3),np.float32)
    # The net's ground projection in the lower 2017 camera lies below
    # the fixed foot gate used by the higher 2014 camera.
    net_level=cam[1,3]/cam[2,3] if kits is not None and 'neutral' in kits else None
    for start in range(0,len(video),16):
        images=video[start:start+16]
        preds=model.predict(images,imgsz=1280,device=0,classes=[0],verbose=False,conf=.12,save=False)
        cropped=model.predict([im[26:470,215:1065] for im in images],imgsz=1184,device=0,
                              classes=[0],verbose=False,conf=.15,save=False)
        for j,(image,result,zoom) in enumerate(zip(images,preds,cropped,strict=True)):
            ranks=np.full(2,-1.)
            choices=[]
            if result.keypoints is not None:
                choices.extend(result.keypoints.data.cpu().numpy())
            if zoom.keypoints is not None:
                choices.extend(zoom.keypoints.data.cpu().numpy()+np.float32([215,26,0]))
            for kp in choices:
                if kp[[5,6,11,12],2].mean()<.42:
                    continue
                xy=kp*np.float32([640/image.shape[1],360/image.shape[0],1])
                hips=xy[11:13,:2].mean(0)
                pos=unproject(cam,hips,.94)
                if abs(pos[0])>3.8 or abs(pos[1])>8.9:
                    continue
                for end in (0,1):
                    if (1-2*end)*pos[1]>.38 or not admissible(xy,end,net_level):
                        continue
                    yellow=(near=='lin_dan')==(end==0)
                    color=kits[end] if kits is not None else ('yellow+green' if yellow else 'pink+red')
                    if color is None:
                        continue
                    kit=shirt_fraction(image,kp,color)
                    if kit<.12:
                        continue
                    rank=.5*kit+kp[5:,2].mean()+.4*kp[15:17,2].mean()
                    if rank>ranks[end]:
                        ranks[end]=rank
                        tracks[start+j,end]=xy
    return tracks


def main():
    from ultralytics import YOLO
    import torch
    import onnxruntime as ort
    from .fine_intent import FIXTURES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('../athlete_data'))
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ids',nargs='+',type=int,required=True)
    p.add_argument('--expanded',action='store_true')
    p.add_argument('--lead-frames',type=int,
                   help='Include court frames before the first labelled return')
    args=p.parse_args()
    if args.lead_frames is not None and args.lead_frames<0:
        p.error('lead-frames must be nonnegative')
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    video=args.base/'m07_full.mp4'
    csvfile=args.data/'source/fine_badminton/match07.csv'
    rows=list(csv.DictReader(csvfile.open(encoding='utf-8-sig')))
    groups=segments(rows)
    _,roster,_,spans,split,*_=FIXTURES[7]
    assert split=='train'
    cap=cv2.VideoCapture(str(video))
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    assert fps==25.
    weights=args.base/'weights/tracknet3_fp32.onnx'
    pose=args.data/'source/yolo11s-pose.pt'
    info={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (pose,csvfile,weights,video)}
    info['heatmap_source']='https://huggingface.co/jinergenkai/badminton-analysis-web'
    (args.out/'sources.json').write_text(json.dumps(info,indent=2))
    assert info[weights.name]=='c0a4248e4626cb14c90375d8304d710caff0ef039590db9e3f515908fb19c513'
    torch.cuda.init()
    model=YOLO(str(pose))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    session=ort.InferenceSession(str(weights),sess_options=opts,providers=['CUDAExecutionProvider','CPUExecutionProvider'])
    print('providers',session.get_providers(),flush=True)
    for i in args.ids:
        group=groups[i]
        lead=(3 if i==71 else 0) if args.lead_frames is None else args.lead_frames
        lo,hi=group[0]['start']-lead,group[-1]['end']+12
        if lo<0:
            raise ValueError('Lead-in predates the recording')
        far=next(who for a,b,who in spans if a<=group[0]['row']<b)
        near=next(who for who in roster if who!=far)
        cap.set(cv2.CAP_PROP_POS_FRAMES,lo)
        seq=[]
        for _ in range(hi-lo):
            ok,f=cap.read()
            if not ok:
                break
            seq.append(f)
        if len(seq)<8:
            print('rejected incomplete clip',i,len(seq),flush=True)
            continue
        view=camera(seq,expanded=args.expanded)
        if view is None:
            print('rejected noncourt camera',i,flush=True)
            continue
        cam,corners,active,strength=view
        if active.mean()<.55:
            print('rejected unstable camera',i,active.mean(),flush=True)
            continue
        poses=players(model,seq,cam,near)
        flight=ball(session,seq)
        report=dict(index=i,original_frame=lo,fps=fps,frames=len(seq),split=split,near=near,far=far,
            corners=corners.tolist(),court_fraction=float(active.mean()),paint_score=strength,
            identified=(poses[:,:,11,2]>.4).mean(0).tolist(),
            detected_ball=int((flight[:,2]>.35).sum()),events=group,expanded=args.expanded)
        print(i,str({k:v for k,v in report.items() if k not in ('events','corners')}),flush=True)
        stem=args.out/f'point_{i:03d}'
        stem.with_suffix('.json').write_text(json.dumps(report,indent=2))
        np.savez_compressed(stem.with_suffix('.npz'),kp=poses,camera=cam,
            wide=active,frame=lo+np.arange(len(seq)),fps=fps,shuttle=flight)
    cap.release()


if __name__=='__main__':
    main()
