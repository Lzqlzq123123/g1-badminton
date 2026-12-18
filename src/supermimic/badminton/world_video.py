"""Court calibration and paired pose capture for Fine-Badminton match 05.

This fixture already supplied GGAB direction counts. Its clips add pose
examples only. Exclude them from tactical event counts and final testing.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .footwork_data import calibrate,check_lines,line_evidence
from .video_motion import projection,segments


def assignment(scores):
    """The red jersey is the left-handed racket in this fixture only."""
    means=[]
    for column in scores.T:
        clear=column[np.isfinite(column)&(abs(column)>.085)]
        if len(clear)<max(4,len(column)*.34):
            return None
        sign=float(np.sign(clear.sum()))
        if np.mean(sign*clear>0.)<.85:
            return None
        means.append(sign)
    if len(means)!=2 or means[0]*means[1]!=-1:
        return None
    return int(means[0]<0.)


def calibrate_end(gray):
    """Find a moving, end-on camera by its four lines, then check six more."""
    if gray.shape!=(360,640):
        raise ValueError('Expected a gray 640 by 360 image')
    segments_=cv2.createLineSegmentDetector().detect(gray)[0]
    if segments_ is None:
        return None
    sides=[[],[]]
    level=[[],[]]
    for x,y,u,v in segments_.reshape(-1,4):
        if abs(v-y)<4. and abs(x-u)>73.:
            h=(y+v)/2
            if 105.<h<166. or 302.<h<360.:
                level[int(h>200.)].append((float(abs(x-u)),float(h)))
        if abs(v-y)>63. and max(v,y)>210.:
            slope=float((u-x)/(v-y))
            if .664<abs(slope)<.81:
                sides[int(slope>0.)].append((float(abs(v-y)),slope,float(x-slope*y)))
    if not all(sides) or not level[1]:
        return None
    # A baseline above row 353 needs edge padding for the line probes.
    padded=np.pad(gray,((0,20),(0,0)),mode='edge')
    def edge(side,h):
        options=sorted(sides[side],reverse=True)[:4]
        return np.median([m*h+b for _,m,b in options])
    def heights(lines):
        result=[]
        for _,y in sorted(lines,reverse=True):
            if all(abs(a-y)>4. for a in result):
                result.append(y)
        return result[:3]
    best=None
    for bottom in heights(level[1]):
        for top in heights(level[0])+[bottom-h for h in (208,202,214,197,219)]:
            if not 192.<bottom-top<224.:
                continue
            corners=[[edge(j,h),h] for j,h in ((0,top),(1,top),(1,bottom),(0,bottom))]
            if not 181.<corners[1][0]-corners[0][0]<242.:
                continue
            try:
                tuned,m,probe=calibrate(padded,'2011 WC',corners)
                if not np.isfinite(tuned).all() or tuned.min()<2 or tuned[:,0].max()>638:
                    continue
                if not check_lines(gray,probe)[0]:
                    continue
                p=projection(np.linalg.inv(m))
                e=line_evidence(gray,probe)
            except (IndexError,ValueError,np.linalg.LinAlgError):
                continue
            strength=float(np.mean((abs(e.argmax(axis=2)-3)<=1)&(e.max(2)>12)))
            if best is None or strength>best[-1]:
                best=p,tuned,probe,strength
    return best

def compensate(observations,transforms,good):
    """Bring detections back to the reference camera. Never fill missing frames."""
    output=observations.copy()
    flat=output.reshape(len(output),-1,output.shape[-1])
    inverse=np.stack([cv2.invertAffineTransform(x) for x in transforms])
    flat[:,:,:2]=np.einsum('nij,nkj->nki',inverse[:,:,:2],flat[:,:,:2])+inverse[:,None,:,2]
    flat[~good,:,2:]=0.
    return output


def view(sequence):
    """Estimate pan from tracked paint and validate in the observed pixels."""
    from .video_extract import gray
    planes=np.stack([gray(im) for im in sequence])
    options=[]
    for j in np.unique(np.linspace(1,len(planes)-2,7).round().astype(int)):
        found=calibrate_end(planes[j])
        if found is not None:
            options.append((found,j))
    if not options:
        return None
    (cam,corners,probe,score),idx=max(options,key=lambda p:p[0][-1])
    first=planes[idx]
    mask=np.zeros_like(first)
    cv2.polylines(mask,[np.int32(corners)],True,255,9)
    for s in probe:
        a,b=s[[0,-1],6]
        offset=(b-a)*.14
        cv2.line(mask,tuple(np.int32(a-offset)),tuple(np.int32(b+offset)),255,7)
    xy=cv2.goodFeaturesToTrack(first,maxCorners=170,qualityLevel=.007,minDistance=6,mask=mask)
    if xy is None or len(xy)<10:
        return None
    xy=xy.reshape(-1,2)
    affine=np.repeat(np.eye(2,3)[None],len(planes),axis=0)
    good=np.zeros(len(planes),dtype=bool)
    for j,im in enumerate(planes):
        moved,valid,err=cv2.calcOpticalFlowPyrLK(first,im,xy,None,winSize=(25,25),maxLevel=3)
        ok=(valid.ravel()==1)&(err.ravel()<15.)
        if ok.sum()>=9:
            a,keep=cv2.estimateAffinePartial2D(xy[ok],moved.reshape(-1,2)[ok],ransacReprojThreshold=1.9)
            if (a is not None and keep.sum()>=8 and .92<a[0,0]<1.08 and
                    abs(a[0,1])<.05 and abs(a[:,2]).max()<82.):
                affine[j]=a
        taps=probe@affine[j,:,:2].T+affine[j,:,2]
        if (taps[:,:, :,0].min()>=0. and taps[:,:,:,0].max()<639.4 and
                taps[:,:,:,1].min()>=0. and taps[:,:,:,1].max()<359.4):
            good[j]=check_lines(im,taps)[0]
        if not good[j]:
            good[j]=check_lines(im,probe)[0]
            affine[j]=np.eye(2,3)
    return cam,corners,affine,good,score


def pose(model,sequence,camera,pan,wide):
    from supermimic.scripts.extract_additional_badminton_pose import shirt_fraction
    from .video_motion import admissible,unproject
    # Keep the two highest shirt scores on either half before deciding ends.
    tracks=np.zeros((len(sequence),2,2,17,3),np.float32)
    colours=np.full((len(sequence),2),np.nan)
    for start in range(0,len(sequence),16):
        frames=sequence[start:start+16]
        preds=model.predict(frames,imgsz=1280,device=0,classes=[0],verbose=False,
                            conf=.115,save=False)
        crops=model.predict([f[40:480,200:1080] for f in frames],imgsz=1152,device=0,
                            classes=[0],verbose=False,conf=.15,save=False)
        for j,(im,p,z) in enumerate(zip(frames,preds,crops,strict=True),start):
            if not wide[j]:
                continue
            items=[]
            if p.keypoints is not None:
                items.extend(p.keypoints.data.cpu().numpy())
            if z.keypoints is not None:
                items.extend(z.keypoints.data.cpu().numpy()+np.float32([200,40,0]))
            undo=cv2.invertAffineTransform(pan[j])
            best=np.zeros((2,2))
            visible=np.zeros(2)
            for kp in items:
                if kp[[5,6,11,12],2].mean()<.42:
                    continue
                xy=kp*np.float32([640/im.shape[1],360/im.shape[0],1])
                xy[:,:2]=xy[:,:2]@undo[:,:2].T+undo[:,2]
                lateral,depth=unproject(camera,xy[11:13,:2].mean(0),.94)
                if abs(lateral)>3.92 or abs(depth)>9.:
                    continue
                side=int(depth>0.)
                if not admissible(xy,side):
                    continue
                red=shirt_fraction(im,kp,'red+pink')
                yellow=shirt_fraction(im,kp,'yellow')
                black=shirt_fraction(im,kp,'black')
                conf=kp[5:,2].mean()+.38*kp[15:17,2].mean()
                if conf>visible[side]:
                    colours[j,side]=red-yellow
                    visible[side]=conf
                for team,strength in enumerate([red,yellow+.33*black]):
                    if team==1 and red>.22:
                        continue
                    if strength>.11 and conf+.58*strength>best[team,side]:
                        tracks[j,team,side]=xy
                        best[team,side]=conf+.58*strength
    which=assignment(colours)
    if which is None:
        return None,colours,None
    return np.stack([tracks[:,which,0],tracks[:,1-which,1]],axis=1),colours,which


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    import torch
    import onnxruntime as ort
    from ultralytics import YOLO
    from .video_rallies import ball
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('../athlete_data'))
    ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ids',type=int,nargs='+')
    ap.add_argument('--skip',type=int,nargs='+',default=[])
    args=ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    video=args.base/'m05_full.mp4'
    table=args.data/'source/fine_badminton/match05.csv'
    weights=args.base/'weights/tracknet3_fp32.onnx'
    body=args.data/'source/yolo11s-pose.pt'
    hashes={p.name:digest(p) for p in [video,table,weights,body]}
    if (hashes[video.name]!='b210dc39a219d5ec5bb87ef980f5bce0d3ed1ebf1234d21d5342b24273a1f913'
        or hashes[weights.name]!='c0a4248e4626cb14c90375d8304d710caff0ef039590db9e3f515908fb19c513'):
        raise ValueError('Unrecognized match or tracking model')
    groups=segments(list(csv.DictReader(table.open(encoding='utf-8-sig'))))
    cap=cv2.VideoCapture(str(video))
    if cap.get(cv2.CAP_PROP_FPS)!=25. or len(groups)!=67:
        raise ValueError('Wrong event timing')
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/'sources.json').write_text(json.dumps(hashes,indent=2))
    torch.cuda.init()
    net=YOLO(str(body))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    session=ort.InferenceSession(str(weights),sess_options=opts,providers=['CUDAExecutionProvider','CPUExecutionProvider'])
    print('providers',session.get_providers(),flush=True)
    for i in args.ids or range(len(groups)):
        if i in args.skip:
            continue
        seq=groups[i]
        start,stop=seq[0]['start']-4,seq[-1]['end']+10
        cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        frames=[]
        for _ in range(stop-start):
            ok,im=cap.read()
            if not ok:
                break
            frames.append(im)
        if len(frames)!=stop-start:
            raise ValueError('Truncated source')
        result=view(frames)
        if result is None or result[3].mean()<.56:
            print('reject camera',i,0. if result is None else result[3].mean(),flush=True)
            continue
        camera,corners,pan,wide,score=result
        kp,colours,which=pose(net,frames,camera,pan,wide)
        if which is None:
            print('reject kit',i,np.nanmedian(colours,axis=0),flush=True)
            continue
        shuttle=compensate(ball(session,frames),pan,wide)
        near,far=(['lin_dan','lee_chong_wei'][::1-2*which])
        doc=dict(fixture=5,index=i,split='train',use='motion_only',original_frame=start,
            fps=25.,frames=len(frames),near=near,far=far,events=seq,corners=corners.tolist(),
            court_fraction=float(wide.mean()),paint_score=score,kit=np.nanmedian(colours,axis=0).tolist(),
            identified=(kp[:,:,11,2]>.40).mean(0).tolist(),detected_ball=int((shuttle[:,2]>.35).sum()))
        file=args.out/f'point_{i:03d}'
        file.with_suffix('.json').write_text(json.dumps(doc,allow_nan=False,indent=2))
        np.savez_compressed(file.with_suffix('.npz'),frame=start+np.arange(len(frames)),fps=25.,
                            kp=kp,shuttle=shuttle,camera=camera,wide=wide,pan=pan,kit=colours)
        print(i,near,len(frames),np.round(doc['kit'],2),np.round(doc['identified'],2),
              round(doc['court_fraction'],3),doc['detected_ball'],flush=True)
    cap.release()


if __name__=='__main__':
    main()
