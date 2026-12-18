"""Low end-court, panning and zooming broadcast shot in fixture 7, point 11.

All measurements for registration are in raw pixels. Stabilized keypoints
are exported with the 640x360 convention used by the paired G1 fitter.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REF = 19880
POINT = 11
# Net post bases and tips, singles and doubles lines, service lines.
LANDMARKS = np.array([
[-3.05,0,0,217,504],
[3.05,0,0,1101,540],
[-3.05,0,1.55,223,292],
[3.05,0,1.55,1100,286],
[2.59,6.70,0,1074,479],
[3.05,6.70,0,1124,480],
[0,1.98,0,704,501],
[2.59,1.98,0,1040,514],
[0,-1.98,0,508,549],
[2.59,-1.98,0,985,574],
[3.05,-1.98,0,1087,579],
[0,-5.94,0,27,678],
])

AXES = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])


def intrinsics(k):
    return np.array([[k,0.,640],[0.,k,360],[0.,0.,1]])


def project(cam, pts):
    h = pts @ cam[:,:3].T + cam[:,3]
    return h[...,:2] / h[...,2:3]


def calibrate():
    def camera(x):
        rot = Rotation.from_euler("zyx", x[:3]).as_matrix() @ AXES
        return intrinsics(x[3]) @ rot @ np.column_stack((np.eye(3), -x[4:7]))

    def residual(x):
        return (project(camera(x), LANDMARKS[:,:3])-LANDMARKS[:,3:]).ravel()

    sol = least_squares(residual,[.0,.41,.07,1500.,4.,-10.,2.8],
                        x_scale='jac',loss='soft_l1',f_scale=3)
    return camera(sol.x), sol.x[3], np.linalg.norm(sol.fun)/np.sqrt(len(LANDMARKS))


def trans(H, xy):
    v = xy @ H[:,:2].T + H[:,2]
    return v[...,:2] / v[...,2:3]


def homography(p, focal):
    rot = Rotation.from_rotvec(p[:3]).as_matrix()
    return intrinsics(focal*p[3]) @ rot @ np.linalg.inv(intrinsics(focal))


def register(a,b,focal):
    """Fit 3-DOF rotation and optical zoom after outlier rejection.

    The camera centre stays fixed. A free homography is locally accurate
    but easily shifts the far post when the matches are on one side.
    """
    def ray(x):
        w = np.column_stack(((x-[640.,360.])/focal, np.ones(len(x))))
        return w/np.linalg.norm(w,axis=1)[:,None]
    init,_ = Rotation.align_vectors(ray(b),ray(a))
    def loss(x):
        return (trans(homography(x,focal),a)-b).ravel()
    sol = least_squares(loss,[*init.as_rotvec(),1.],
                        loss='soft_l1',f_scale=1.,x_scale='jac')
    return homography(sol.x,focal)


def stabilize(maps, pose, ball):
    out, track = pose.copy(), ball.copy()
    for i,inv in enumerate(np.linalg.inv(maps)):
        out[i,...,:2] = trans(inv,pose[i,...,:2])/2
        track[i,:2] = trans(inv,2*ball[i,:2])/2
    return out,track


def read(video, frames):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if abs(cap.get(cv2.CAP_PROP_FPS)-25) > .01:
        raise ValueError('Expected original 25Hz frame numbers')
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[0]))
    try:
        for n in frames:
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (720,1280) or int(cap.get(1)) != n+1:
                raise ValueError(f'Unexpected frame {n}')
            yield frame
    finally:
        cap.release()


def align(video, frames, output):
    import cv2
    cam, focal, err = calibrate()
    sift = cv2.SIFT_create(nfeatures=1800,contrastThreshold=.023)
    match = cv2.BFMatcher()
    mask = np.full((720,1280),255,np.uint8)
    mask[:158,:435] = 0  # Stationary score graphic.
    def features(frame):
        kp,d = sift.detectAndCompute(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),mask)
        return np.float32([p.pt for p in kp]),d
    base,d0 = features(next(read(video,[REF])))
    maps = np.repeat(np.eye(3)[None],len(frames),axis=0)
    stats = np.full((len(frames),3),[0.,np.inf,np.inf])
    for i,frame in enumerate(read(video,frames)):
        if frames[i] == REF:
            stats[i] = (len(base),0.,0.)
            continue
        x,d = features(frame)
        if d is None or len(d)<16:
            continue
        pairs = np.array([(a.queryIdx,a.trainIdx) for a,b in match.knnMatch(d0,d,k=2)
                          if a.distance<.75*b.distance])
        if len(pairs)<20:
            continue
        a,b = base[pairs[:,0]], x[pairs[:,1]]
        H,ok = cv2.findHomography(a,b,cv2.RANSAC,3.)
        if H is None or ok.sum()<20:
            continue
        a,b = a[ok.ravel()>0],b[ok.ravel()>0]
        G = register(a,b,focal)
        rms = np.linalg.norm(trans(G,a)-b,axis=1)
        maps[i] = G
        stats[i] = (len(a),*np.percentile(rms,[50,90]))
        if i%60 == 0:
            print('registration',frames[i],stats[i].round(2))
    wide = (stats[:,0]>=20) & (stats[:,1]<5.) & (stats[:,2]<10.)
    print('camera',round(err,3),'registered',int(wide.sum()),'of',len(wide))
    np.savez_compressed(output/'alignment.npz',maps=maps,frame=frames,
                        camera=np.diag([.5,.5,1.])@cam,stats=stats,wide=wide)


def clip(data):
    from .video_motion import segments
    with (data/'source/fine_badminton/match07.csv').open(encoding='utf-8-sig') as f:
        events = segments(list(csv.DictReader(f)))[POINT]
    return events,np.arange(events[0]['start']-4,events[-1]['end']+12)


def detections(video, frames, data, weights, output, batch=4):
    """Retain all candidates before selecting kits in court coordinates."""
    from ultralytics import YOLO
    from supermimic.scripts.extract_additional_badminton_pose import shirt_fraction
    import torch

    seq = list(read(video,frames))
    model = YOLO(str(data/'source/yolo11s-pose.pt'))
    slots, poses, outfits = [], [], []
    for j in range(0,len(seq),batch):
        images = seq[j:j+batch]
        pred = model.predict(images,imgsz=1280,device=0,classes=[0],
                             conf=.12,save=False,verbose=False)
        for i,(image,res) in enumerate(zip(images,pred,strict=True)):
            if res.keypoints is None:
                continue
            for kp in res.keypoints.data.cpu().numpy():
                if kp[5:13,2].mean()<.15:
                    continue
                slots.append(j+i)
                poses.append(kp.copy())
                outfits.append([shirt_fraction(image,kp,c) for c in ('pink+red','yellow+green')])
        if j%80 == 0:
            print('candidates',j,len(poses))
    np.savez_compressed(output/'candidates.npz',frame=frames,slot=slots,kp=poses,kits=outfits)
    del model, pred
    torch.cuda.empty_cache()
    find_ball(seq,weights,frames,output)


def find_ball(seq,weights,frames,output):
    import torch  # load the matching CUDA/cuDNN libraries before ORT
    from .video_rallies import ball
    import onnxruntime as ort
    torch.cuda.init()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(weights),sess_options=opts,
                 providers=[('CUDAExecutionProvider',{'gpu_mem_limit':2400*1024**2,
                              'arena_extend_strategy':'kSameAsRequested'}),'CPUExecutionProvider'])
    print('shuttle',session.get_providers())
    np.savez_compressed(output/'flight.npz',frame=frames,shuttle=ball(session,seq,batch=2))


def low_center(kp,cam,near):
    """Initialize a low view from shoe rays and the hip bearing.

    A horizontal hip ray does not constrain depth. Back-project ankle
    observations to a plane just above court level and give the nearer
    (usually weight-bearing) ankle more influence than a lifted one.
    Never fill visible keypoints with this geometric initialization.
    """
    from scipy.ndimage import median_filter
    eye = -np.linalg.solve(cam[:,:3],cam[:,3])
    def rays(p):
        h = np.concatenate([p,np.ones_like(p[...,:1])],axis=-1)
        return h @ np.linalg.inv(cam[:,:3]).T
    feet = kp[:,15:17]
    f = rays(feet[...,:2])
    y = eye[1]+(.122-eye[2])*f[...,1]/np.minimum(f[...,2],-1e-7)
    ok = (feet[...,2]>.24) & (f[...,2]<0) & np.isfinite(y)
    bounds = (-7.75,-.15) if near else (.15,7.75)
    ok &= (y>bounds[0]-1.1) & (y<bounds[1]+1.5)
    any_ok = ok.any(1)
    if not any_ok.any():
        raise ValueError('No grounded depth evidence')
    front = np.where(ok,y,np.inf).min(1)[any_ok]
    rear = np.where(ok,y,-np.inf).max(1)[any_ok]
    depth = front+np.minimum(.4,(rear-front)*.32)
    depth = np.interp(np.arange(len(kp)),np.flatnonzero(any_ok),depth)
    depth = median_filter(depth,size=7,mode='nearest').clip(*bounds)
    h = rays(kp[:,11:13,:2].mean(1))
    lateral = eye[0]+(depth-eye[1])*h[:,0]/h[:,1].clip(.01)
    return np.column_stack((lateral.clip(-3.9,3.9),depth))


def select(candidates, maps):
    idx, kp, kits = (candidates[k] for k in ('slot','kp','kits'))
    xy = np.stack([trans(inv,pts[:,:2]) for inv,pts in
                   zip(np.linalg.inv(maps)[idx],kp,strict=True)])
    hip = xy[:,11:13].mean(1)
    ankle = xy[:,15:17].mean(1)
    height = ankle[:,1]-xy[:,5:7,1].mean(1)
    confidence = kp[:,11:13,2].mean(1)
    # These gates refer to this particular broadcast shot after stabilization.
    # Umpire chair and judges wear the same colors as the foreground kit.
    gates = [(kits[:,0]>.38)&(kits[:,1]<.39)&(height>83)&(ankle[:,1]>492)&(hip[:,0]>-62),
             (kits[:,1]>.39)&(height>61)&(ankle[:,1]<519)]
    pose = np.zeros((len(maps),2,17,3),np.float32)
    for side,gate in enumerate(gates):
        rank = confidence+.62*kits[:,side]+.38*kp[:,15:17,2].mean(1)
        last = -10
        for j in range(len(maps)):
            ix = np.flatnonzero((idx==j)&gate&(confidence>.32))
            if not len(ix):
                continue
            if j-last<6:
                move = np.linalg.norm(hip[ix]-hip[prev],axis=1)/(j-last)
                if move.min()>110:
                    continue
                rank[ix] -= move/86
            prev = ix[rank[ix].argmax()]
            pose[j,side] = kp[prev]
            last = j
    return pose


def export(data, output):
    from .fine_intent import FIXTURES
    events, frames = clip(data)
    _,roster,_,spans,split,*_ = FIXTURES[7]
    if split!='train':
        raise ValueError('Not in the training partition')
    far = next(who for a,b,who in spans if a<=events[0]['row']<b)
    near = next(who for who in roster if who!=far)
    align, raw, flight = [np.load(output/f'{name}.npz') for name in
                          ('alignment','candidates','flight')]
    if any(not np.array_equal(f['frame'],frames) for f in (align,raw,flight)):
        raise ValueError('Mismatched source clocks')
    accepted, maps = align['wide'],align['maps']
    kp, shuttle = stabilize(maps,select(raw,maps),flight['shuttle'])
    kp[~accepted,:,:,2] = 0
    shuttle[~accepted,2:] = 0
    # Keep the original heatmap peaks for auditing. A moving scoreboard
    # border and lighting can trigger TrackNet. Peak scores are not labels.
    meta = dict(index=POINT,fixture=7,original_frame=int(frames[0]),fps=25.,
                frames=len(frames),split=split,near=near,far=far,
                wide_fraction=float(accepted.mean()),stabilized_to=REF,
                identified=(kp[:,:,11,2]>.4).mean(0).tolist(),
                heat_peaks_above_035=int((shuttle[:,2]>.35).sum()),events=events,
                median_inlier_px=float(np.median(align['stats'][accepted,1])))
    print({k:v for k,v in meta.items() if k!='events'})
    name = output/f'point_{POINT:03}'
    name.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    np.savez_compressed(name.with_suffix('.npz'),kp=kp, camera=align['camera'],
                        wide=accepted, frame=frames,fps=25.,shuttle=shuttle)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('../athlete_data'))
    p.add_argument('--phase',choices=('align','detect','export','all'),default='all')
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.phase != 'export':
        import cv2
        cv2.setNumThreads(1)
    video = args.base/'m07_full.mp4'
    _,frames = clip(args.data)
    if args.phase in ('align','all'):
        align(video,frames,args.out)
    if args.phase in ('detect','all'):
        detections(video,frames,args.data,args.base/'weights/tracknet3_fp32.onnx',args.out)
    if args.phase in ('export','all'):
        export(args.data,args.out)


if __name__=='__main__':
    main()
