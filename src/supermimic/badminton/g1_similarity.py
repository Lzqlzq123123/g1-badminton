"""Measure the deviation of a two-G1 trial from the original tracked rally.

Times are never shifted, warped or aligned after the trial. Video errors are
reported in the 640 by 360 detector coordinates. Pose projection uses the
same fixed human / G1 proportions as the reference reconstruction and no
per-frame image registration. A single camera does not provide metric truth.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summary(values):
    a=np.asarray(values,dtype=float)
    if not a.size:
        return dict(n=0)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite measurement')
    return dict(n=int(a.size),mean=float(a.mean()),median=float(np.median(a)),
                p90=float(np.quantile(a,.90)),max=float(a.max()))


def sample(t,x,frames):
    if len(t)!=len(x) or not np.all(np.diff(t)>0.) or len(t)<2:
        raise ValueError('Bad sampling grid')
    if len(frames) and (frames.min()<t[0]-1.e-8 or frames.max()>t[-1]+1.e-8):
        raise ValueError('Extrapolation is not allowed')
    a=np.asarray(x).reshape(len(x),-1)
    y=np.stack([np.interp(frames,t,col) for col in a.T],axis=1)
    return y.reshape((len(frames),)+x.shape[1:])


def camera_shots(track,fps):
    """First fit of the unscaled 3D shuttle points before G1 adaptation."""
    return [dict(point=p.tolist(),time=float(f/fps),side=int(j)) for p,f,j in
            zip(track['xyz'],track['frame'],track['sides'],strict=True)]


def shot_agreement(reference,observed):
    if len(observed)>len(reference):
        raise ValueError('Unexpected extra contact')
    seconds=[]
    error=[]
    for a,b in zip(reference,observed):
        if b['side']!=a['side']:
            raise ValueError('Shot order differs')
        seconds.append(abs(a['time']-b['time']))
        error.append(np.linalg.norm(np.subtract(b['point'],a['point'])))
    return dict(reference=len(reference),observed=len(observed),missing=len(reference)-len(observed),
                errors_m=summary(error),errors_ms=summary(1000.*np.asarray(seconds)))


def position_agreement(t,x,frames,y):
    """Horizontal displacement and half-second vector deviations in metres."""
    mask=(frames>=t[0])&(frames<=t[-1])
    ref=y[mask,:2]
    measured=sample(t,x[:,:2],frames[mask])
    delta=measured-ref
    h=frames[mask]
    gap=np.empty(0)
    if len(h)>1:
        ts=h[h+.5<=h[-1]]
        gap=np.linalg.norm(sample(h,delta,ts+.5)-delta[:len(ts)],axis=1)
    return dict(samples=len(measured),horizontal_m=summary(np.linalg.norm(delta,axis=1)),
                xy_per_half_second_m=summary(gap))


def pixel_agreement(projected,targets,wide,confidence=.50):
    if projected.shape!=targets.shape[:-1]+(2,) or projected.shape[1]!=12:
        raise ValueError('Expected COCO shoulder through ankle landmarks')
    visible=wide[:,None] & (targets[:,:,2]>=confidence)
    error=np.linalg.norm(projected-targets[:,:,:2],axis=-1)
    def group(s):
        return summary(error[:,s][visible[:,s]])
    parts=['shoulders','elbows','wrists','hips','knees','ankles']
    table={p:group(slice(2*i,2*i+2)) for i,p in enumerate(parts)}
    table.update(all=group(slice(None)),threshold=confidence,
                 available=int(len(projected)*12),used_frames=int(visible.any(1).sum()))
    return table


def limb_agreement(projected,targets,wide,confidence=.50):
    """Unregistered limb vectors, stance span and projected knee flexion.

    Report paired quantiles only where all relevant endpoints were seen in
    a wide shot. These are image measurements, never anatomical joint angles.
    """
    if (projected.shape!=(len(wide),12,2) or targets.shape!=(len(wide),12,3)
            or np.shape(wide)!=(len(projected),) or not 0.<confidence<=1.):
        raise ValueError('Expected aligned COCO landmarks and camera visibility')
    seen=np.asarray(wide,bool)[:,None] & (targets[:,:,2]>=confidence)
    obs=targets[:,:,:2]

    def paired(x,y):
        if not len(x):
            return dict(n=0)
        return dict(n=int(x.size),observed_p95=float(np.percentile(x,95)),
                    robot_p95=float(np.percentile(y,95)),
                    mean_abs_error=float(np.abs(x-y).mean()))

    def segment(a,b):
        visible=seen[:,a]&seen[:,b]
        def delta(x):
            return (x[:,b]-x[:,a])[visible]
        v,u=delta(obs),delta(projected)
        length=paired(np.linalg.norm(v,axis=-1),np.linalg.norm(u,axis=-1))
        if length['n']:
            length['vector_px']=summary(np.linalg.norm(v-u,axis=-1))
        return length

    def knee(side):
        i=np.array([6,8,10])+side
        visible=seen[:,i].all(1)
        def bones(x):
            return np.diff(x[visible][:,i],axis=1)
        ref,act=bones(obs),bones(projected)
        # End-on views have an ill-defined angle in the detector plane.
        valid=(np.linalg.norm(ref,axis=2)>1.e-6).all(1)&(np.linalg.norm(act,axis=2)>1.e-6).all(1)
        def degrees(x):
            a,b=x[valid,0],x[valid,1]
            return np.degrees(np.arctan2(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]),(a*b).sum(1)))
        return paired(degrees(ref),degrees(act))

    return dict(arms=segment([0,1,2,3],[2,3,4,5]),legs=segment([6,7,8,9],[8,9,10,11]),
                stance=segment(10,11),reach_left=segment(0,4),reach_right=segment(1,5),
                trunk=segment([0,1],[6,7]),bend_left_deg=knee(0),bend_right_deg=knee(1))


def limb_pixels(rig,x,cam):
    from .video_fit import mapped
    r=rig.t(x)
    scaled=rig.human(*rig.fk(r))
    return mapped(rig.t(cam),scaled[:,1:]).numpy()


def masks(source):
    """Separate observed video, reconstructed body coverage and solver lead-in."""
    shape=(len(source['frame']),)
    image=np.asarray(source.get('image_observed',np.ones(shape,bool)),bool)
    body=np.asarray(source.get('body_observed',image),bool)
    if image.shape!=shape or body.shape!=shape or np.any(body & ~image) or not np.any(body):
        raise ValueError('Invalid image or body coverage')
    return image,body


def evaluate(trial,observations,flight,original,body,reference,name):
    from .video_flight import court_pixel
    from .mimic_motor import build
    from .video_fit import Rig
    source=np.load(observations/(name+'.npz'))
    motion=np.load(trial/'pair.npz')
    guide=np.load(original/'pair.npz')
    tracks=np.load(flight/(name+'.npz'))
    info=json.loads((trial/'metrics.json').read_text())
    base=json.loads((original/'metrics.json').read_text())
    t=motion['t']
    fps=float(source['fps'])
    stamps=(source['frame']-source['frame'][0])/fps
    image,body_mask=masks(source)
    use=(stamps>=t[0])&(stamps<=t[-1])&image
    fitted=use&body_mask
    camera=source['camera']
    m,_,w=build('right')
    rig=Rig(m,w)
    # The visual fit uses the 29 original link indices, not the attached
    # racket. Both arms of the bare G1 share one forward kinematics rig.
    unscaled=camera_shots(tracks,fps)
    metrics=dict(duration_s=float(t[-1]),reference_s=float(guide['t'][-1]),
                 comparison_frames=int(use.sum()),video_frames=int(image.sum()),
                 body_frames=int(fitted.sum()),unobserved_frames=int((~image).sum()),
                 resolution=[640,360],fps=fps,robots=[],
                 strokes=shot_agreement(unscaled,info['hits']),
                 vs_kinematic=shot_agreement(base['hits'],info['hits']))
    for j,side in enumerate(('near','far')):
        seed=np.load(body/(name+'_'+side+'.npz'))['x']
        x=motion['x'][:,j]
        obs=source['kp'][use,j,5:]
        predicted=limb_pixels(rig,x,camera)
        measured=sample(t,predicted,stamps[use])
        pixels=pixel_agreement(measured,obs,source['wide'][use])
        shape=limb_agreement(measured,obs,source['wide'][use])
        prior=pixel_agreement(limb_pixels(rig,seed[fitted],camera),
                              source['kp'][fitted,j,5:],source['wide'][fitted])
        ref=np.load(reference/(side+'.npz'))
        path=position_agreement(t,x,stamps[fitted],seed[fitted])
        plan=position_agreement(t,x,ref['t'],ref['x'])
        metrics['robots'].append(dict(side=side,video_fit=path,kinematic_guide=plan,
            projected_px=pixels,pose_fit_px=prior,projected_limbs=shape))
    idx=tracks['measurement_frame'].astype(int)
    idx=idx[use[idx]]
    y=source['shuttle'][idx,:2]
    fallback=stamps[idx]<=guide['t'][-1]
    def error(record,sel):
        xyz=sample(record['t'],record['ball'][:,:3],stamps[idx[sel]])
        im=court_pixel(camera,xyz)
        return np.linalg.norm(im-y[sel],axis=1)
    miss=error(motion,slice(None))
    metrics['shuttle_px']=summary(miss)
    metrics['prior_shuttle_px']=summary(error(guide,fallback))
    metrics['track_fit_px']=summary(np.linalg.norm(tracks['error'],axis=1))
    # The original kinematic guide also contains G1-specific modifications.
    # Use only its category label. Score against the unscaled camera fit.
    rows=[]
    for i,(a,b) in enumerate(zip(unscaled,info['hits'])):
        mask=stamps[idx]>=b['time']
        if i+1<len(info['hits']):
            mask &= stamps[idx]<info['hits'][i+1]['time']
        row=dict(number=i+1,side=('near','far')[b['side']],
                 reference_label=base['hits'][i].get('category',''),
                 time_s=b['time'],delta_ms=1000.*(b['time']-a['time']),
                 point_error_m=float(np.linalg.norm(np.subtract(a['point'],b['point']))),
                 outgoing_mps=float(np.linalg.norm(b['outgoing'])),offset=b.get('offset'),
                 observed_frames=int(mask.sum()),
                 median_shuttle_error_px=float(np.median(miss[mask])) if mask.any() else None)
        for k,axis in enumerate('xyz'):
            row['reference_'+axis]=a['point'][k]
            row[axis]=b['point'][k]
        rows.append(row)
    return metrics,rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('trial','observations','flight','original','body','reference','out'):
        ap.add_argument('--'+key,required=True,type=Path)
    ap.add_argument('--name',default='point_071')
    args=ap.parse_args()
    results,rows=evaluate(args.trial,args.observations,args.flight,args.original,
                          args.body,args.reference,args.name)
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    if rows:
        with (args.out/'contacts.csv').open('w',encoding='utf-8-sig',newline='') as file:
            w=csv.DictWriter(file,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print('shuttle px',results['shuttle_px'])
    print('contacts',results['strokes'])
    for item in results['robots']:
        print(item['side'],item['video_fit']['horizontal_m'],item['projected_px']['all'])


if __name__=='__main__':
    main()
