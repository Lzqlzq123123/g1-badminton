"""Fit a G1 reference to calibrated, time-stamped 2-D sports keypoints.

Fit outputs are kinematic demonstrations. All support, motion and stroke
claims about a controller are made on independent MuJoCo actuator rollouts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.spatial.transform import Rotation
import torch

from .video_motion import unproject, unique_track


def usable(kp,wide):
    hip=kp[:,11:13,:2].mean(1)
    ok=(kp[:,11:13,2].mean(1)>.32)&wide
    if ok.any():
        cleaned=np.stack([np.interp(np.arange(len(kp)),np.flatnonzero(ok),v[ok]) for v in hip.T],1)
        ok&=np.linalg.norm(cleaned-median_filter(cleaned,(5,1)),axis=1)<22
    return ok


def matrix(rpy):
    x,y,z=rpy.cos().unbind(-1)
    a,b,c=rpy.sin().unbind(-1)
    return torch.stack((y*z,z*b*a-c*x,z*b*x+c*a,y*c,c*b*a+z*x,c*b*x-z*a,
                        -b,y*a,y*x),-1).reshape(-1,3,3)


class Rig:
    """Differentiable serial chains built from the unmodified G1 MJCF."""
    def __init__(self,m,w,device='cpu'):
        def t(x):
            return torch.tensor(x,device=device,dtype=torch.float32)
        self.device=device
        self.t=t
        ids=m.jnt_bodyid[1:30]
        assert np.array_equal(ids,np.arange(2,31)) and not np.any(m.jnt_pos[1:30])
        self.t0=t(m.body_pos[ids])
        self.r0=t(Rotation.from_quat(m.body_quat[ids],scalar_first=True).as_matrix())
        axes=t(m.jnt_axis[1:30])
        a,b,c=axes.unbind(-1)
        o=torch.zeros_like(a)
        self.skew=torch.stack([o,-c,b,c,o,-a,-b,a,o],1).view(-1,3,3)
        self.sq=self.skew@self.skew
        self.eye=t(np.eye(3))
        self.idx=[]
        par=np.r_[0,m.body_parentid[ids]-1]
        while par.max()>0:
            self.idx.append(torch.tensor(par,dtype=torch.long,device=device))
            par=par[par]
        self.bounds=t(m.jnt_range[1:30])
        self.ankles=torch.tensor([6,12],device=device)
        self.waist=15
        feet=w.foot_capsules
        self.sole=t(m.geom_pos[feet])
        self.radius=t(m.geom_size[feet,0])
        self.axes=t(Rotation.from_quat(m.geom_quat[feet].reshape(-1,4),
            scalar_first=True).as_matrix()[:,:,2].reshape(*feet.shape,3)*m.geom_size[feet,1,None])
        self.coco_ids=torch.tensor([17,24,19,26,22,29,2,8,4,10,6,12],device=device)
        self.nose=t([.074,0.,.424])
        self.spot=t([.075,0.,.525])

    def fk(self,x):
        angles=x[:,6:,None,None]
        r=self.r0@(self.eye+angles.sin()*self.skew+(1.-angles.cos())*self.sq)
        r=torch.cat([self.eye.expand(len(x),1,3,3),r],1)
        xyz=torch.cat((torch.zeros_like(x[:,None,:3]),self.t0.expand(len(x),-1,-1)),1)
        for ids in self.idx:
            parent=r.index_select(1,ids)
            xyz=xyz.index_select(1,ids)+(parent@xyz.unsqueeze(-1)).squeeze(-1)
            r=parent@r
        root=matrix(x[:,3:6])
        return xyz@root.transpose(-1,-2)+x[:,None,:3],root[:,None]@r

    def clearance(self,xyz,rot):
        base=xyz.index_select(1,self.ankles)
        z=rot.index_select(1,self.ankles)[:,:,2,None,:]
        dz=(self.sole*z).sum(-1)-self.radius-(self.axes*z).sum(-1).abs()
        return base[:,:,2]+dz.min(-1).values

    def human(self,xyz,rot):
        # Approximate limb proportions only in camera space. The G1 uses
        # the original kinematic lengths both in fitting and in physics.
        s,e,w,h,k,a=xyz.index_select(1,self.coco_ids).split(2,dim=1)
        height=1.255
        scaled_s=s*height
        scaled_e=scaled_s+(e-s)*1.57
        scaled_w=scaled_e+(w-e)*1.40
        face=xyz[:,self.waist]+(rot[:,self.waist]@self.nose)
        scaled=torch.cat([height*face[:,None],scaled_s,scaled_e,scaled_w,
                          h*height,k*height,a*height],1)
        return scaled-(height-1)*torch.cat([xyz[:,:1,:2],torch.zeros_like(xyz[:,:1,2:])],2)

    def target(self,xyz,rot,left):
        idx=22 if left else 29
        # Racket frame +X is wrist +Z. The string normal is wrist -X.
        return xyz[:,idx]+(rot[:,idx]@self.spot),-rot[:,idx,:,0]

def mapped(p,points):
    xyz=torch.stack([-points[...,1],points[...,0],points[...,2]],-1)
    uv=xyz@p[:,:3].T+p[:,3]
    return uv[...,:2]/uv[...,2:]


def initialize(kp,cam,near,marks,ids,left):
    """Estimate body orientation, steps and arm reach without moving the world origin."""
    from scipy.interpolate import PchipInterpolator
    n=len(kp)
    def smooth(x,w):
        return gaussian_filter1d(x,w,axis=0,mode='nearest')
    hip=kp[:,11:13,:2].mean(1)
    feet=kp[:,15:17,:2].mean(1)
    eye=-np.linalg.solve(cam[:,:3],cam[:,3])
    low=abs(eye[2]-.91)<.42
    if low:
        from .g1_sweep import low_center
        center=smooth(low_center(kp,cam,near),1.7)
    else:
        guess=unproject(cam,hip,.91)
        stance=unproject(cam,feet,.122)
        center=smooth(.64*guess+.36*stance,1.7)
    sign=1. if near else -1.
    yaw=0. if near else np.pi
    x=np.zeros((n,35))
    x[:,0]=center[:,1]
    x[:,1]=-center[:,0]
    x[:,2]=.735
    x[:,4]=.09
    if low:
        # At hip height, crouching can bring a shoulder to the horizon.
        # Start facing up/down court and let the fit resolve the twist.
        angle=np.zeros(n)
    else:
        shoulders=unproject(cam,kp[:,5:7,:2],1.36)
        span=(shoulders[:,0]-shoulders[:,1])*sign
        angle=np.arctan2(-span[:,1],np.maximum(.13,-span[:,0]))
    x[:,5]=yaw+smooth(angle,2.)*.52
    for leg in (0,1):
        x[:,6+6*leg:12+6*leg]=[-.45,.12*(1-2*leg),0.,.78,-.36,0.]
        hand=21+7*leg
        x[:,hand:hand+7]=[.03,.26*(1-2*leg),0.,.42,0.,0.,0.]
        elbow=kp[:,7+leg]
        sh=kp[:,5+leg]
        wrist=kp[:,9+leg]
        lifting=np.clip((sh[:,1]-wrist[:,1]+4.)/24.,0.,1.)
        x[:,hand]-=1.68*smooth(lifting,.95)
        x[:,hand+1]+=(1-2*leg)*.4*smooth(lifting,.9)
        x[:,hand+3]+=smooth((elbow[:,1]-sh[:,1])/24.,1.)*.40
    airborne=np.zeros(n)
    arm_drive=np.zeros(n)
    for e in marks:
        if (e['location']=='Lower Half')!=near:
            continue
        dt=(ids-e['start'])/25.
        if e['label']=='Jump Smash' or e.get('aerial',False):
            envelope=(dt>-.48)&(dt<.32)
            airborne=np.maximum(airborne,np.clip((.4-np.abs(dt+.08))*12,0,1))
            mask=(np.abs(dt+.08)<1.3)&~envelope
            if mask.sum()>3:
                base=PchipInterpolator(dt[mask],x[mask,:2],axis=0,extrapolate=True)
                x[envelope,:2]=base(dt[envelope])
        if any(t in e['label'] for t in ['Smash','Clear']) and 'Return' not in e['label']:
            arm_drive=np.maximum(arm_drive,np.exp(-((dt+.01)/.135)**2))
    hand=21 if left else 28
    x[:,hand]=np.minimum(x[:,hand],.1-2.25*arm_drive)
    return x,airborne,arm_drive


def fit(r,kp,cam,wide,ids,near,left,marks,n_iter=330):
    """Joint robust reprojection, stance and temporal fit at the video rate."""
    n=len(ids)
    ok=usable(kp,wide)
    if ok.mean()<.55:
        raise ValueError(f'Too few detections: {ok.mean()}')
    arr=kp.copy()
    arr[~ok,:,2]=0.
    arr=unique_track(ids,arr)
    x0,air,drive=initialize(arr,cam,near,marks,ids,left)
    pick=[0,*range(5,17)]
    target=r.t(arr[:,pick,:2])
    confidence=r.t(arr[:,pick,2])**2*r.t(ok)[:,None]
    confidence=confidence*r.t([.3,.9,.9,.88,.88,1.25,1.25,1.,1.,1.1,1.1,1.65,1.65])
    p=r.t(cam)
    x0=r.t(x0)
    air=r.t(air)
    drive=r.t(drive)
    hand=21 if left else 28
    delta=torch.nn.Parameter(torch.zeros_like(x0))
    step=r.t([.9,.6,.32,.4,.55,1.15]+[1.]*29)
    scales=r.t([.23,.25,.28,.25,.24,.21]*2+[.33,.27,.3]+[.50,.46,.55,.5,.4,.35,.4]*2)
    opt=torch.optim.Adam([delta],lr=.055)
    def bounded():
        q=x0+step*delta
        lo,hi=r.bounds.unbind(1)
        return torch.cat((q[:,:6],q[:,6:].clamp(lo+.005,hi-.005)),1)
    def losses(it):
        q=bounded()
        xyz,rot=r.fk(q)
        pixel=mapped(p,r.human(xyz,rot))
        err=(pixel-target)/4.
        robust=torch.sqrt(1.+err.square().sum(-1))-1.
        match=(confidence*robust).sum(-1).mean()
        sole=r.clearance(xyz,rot)
        lowest=sole.min(1).values
        flat=rot[:,[6,12],2,2]
        load=(-sole.detach().clamp_min(0.)/.025).exp()
        under=((-sole).relu()/.015).square().sum(1).mean()
        support=((1.-air)*(lowest.relu()/.052).square()).clamp(max=10.).mean()
        ground=under+.85*support+1.4*(load*(1.-flat)).sum(1).mean()
        foot=xyz[:,[6,12],:2]
        slide=(((foot[1:]-foot[:-1])/.045).square().sum(-1)*load[:-1]*load[1:]).mean()
        vel=q[1:]-q[:-1]
        acc=vel[1:]-vel[:-1]
        smooth=.65*(acc[:,:2]/.029).square().mean()+.3*(acc[:,2]/.022).square().mean()
        smooth+=.65*(acc[:,3:6]/.080).square().mean()+.87*(acc[:,6:]/(scales*.36)).square().mean()
        smooth+=.92*(vel[:,6:]/scales).square().mean()
        smooth+=.12*(vel[:,:2].norm(dim=1)/.165).square().mean()
        smooth+=3.*((vel[:,6:].abs()/scales)-1.15).relu().square().mean()
        prior=.15*(delta[:,6:]).square().mean()+.30*(q[:,3:5]-x0[:,3:5]).square().mean()
        prior+=.18*(q[:,5]-x0[:,5]).square().mean()+.7*((q[:,2]-.71)*(1.-air)/.145).square().mean()
        prior+=2.*(drive*(q[:,hand]+2.23).square()).mean()
        prior+=.8*(((q[:,0] if near else -q[:,0])+.54).relu()/.14).square().mean()
        prior+=.25*((q[:,:2]-x0[:,:2]).norm(dim=1)/.65).square().mean()
        # No fixed jump trajectory. Support is allowed to vanish inside
        # labelled aerial windows only if the camera evidence favours it.
        return match+smooth+ground+prior+min(1.,it/80.)*.75*slide
    for i in range(n_iter):
        if i in (int(n_iter*.52),int(n_iter*.80),int(n_iter*.93)):
            opt.param_groups[0]['lr']*=.30
        opt.zero_grad(set_to_none=True)
        loss=losses(i)
        loss.backward()
        opt.step()
        if i in (0,n_iter-1):
            print('fit',near,i,float(loss.detach()),flush=True)
    with torch.no_grad():
        q=bounded()
        xyz,rot=r.fk(q)
        pixel=mapped(p,r.human(xyz,rot))
        error=(pixel-target).norm(dim=2)
        support=r.clearance(xyz,rot)
        spot,normal=r.target(xyz,rot,left)
        def array(x):
            return x.detach().cpu().numpy()
        if not torch.isfinite(q).all():
            raise ValueError('nonfinite fit')
        return dict(x=array(q),support=array(support),contact=array(spot),normal=array(normal),
            weight=array(confidence),residual=array(error),fit_uv=array(pixel),observed=ok)


def report(d):
    q=d['x']
    feet=d['support']
    pix=d['residual'][d['weight']>.4]
    speed=np.linalg.norm(np.gradient(q[:,:2],axis=0)*25,axis=1)
    return dict(frames=len(q),usable=int(d['observed'].sum()),
                median_px=float(np.median(pix)),p90_px=float(np.quantile(pix,.9)),
                path_m=float(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()),
                p95_mps=float(np.quantile(speed,.95)),peak_mps=float(speed.max()),
                floor_min=float(feet.min()),max_both_above_m=float(feet.min(1).max()),
                min_pelvis=float(q[:,2].min()),max_pelvis=float(q[:,2].max()))


def main():
    from .mimic_motor import build
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ids',nargs='+',type=int,required=True)
    ap.add_argument('--steps',type=int,default=340)
    ap.add_argument('--device',default='cuda:0')
    cfg=ap.parse_args()
    cfg.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    m,d,w=build()
    rig=Rig(m,w,cfg.device)
    for index in cfg.ids:
        name=f'point_{index:03}'
        raw=np.load(cfg.source/(name+'.npz'))
        split=json.loads((cfg.source/(name+'.json')).read_text())
        assert split['split']=='train' and raw['fps']==25
        info={}
        for i,side in enumerate(('near','far')):
            result=fit(rig,raw['kp'][:,i],raw['camera'],raw['wide'],raw['frame'],i==0,
                       split[side]=='lin_dan',split['events'],cfg.steps)
            info[side]=report(result)
            np.savez_compressed(cfg.out/(name+'_'+side+'.npz'),**result)
            print(index,side,json.dumps(info[side]),flush=True)
        (cfg.out/(name+'.json')).write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
