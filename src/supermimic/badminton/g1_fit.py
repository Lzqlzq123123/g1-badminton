"""Contact-aware shooting targets and inverse-dynamics G1 motion fitting.

The inverse-dynamics solve only supplies references and feedforward estimates.
Its floating-base residuals and assumed contact loads must never be applied
as external forces in the motor test.
"""
from __future__ import annotations
import argparse
import copy
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .mimic_motor import build


@lru_cache(maxsize=8)
def native(name='g1_plan'):
    """Compile the optional numerical kernel into a versioned local cache."""
    package=Path(mujoco.__file__).resolve().parent
    lib=next(package.glob('libmujoco.so.*'))
    source=Path(__file__).with_name(name+'.cc')
    args=['g++','-std=c++17','-O3','-DNDEBUG','-DEIGEN_DONT_PARALLELIZE',
          '-march=native','-ffp-contract=fast','-fopenmp','-fPIC','-shared',
          '-I'+str(package/'include'),'-I/usr/include/eigen3',str(source),str(lib),
          '-Wl,-rpath,'+str(package)]
    digest=hashlib.sha256(str(args).encode()+source.read_bytes()).hexdigest()[:16]
    dest=Path(os.getenv('XDG_CACHE_HOME',Path.home()/'.cache'))/'supermimic'
    dest.mkdir(exist_ok=True,parents=True)
    binary=dest/f'{name}_{digest}.so'
    if not binary.exists():
        with TemporaryDirectory(dir=dest) as folder:
            tmp=Path(folder)/binary.name
            subprocess.run([*args,'-o',str(tmp)],check=True)
            os.replace(tmp,binary)
    return ct.CDLL(str(binary))


def pointer(x):
    if isinstance(x,(mujoco.MjData,mujoco.MjModel)):
        return ct.c_void_p(x._address)
    if not (x.dtype==np.float64 and x.flags.c_contiguous):
        raise TypeError('The native G1 kernels require contiguous float64 arrays')
    return ct.c_void_p(x.ctypes.data)


@dataclass
class Target:
    t: np.ndarray
    q: np.ndarray
    v: np.ndarray
    on: np.ndarray
    hits: np.ndarray
    marks: np.ndarray | None = None
    camera: np.ndarray | None = None
    visual: float = 0.
    stride: float = 0.
    drive: np.ndarray | None = None
    clearance: np.ndarray | None = None

    @classmethod
    def constant(cls,q,n):
        return cls(np.arange(n)*.01,np.tile(q,(n,1)),np.zeros((n,35)),
                   np.ones((n,2)),np.zeros((n,8)))


class Solver:
    def __init__(self,m,mot,threads=10):
        assert (m.nq,m.nv,m.nu,m.na)==(36,35,29,0)
        assert all(m.geom_bodyid[mot.foot_capsules[k,0]]==7+k*6 for k in (0,1))
        self.free=copy.copy(m)
        self.free.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        self.collision=copy.copy(m)
        self.collision.geom_margin[:]=.019
        self.collision.geom_margin[self.m_racket_geom(m)]=.068
        self.m=m
        self.mot=mot
        self.threads=threads
        self.lib=native()
        self.lib.g1_inverse.restype=None
        self.lib.g1_advance.restype=None

    @staticmethod
    def m_racket_geom(m):
        return np.array([m.geom('near/shaft').id,m.geom('near/strings').id])

    def inverse(self,q,v,a,f):
        inputs=[]
        for array,size in zip((q,v,a,f),(36,35,35,24),strict=True):
            inputs.append(np.ascontiguousarray(array,dtype=np.float64).reshape(size))
        tau=np.empty(35)
        deriv=np.empty((35,105))
        self.lib.g1_inverse(*map(pointer,[self.free,*inputs,tau,deriv]))
        return tau,deriv

    def evaluate(self,target,q,forces,stage=1.,lm=.5,improve=False,release=0.,pinned=0,fix_load=True,
                 terminal=0):
        n=len(q)
        if min(pinned,terminal)<0 or pinned+terminal>=n:
            raise ValueError('The locked boundaries leave no optimization interval')
        if n<3 or min(stage,lm)<=0. or release<0. or np.any(np.diff(target.t)<=0.):
            raise ValueError('Expected an increasing time mesh and positive penalties')
        maximum=self.m.actuator_forcerange[self.mot.a,1]
        args=[np.ascontiguousarray(a,dtype=np.float64).reshape(shape)
              for a,shape in zip((maximum,target.t,q,forces,target.q,target.v,target.on,target.hits),
                                 [(29,),(n,),(n,36),(n,24),(n,36),(n,35),(n,2),(n,8)],strict=True)]
        out=dict(cost=np.empty((n,17)),tau=np.empty((n,35)),v=np.empty((n,35)),
                 a=np.empty((n,35)),dq=np.zeros((n,35)),df=np.zeros((n,2,4,3)))
        extra=[None,None,ct.c_double(0.)]
        if target.visual:
            if (target.marks is None or target.camera is None or target.visual<0.
                or target.camera.shape!=(3,4) or target.marks.shape!=(n,12,3)
                or not np.isfinite(target.marks).all() or not np.isfinite(target.camera).all()):
                raise ValueError('Invalid camera or landmark matrix')
            camera=np.ascontiguousarray(target.camera[:,[1,0,2,3]],dtype=np.float64)
            camera[:,1]*=-1.
            marks=np.ascontiguousarray(target.marks,dtype=np.float64)
            extra=[pointer(camera),pointer(marks),ct.c_double(target.visual)]
        if not 0.<=target.stride<=6.:
            raise ValueError('Invalid horizontal stride weight')
        drive=None
        if target.drive is not None:
            drive=np.ascontiguousarray(target.drive,dtype=np.float64)
            if (drive.shape!=(n,) or not np.isfinite(drive).all() or drive.min()<0.
                    or drive.max()>8. or not np.all(args[6][drive>0.]>2.)):
                raise ValueError('Invalid drive weights or missing double support')
        clearance=None
        if target.clearance is not None:
            clearance=np.ascontiguousarray(target.clearance,dtype=np.float64)
            if (clearance.shape!=(n,2) or not np.isfinite(clearance).all()
                    or clearance.min()<0. or clearance.max()>.18
                    or np.any(args[6][clearance>0.]>.5)):
                raise ValueError('Invalid clearance or target on a loaded foot')
        code=self.lib.g1_evaluate_step(pointer(self.free),pointer(self.collision),n,self.threads,
            self.m.site('near/sweet_spot').id,*map(pointer,args),ct.c_double(stage),
            ct.c_double(lm),*map(pointer,out.values()),int(improve),ct.c_double(release),int(pinned),
            int(terminal),*extra,ct.c_double(target.stride),pointer(drive) if drive is not None else None,
            pointer(clearance) if clearance is not None else None)
        if terminal:
            out['dq'][-terminal:]=0.
        if pinned:
            out['dq'][:pinned]=0.
            # A committed prefix locks forces as well. At a new start only
            # the measured pose is known, contact forces still need fitting.
            if fix_load:
                out['df'][:pinned]=0.
        if code:
            raise ArithmeticError(f'Nonpositive normal equation at knot {code-1}')
        if not all(np.isfinite(a).all() for a in out.values()):
            raise FloatingPointError('Invalid G1 optimization state')
        return out

    def advance(self,q,f,out,step):
        trial=np.array(q,order='C',copy=True,dtype=np.float64)
        if trial.shape!=(len(out['dq']),36) or out['dq'].shape!=(len(q),35):
            raise ValueError('Update shape mismatch')
        self.lib.g1_advance(pointer(self.m),len(q),ct.c_double(step),pointer(trial),pointer(out['dq']))
        return trial,f+step*out['df']


TERMS=('pose','rate','accel','range','com','angular','torque','control','floor',
       'touch','slip','friction','pressure','self','strike','face','swing')


def grid(times,stop,dt=.01,sim=.0005):
    """Align impacts to simulator ticks while keeping short intervals well posed."""
    ends=np.rint(np.r_[0.,times,stop]/sim).astype(int)
    if np.any(np.diff(ends)<=1):
        raise ValueError('Improperly separated strike times')
    counts=np.maximum(1,np.rint(np.diff(ends)*sim/dt).astype(int))
    t=np.r_[np.concatenate([np.rint(np.linspace(a,b,c,endpoint=False))
            for a,b,c in zip(ends[:-1],ends[1:],counts,strict=True)]),ends[-1]]
    return t*sim,np.cumsum(counts)[:-1]


def support_mask(load,t):
    """Phase prior from an uninterrupted 50 Hz motor-policy rollout."""
    from scipy.ndimage import gaussian_filter1d,maximum_filter1d
    smooth=gaussian_filter1d(load.astype(float),1.2,axis=0,mode='nearest')
    support=maximum_filter1d(smooth,size=3,axis=0)>61.
    ix=np.clip(np.rint(t*50.).astype(int),0,len(load)-1)
    return support[ix].astype(float)


def guard(t,x,times,left,strength=1.):
    """Initialize relaxed intervals with a bent elbow outside the hip.

    This affects only the starting guess of the shooting solver. The final
    reference objective, joint limits and impact conditions remain unchanged.
    """
    dist=np.abs(t[:,None]-times[None,:]).min(1,initial=2.)
    s=1. if left else -1.
    ready=np.array([-.56,.54*s,-.10*s,.57,-.25*s,.17,-.06*s])
    u=((dist-.042)/.285).clip(0.,1.)
    w=(.5-.5*np.cos(np.pi*u))[:,None]
    j=21 if left else 28
    result=x.copy()
    result[:,j:j+7]+=strength*w*(ready-x[:,j:j+7])
    result[:,j+1]+=.42*s*strength*(w[:,0]*(1.-w[:,0]))*4.
    return result


def balance_arm(x,left,strength):
    """Seed the free hand clear of the legs during a low lunge."""
    j=28 if left else 21
    s=-1. if left else 1.
    y=x.copy()
    ready=np.array([-.32,.82*s,-.04*s,.75,-.21*s,.07,0.])
    y[:,j:j+7]+=strength*(ready-x[:,j:j+7])
    return y


def stroke_speed(m,d,site,event,*,centered=False):
    """Estimate recoil at the nominal strings or a known contact location."""
    from .g1_rally import CORK,reaction,required_speed
    n=np.asarray(event['normal'])
    point=d.site_xpos[site] if centered else np.asarray(event['point'])-CORK*n
    _,_,response=reaction(m,d,site,n,point)
    return required_speed(np.asarray(event['incoming']),np.asarray(event['outgoing']),n,response)


def footwork_bias(x,driven,blend,heading,upper=0.,strike=0.,left=False):
    """Reuse balance and footwork without averaging through a full turn."""
    bias=np.zeros_like(x)
    delta=driven-x
    bias[:,2:5]=delta[:,2:5]*blend
    bias[:,6:18]=delta[:,6:18]*blend
    bias[:,:2]=delta[:,:2]*heading
    bias[:,5]=np.unwrap(np.arctan2(np.sin(delta[:,5]),np.cos(delta[:,5])))*heading
    bias[:,18:]=upper*delta[:,18:]
    j=21 if left else 28
    bias[:,j:j+7]=strike*delta[:,j:j+7]
    return bias


def camera_targets(raw,t,side):
    """Use only pairs of adjacent measured video frames for sub-frame anchors."""
    source=(raw['frame']-raw['frame'][0])/float(raw['fps'])
    x=raw['kp'][:,side,5:].astype(float)
    w=np.where(raw['wide'][:,None] & (x[:,:,2]>=.5),x[:,:,2],0.)
    left=np.searchsorted(source,t,side='right')-1
    left=left.clip(0,len(source)-2)
    right=left+1
    a=((t-source[left])/(source[right]-source[left])).clip(0.,1.)
    vals=(1.-a[:,None,None])*x[left]+a[:,None,None]*x[right]
    visible=np.minimum(w[left],w[right])
    visible=np.where((a<1.e-6)[:,None],w[left],visible)
    visible=np.where((a>1.-1.e-6)[:,None],w[right],visible)
    visible[(t<source[0])|(t>source[-1])|((source[right]-source[left])>1.5/float(raw['fps']))]=0.
    vals[:,:,2]=visible
    return vals


def airborne_prior(t,soles):
    """Blend toward aerial support identified from both reconstructed feet."""
    low=soles.min(1)
    edges=np.diff(np.r_[False,low>.028,False].astype(int))
    weight=np.zeros(len(t))
    for a,b in zip(np.flatnonzero(edges>0),np.flatnonzero(edges<0),strict=True):
        if t[b-1]-t[a]<.105 or low[a:b].max()<.12:
            continue
        dist=np.maximum(t[a]-t,t-t[b-1])
        w=np.clip((.37-dist)/.29,0.,1.)
        weight=np.maximum(weight,w*w*(3.-2.*w))
    return weight


def recover_pose(t,x,dx,on,start,left):
    """Append a smooth double-support prior after the final observation.

    These values go to the inverse dynamics objective only. A plant never
    receives a reference root transform or a prescribed contact force.
    """
    j=int(np.searchsorted(t,start,side='right'))-1
    if j<0 or t[-1]-t[j]<.38:
        raise ValueError('Too little time for double-support recovery')
    sec=(t-t[j]).clip(min=0.)
    u=np.clip(sec/(.77*sec[-1]),0.,1.)
    w=(u**3*(10.-15.*u+6.*u**2))[:,None]
    ready=x[j].copy()
    ready[:2]+=.20*np.clip(dx[j,:2],-1.3,1.3)
    ready[2:5]=[.741,0.,.075]
    angle=np.pi if x[j,0]>0. else 0.
    ready[5]+=.85*np.arctan2(np.sin(angle-x[j,5]),np.cos(angle-x[j,5]))
    ready[6:21]=[-.41,.15,.03,.74,-.405,-.15,
                  -.41,-.15,-.03,.74,-.405,.15,0.,0.,0.]
    for side in (0,1):
        i=21+7*side
        s=1-2*side
        ready[i:i+7]=([-.63,.84*s,-.16*s,.49,-.16*s,.17,-.06*s]
                       if (side==0)==left else [-.32,.82*s,-.04*s,.75,-.21*s,.07,0.])
    extrap=x[j]+(.096*np.tanh(sec/.096))[:,None]*np.clip(dx[j],-3.,3.)
    y=x.copy()
    y[j+1:]=((1.-w)*extrap+w*ready)[j+1:]
    v=dx.copy()
    v[j+1:]=np.gradient(y,t,axis=0)[j+1:]
    # Initially unload the swing foot and then place it next to the stance foot.
    load=on.copy()
    load[j+1:]=on[j]
    stance=np.argmax(on[j])
    total=336. if on.max()>2. else 2.
    alpha=np.clip((sec-.14)/.24,0.,1.)
    load[j+1:,stance]=total*(1.-.5*alpha[j+1:])
    load[j+1:,1-stance]=.5*total*alpha[j+1:]
    return y,v,load


def contact_target(m,folder,guide,side,dt=.01,stop=None,actor=None,blend=.48,
                   recoil=False,heading=0.,upper=0.,strike=0.,video_jumps=0.,settle=0.,
                   *,centered=False):
    from scipy.interpolate import CubicHermiteSpline
    data=np.load(folder/('near.npz' if side==0 else 'far.npz'))
    end=float(data['t'][-1]) if stop is None else min(stop,float(data['t'][-1]))
    entries=[hit for hit in guide['hits'] if hit['side']==side and hit['time']<end-.005]
    times=np.array([e['time'] for e in entries])
    t,index=grid(times,end,dt,m.opt.timestep)
    if not 0.<=video_jumps<=1. or settle<0. or (0.<settle<.4):
        raise ValueError('Invalid aerial blend or recovery duration')
    # Keep the exact reference stroke pose at each impact, even after alignment.
    warp=np.interp(t,np.r_[0.,t[index],t[-1]],np.r_[0.,times,end])
    path=CubicHermiteSpline(data['t'],data['x'],data['v'])
    x,dx=path(warp),path(warp,1)
    left=guide['handedness'][side]=='left'
    on=np.column_stack([np.interp(warp,data['t'],y)>.5 for y in data['on'].T]).astype(float)
    if actor:
        from .motor_assay import render_pose
        from scipy.ndimage import gaussian_filter1d
        rollout=np.load(actor)
        if len(rollout['q'])/50.+.04<end:
            raise ValueError('Actor did not finish the guide')
        frames=gaussian_filter1d(render_pose(rollout['q']),.75,axis=0,mode='nearest')
        driven=np.stack([np.interp(t,np.arange(len(frames))*.02,c) for c in frames.T],1)
        # Keep the measured hit locations and the full video court extent.
        # The learned policy supplies support, equilibrium height and leg pose.
        bias=footwork_bias(x,driven,blend,heading,upper,strike,left)
        support=support_mask(rollout['load'],t)
        soft=gaussian_filter1d(rollout['load'],2.,axis=0,mode='nearest')
        load_target=np.stack([np.interp(t,np.arange(len(soft))*.02,c) for c in soft.T],1)
        actual=support*load_target.clip(60.,900.)
        if video_jumps:
            w=np.interp(warp,data['t'],airborne_prior(data['t'],data['support']))
            bias*=(1.-video_jumps*w[:,None])
            # A raised supporting foot cannot carry load. Keep the visible
            # contact schedule (including the loading before takeoff).
            nominal=336.*on/on.sum(1,keepdims=True).clip(min=1.)
            actual=np.where((w>.49)[:,None],nominal,actual)
        on=actual
        x=x+bias
        dx=dx+np.gradient(bias,t,axis=0)
    if settle:
        end_grid=t[-1]
        extra=grid(np.empty(0),settle,dt,m.opt.timestep)[0][1:]
        t=np.r_[t,end_grid+extra]
        x,dx,on=recover_pose(t,*(np.pad(a,((0,len(extra)),(0,0)),mode='edge')
                                for a in (x,dx,on)),end_grid,left)
    xyz=x[:,3:6]
    R=Rotation.from_euler('xyz',xyz)
    q=np.column_stack([x[:,:3],R.as_quat(scalar_first=True),x[:,6:]])
    # Choose a continuous representative of the free joint quaternion.
    signs=np.where((q[1:,3:7]*q[:-1,3:7]).sum(1)<0.,-1.,1.)
    q[1:,3:7]*=np.cumprod(signs)[:,None]
    s,c=np.sin(xyz[:,0]),np.cos(xyz[:,0])
    a,b=np.sin(xyz[:,1]),np.cos(xyz[:,1])
    roll,pitch,yaw=dx[:,3:6].T
    v=dx.copy()
    v[:,3:6]=np.column_stack([roll-a*yaw,c*pitch+s*b*yaw,-s*pitch+c*b*yaw])
    hits=np.zeros((len(q),8))
    d=mujoco.MjData(m)
    site=m.site('near/sweet_spot').id
    for j,event in zip(index,entries,strict=True):
        d.qpos[:]=q[j]
        mujoco.mj_fwdPosition(m,d)
        axis=d.site_xmat[site].reshape(3,3)[:,2]
        n=np.asarray(event['normal'])
        speed=stroke_speed(m,d,site,event,centered=centered) if recoil else n@event['face']
        hits[j]=np.r_[np.sign(axis@n),event['point'],n,speed]
    return Target(t,q,v,on,hits)


def describe(solver,target,q,out):
    at=target.hits[:,0]!=0
    c=out['cost'].mean(0)
    ratio=np.abs(out['tau'][1:-1,6:])/solver.m.actuator_forcerange[solver.mot.a,1]
    error=np.linalg.norm(out['tau'][1:-1,:3],axis=1)
    angular=np.linalg.norm(out['tau'][1:-1,3:6],axis=1)
    pos=np.linalg.norm(target.q[:,:2]-q[:,:2],axis=1)
    return dict(total=round(float(c.sum()),5),
                costs={k:round(float(z),5) for k,z in zip(TERMS,c)},
                rms_xy_m=float(np.sqrt(np.mean(pos**2))),force_p95=float(np.percentile(error,95)),
                moment_p95=float(np.percentile(angular,95)),torque_peak=float(ratio.max()),
                saturation=float(np.mean(np.max(ratio,1)>1.)),
                hit_count=int(at.sum()))


def optimize(solver,target,steps,schedule=(.08,.26,.7,1.85,5.),init=None,verbose=5,
             guard_arm=0.,free_arm=0.,release=0.,pinned=0,fix_load=True,terminal=0):
    q=target.q.copy()
    load=np.zeros((len(q),2,4,3))
    load[:,:,:,2]=(target.on/target.on.sum(1,keepdims=True).clip(min=1.))[:,:,None]*84.
    if target.on.max()>2.:
        load[:,:,:,2]=target.on[:,:,None]/4.
    if guard_arm or free_arm:
        from .motor_assay import render_pose
        left=solver.m.body('near/racket').parentid[0]==solver.m.body('near/left_wrist_yaw_link').id
        x=guard(target.t,render_pose(q),target.t[target.hits[:,0]!=0],left,guard_arm)
        x=balance_arm(x,left,free_arm)
        q[:,7:]=x[:,6:]
    if init is not None:
        q=init['q'].copy()
        load=init['load'].copy()
    t0=time.perf_counter()
    lm=.25
    history=[]
    for j in range(steps):
        level=min(j*len(schedule)//steps,len(schedule)-1)
        stage=schedule[level]
        out=solver.evaluate(target,q,load,stage,lm,True,release=release,pinned=pinned,
                            fix_load=fix_load,terminal=terminal)
        before=out['cost'].sum()
        accepted=False
        for step in (1.,.65,.375,.19,.085,.04,.015,.006,.002):
            trial,f=solver.advance(q,load,out,step)
            if pinned:
                trial[:pinned]=q[:pinned]
            if terminal:
                trial[-terminal:]=q[-terminal:]
            probe=solver.evaluate(target,trial,f,stage,lm,release=release)
            if probe['cost'].sum()<before:
                accepted=True
                q,load,out=trial,f,probe
                break
        if not accepted:
            step=0.
        lm=np.clip(lm*(.53 if step>=.65 else 1.18 if step>=.19 else 4.),.008,350.)
        row=dict(iteration=j+1,stage=stage,step=step,lm=float(lm),
                 sec=round(time.perf_counter()-t0,3),**describe(solver,target,q,out))
        history.append(row)
        if j==0 or (j+1)%verbose==0 or j+1==steps:
            print(json.dumps(row,allow_nan=False),flush=True)
    return dict(q=q,load=load,v=out['v'],a=out['a'],tau=out['tau'],cost=out['cost']),history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--initial',type=Path)
    p.add_argument('--actor',type=Path)
    p.add_argument('--video',type=Path)
    p.add_argument('--visual',type=float,default=0.)
    p.add_argument('--stride',type=float,default=0.,help='Additional weight on sprint position and velocity')
    p.add_argument('--route',type=float,default=0.,
                   help='Blend a reachable path through the video contacts into the pelvis prior')
    p.add_argument('--route-from',type=float,default=0.,
                   help='Preserve the measured pelvis prior through this time in seconds')
    p.add_argument('--route-recovery',type=float,default=0.,
                   help='Begin the return trip sooner on long changes of direction')
    p.add_argument('--fitted-route',action='store_true',
                   help='Use the initial inverse fit to anchor the turn at elevated shots')
    p.add_argument('--clearance',type=float,help='Desired peak sole clearance on longer single-support steps')
    p.add_argument('--blend',type=float,default=.48)
    p.add_argument('--heading',type=float,default=0.)
    p.add_argument('--upper',type=float,default=0.)
    p.add_argument('--strike',type=float,default=0.)
    p.add_argument('--video-jumps',type=float,default=0.)
    p.add_argument('--observed-drive',type=float,default=0.,
                   help='Double-support weight on measured elevated overheads only')
    p.add_argument('--settle',type=float,default=0.)
    p.add_argument('--guard-arm',type=float,default=0.)
    p.add_argument('--free-arm',type=float,default=0.)
    p.add_argument('--release',type=float,default=0.)
    p.add_argument('--recoil',action='store_true')
    p.add_argument('--centered',action='store_true',
                   help='Use the center of the strings to estimate inertia before reaching the target')
    p.add_argument('--side',choices=('near','far'),default='near')
    p.add_argument('--step',type=float,default=.01)
    p.add_argument('--seconds',type=float)
    p.add_argument('--iterations',type=int,default=60)
    p.add_argument('--stages',nargs='+',type=float,default=[.08,.26,.70,1.85,5.])
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--log',type=int,default=5)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    guide=json.loads((args.source/'metrics.json').read_text())
    j=int(args.side=='far')
    hand=guide['handedness'][j]
    m,_,w=build(hand)
    solver=Solver(m,w,threads=args.threads)
    target=contact_target(m,args.reference,guide,j,args.step,args.seconds,args.actor,args.blend,
                          args.recoil or args.centered,args.heading,args.upper,args.strike,args.video_jumps,
                          args.settle,centered=args.centered)
    target.stride=args.stride
    camera={}
    if args.observed_drive:
        from .g1_jump_view import jump_goals
        args.takeoffs=jump_goals(target,m,guide,args.side,args.observed_drive)
        if target.drive is not None:
            camera['drive']=target.drive
        print('measured overhead targets',args.takeoffs,flush=True)
    seed=np.load(args.initial/'plan.npz') if args.initial else None
    if args.fitted_route and (seed is None or not args.route_recovery or
            not np.array_equal(seed['t'],target.t) or
            not np.array_equal(seed['hits'][:,:4],target.hits[:,:4])):
        p.error('Fitted recovery needs --route-recovery and an --initial fit of the same shots')
    if args.route_recovery and not args.route:
        p.error('Recovery requires a nonzero --route')
    if args.route:
        from .g1_route import prepare
        target.q,target.v=prepare(target.t,target.q,target.v,target.on,target.hits,
                                  args.route,args.route_from,recovery=args.route_recovery,
                                  anchors=seed['q'][:,:2] if args.fitted_route else None)
    if args.clearance is not None:
        from .g1_steps import step_targets
        prior=dict(q=target.q,t=target.t,on=target.on)
        target.clearance=step_targets(m,w,prior,args.clearance)
        camera['clearance']=target.clearance
    if args.visual:
        if not args.video or json.loads(args.video.with_suffix('.json').read_text())['split']!='train':
            raise ValueError('Frame anchors require an available training clip')
        raw=np.load(args.video)
        target.marks=camera_targets(raw,target.t,j)
        target.camera=raw['camera']
        target.visual=args.visual
        camera.update(marks=target.marks,camera=target.camera,visual=np.asarray(target.visual))
    result,rows=optimize(solver,target,args.iterations,args.stages,seed,args.log,
                         args.guard_arm,args.free_arm,args.release)
    np.savez_compressed(args.out/'plan.npz',t=target.t,on=target.on,hits=target.hits,
                        desired=target.q,desired_v=target.v,stride=target.stride,**result,**camera)
    doc=dict(hand=hand,side=args.side,source=str(args.source),reference=str(args.reference),
             terms=TERMS,settings=vars(args),history=rows)
    (args.out/'metrics.json').write_text(json.dumps(doc,indent=2,allow_nan=False,default=str))


if __name__=='__main__':
    main()
