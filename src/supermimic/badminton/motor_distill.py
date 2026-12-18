"""Use physics-validated PD references as auxiliary examples during PPO.

A demonstration gives a joint command and a local feedback matrix. We can
therefore query the teacher in a small, physically meaningful neighbourhood
of that state. There is no teacher call or command blending at deployment.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def perturb(q,v,u,gain,delta):
    """Apply a MuJoCo tangent (free joint, 29 hinges, 35 velocities)."""
    from mjlab.utils.lab_api.math import quat_mul
    w=delta[:,3:6]
    half=.5*w.norm(dim=1,keepdim=True)
    dq=torch.cat([half.cos(),.5*w*torch.sinc(half/torch.pi)],1)
    pose=torch.cat([q[:,:3]+delta[:,:3],quat_mul(q[:,3:7],dq),q[:,7:]+delta[:,6:35]],1)
    return pose,v+delta[:,35:],u+torch.bmm(gain,delta[:,:,None]).squeeze(2)


def select(folders,clip,hand):
    """Prefer a complete solve, then the longest solved prefix of this pose."""
    candidates=[]
    digest=None
    for folder in folders:
        path=folder/clip.name
        info=path.with_suffix('.json')
        if not path.exists() or not info.exists():
            continue
        if digest is None:
            digest=hashlib.sha256(clip.read_bytes()).hexdigest()
        row=json.loads(info.read_text())
        if (row['split']!='train' or row['hand']!=hand or row['stamp']!=clip.stem or
                row['sha256']!=digest or clip.stem!=f"point_{row['clip']:03d}_{row['side']}"):
            raise ValueError(f'Teacher provenance mismatch at {info}')
        candidates.append((row['complete'],row['actual'],-row.get('xy_m',1.e8),path))
    return max(candidates)[-1] if candidates else None


def filter_ticks(q,ref,complete):
    """Both ends of a transition must be valid, including on a partial run."""
    if q.ndim!=2 or q.shape[1]!=36 or ref.shape!=q.shape:
        raise ValueError('Inconsistent teacher pose shape')
    e=np.linalg.norm(q[:,:3]-ref[:,:3],axis=1)
    aligned=abs(np.sum(q[:,3:7]*ref[:,3:7],axis=1))
    valid=(np.isfinite(q+ref).all(1)&(e<.088)&(q[:,2]>.39)&(aligned>.983))
    if not complete:
        valid[-12:]=False
    return valid[:-1]&valid[1:]


def history(z,frame,clip):
    h=torch.zeros_like(z)
    known=(clip[1:]==clip[:-1])&(frame[1:]==frame[:-1]+1)
    h[1:]=torch.where(known[:,None],z[:-1],0.)
    return h


def motor_loss(model,obs,target):
    error=model.predict(obs)-target
    return F.smooth_l1_loss(error,torch.zeros_like(error),beta=.45,reduction='none').sum(1).mean()


def load_teacher(path,offset,size):
    row=json.loads(path.with_suffix('.json').read_text())
    n=row['actual']
    if row['planned']!=size or not 2<=n<=size:
        raise ValueError('Inconsistent source length')
    with np.load(path) as f:
        q,v,ctrl,k,ref,t=[f[name] for name in ('q','v','ctrl','K','fit_q','t')]
        if (q.shape!=(n,36) or v.shape!=(n,35) or ctrl.shape!=(n-1,29) or
                k.shape!=(n-1,29,70) or t.shape!=(n,) or
                not np.allclose(t,np.arange(n)*.02) or not np.all(f['steps']==40)):
            raise ValueError(f'Expected 50 Hz commands on a 2 kHz physics scene at {path}')
        ok=filter_ticks(q,ref[:n],row['complete'])
        ok&=np.isfinite(k).all((1,2))&np.isfinite(ctrl).all(1)&np.isfinite(v[:-1]).all(1)
        ok&=(np.abs(ctrl-q[:-1,7:]).max(1)<5.5)&(np.abs(v[:-1]).max(1)<60.)
        idx=np.flatnonzero(ok)
        result=[x[idx].astype('f') for x in (q,v,ctrl,k)]
    return [*result,idx+offset,np.full_like(idx,row['clip'])],dict(
        path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        complete=row['complete'],clip=row['clip'],frames=len(idx))


class Supervision:
    @torch.no_grad()
    def __init__(self,motion,folders,scale,directory,weight=.55,jitter=1.):
        self.motion=motion
        device=motion.q.device
        self.scale=scale
        self.weight=weight
        self.jitter=jitter
        parts=[]
        manifest=[]
        for file,start,n in motion.sources:
            path=select(folders,file,motion.hand)
            if path is not None:
                data,entry=load_teacher(path,start,n)
                if entry['frames']:
                    parts.append(data)
                    manifest.append(entry)
        if not manifest:
            raise ValueError('No usable teacher matches these training examples')
        self.q,self.v,self.u,self.gain,self.frame,clip=(
            torch.as_tensor(np.concatenate(arrays),device=device) for arrays in zip(*parts,strict=True))
        self.size=len(clip)
        self.info=dict(samples=self.size,clips=len(manifest),
                       full=sum(it['complete'] for it in manifest),entries=manifest)
        (directory/'teacher_set.json').write_text(json.dumps(self.info,indent=2,ensure_ascii=False))
        # Residual history is relative to the frozen SuperMimic motor command.
        raw=[]
        for j in range(0,self.size,4096):
            i=slice(j,j+4096)
            _,base=motion.observe(self.q[i],self.v[i],self.frame[i],torch.zeros_like(self.u[i]))
            raw.append(self.target(self.u[i],base))
        self.last=history(torch.cat(raw),self.frame,clip)
        self.starts=torch.nonzero(motion.last[self.frame]-self.frame>=12).flatten()
        if not len(self.starts):
            raise ValueError('Teacher cannot provide an episode start')
        speed=self.v[:,:2].norm(dim=1)
        self.fast=torch.nonzero((speed>2.15)|(self.v[:,2].abs()>1.4)).flatten()
        self.noise=self.q.new_tensor([.013,.013,.003,.015,.015,.021]+[.014]*29+
                                     [.095,.095,.058,.09,.09,.12]+[.18]*29)
        self.valid_fraction=float((speed>2.15).float().mean())
        print('Teacher',self.size,'frames',len(manifest),'clips',len(self.fast),'fast',flush=True)

    def target(self,u,base):
        z=(u-base)/self.motion.scale
        return torch.min(torch.max(z,-self.scale),self.scale)

    def ix(self,n,s):
        return torch.randint(len(s),(n,),device=s.device)

    def starts_at(self,count):
        i=self.starts[self.ix(count,self.starts)]
        return self.frame[i],self.q[i],self.v[i],self.last[i]

    @torch.no_grad()
    def prepare(self,count=8192):
        i=self.ix(count,self.frame)
        if len(self.fast):
            n=count//3
            i[:n]=self.fast[self.ix(n,self.fast)]
        q,v,u=self.q[i],self.v[i],self.u[i]
        last=self.last[i]
        if self.jitter:
            noise=torch.randn((count,70),device=q.device)*self.noise*self.jitter
            noise*=torch.rand((count,1),device=q.device)
            q,v,u=perturb(q,v,u,self.gain[i],noise)
            last=last*(torch.rand((count,1),device=q.device)>.22)
        self.obs,base=self.motion.observe(q,v,self.frame[i],last)
        self.label=self.target(u,base)
        self.losses=[]

    def __call__(self,model):
        ix=self.ix(1024,self.obs)
        loss=motor_loss(model,self.obs[ix],self.label[ix])
        self.losses.append(loss.detach())
        return self.weight*loss

    def stats(self):
        return dict(teacher_huber=float(torch.stack(self.losses).mean()))
