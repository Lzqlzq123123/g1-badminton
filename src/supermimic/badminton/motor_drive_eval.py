"""Uninterrupted native tests of the same learned motor action as in Warp."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch

from .mimic_motor import build
from .motor_drive import agent,Goals,effort
from .motor_reflex_eval import read_goal,restore
from . import motor_eval


@torch.no_grad()
def native(scene,goals,net,cap,scale,initial_velocity=(0.,0.),*,substeps=40):
    m,d,w=scene
    if goals.clips!=1 or substeps<1 or abs(m.opt.timestep*substeps-.02)>1.e-9:
        raise ValueError('Test one episode at a 50 Hz control rate')
    mujoco.mj_resetData(m,d)
    d.qpos[:]=goals.q[0].numpy()
    d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    d.qvel[:]=goals.v[0].numpy()
    d.qvel[:2]+=initial_velocity
    d.ctrl[w.a]=d.qpos[w.q]
    mujoco.mj_forward(m,d)
    n=goals.n
    pose=np.empty((n,36))
    velocity=np.empty((n,35))
    load=np.empty((n,2))
    ctrl=np.empty((n-1,29))
    ix=torch.arange(n)
    last=torch.zeros((1,29))
    for i in range(n):
        pose[i]=d.qpos
        velocity[i]=d.qvel
        load[i]=w.loads(d)
        fall=bool(d.qpos[2]<.34 or d.xmat[w.pelvis,8]<.25)
        if fall or i==n-1:
            break
        q=torch.from_numpy(pose[i:i+1]).float()
        v=torch.from_numpy(velocity[i:i+1]).float()
        x,b=goals.observe(q,v,ix[i:i+1],last,cap)
        raw=net.actor(x)
        ctrl[i]=effort(b,raw,goals.span,scale)[0].numpy()
        last=raw.tanh()
        if not np.isfinite(ctrl[i]).all():
            raise FloatingPointError('Non-finite control')
        d.ctrl[w.a]=ctrl[i]
        mujoco.mj_step(m,d,nstep=substeps)
        if any(warning.number for warning in d.warning):
            raise RuntimeError(f'MuJoCo warning at tick {i}')
        mujoco.mj_forward(m,d)
    return dict(q=pose[:i+1],v=velocity[:i+1],ctrl=ctrl[:i],load=load[:i+1],fall=fall,
                index=np.arange(i+1))


def evaluate(args):
    torch.set_num_threads(1)
    if len(args.ids)!=len(set(args.ids)):
        raise ValueError('Duplicate validation point')
    args.out.mkdir(exist_ok=False,parents=True)
    scene=build(args.hand,.02/args.substeps)
    if args.training_contact:
        m=scene[0]
        m.geom('near/strings').solref[:]=[.014,.95]
        m.opt.iterations=60
        m.opt.tolerance=1.e-6
    cases=[]
    for i in args.ids:
        p,x,shots,name=read_goal(args.goals,args.bank,args.hand,args.split,i)
        cases.append((i,p,motor_eval.target(x,scene),shots,name))
    scores=[]
    for model in args.models:
        t=torch.load(model,weights_only=True,map_location='cpu')
        cfg=t['config']
        if cfg['hand']!=args.hand or sha256(Path(cfg['reflex']).read_bytes()).hexdigest()!=cfg['reflex_hash']:
            raise ValueError('Mismatched policy or reflex encoder')
        net=agent(cfg)
        net.load_state_dict(t['policy'])
        net.eval()
        fixed=restore(cfg['reflex'],args.hand)
        tag=model.parent.name+'_'+model.stem
        path=args.out/tag
        path.mkdir(exist_ok=False)
        rows=[]
        for i,p,ref,shots,name in cases:
            goals=Goals(scene,[p],fixed,cfg['feed'],cfg['feedback'],'cpu')
            start=monotonic()
            act=native(scene,goals,net,cfg['cap'],cfg['scale'],args.initial_velocity,
                       substeps=args.substeps)
            duration=monotonic()-start
            act.update(motor_eval.geometry(act['q'],scene))
            result=motor_eval.score(ref,act,args.hand,shots,act['fall'])
            np.savez_compressed(path/(name+'.npz'),**act)
            rows.append(dict(clip=i,runtime_s=duration,**result))
            print(tag,i,result['falls'],result['tracked'],round(result['xy_capped_m'],3),
                  round(result['burst_match']or 0.,3),flush=True)
        score=motor_eval.combine(rows)
        scores.append(dict(model=tag,sha256=sha256(model.read_bytes()).hexdigest(),**score))
        (path/'metrics.json').write_text(json.dumps(dict(score=score,points=rows),indent=2,allow_nan=False))
        print(tag,'combined',json.dumps(score),flush=True)
    settings=json.loads(json.dumps(vars(args),default=str))
    (args.out/'metrics.json').write_text(json.dumps(dict(config=settings,models=scores),indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('bank','goals','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--models',type=Path,nargs='+',required=True)
    p.add_argument('--hand',choices=('left','right'),required=True)
    p.add_argument('--split',choices=('train','validation','test'),default='validation')
    p.add_argument('--ids',type=int,nargs='+',required=True)
    p.add_argument('--initial-velocity',nargs=2,type=float,default=(0.,0.))
    p.add_argument('--substeps',type=int,default=40,choices=range(10,81),
                   help='Use 40 for 2 kHz evaluation and 14 for the training-clock diagnostic')
    p.add_argument('--training-contact',action='store_true',help='Check training contact and solver settings')
    evaluate(p.parse_args())


if __name__=='__main__':
    main()
