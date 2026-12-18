"""Evaluate goal-conditioned motor control in native MuJoCo with no resets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch

from .motor_plan import check_plan,drive_seed,split_side
from .motor_reflex import attitude,context,decode_gains,limits,plan_features,Reflex
from . import motor_eval


def restore(file,hand):
    pack=torch.load(file,weights_only=True,map_location='cpu')
    cfg=pack['config']
    if cfg['hand']!=hand:
        raise ValueError('Policy hand mismatch')
    net=Reflex(cfg['inputs'],cfg['width'],cfg['depth'])
    net.load_state_dict(pack['policy'])
    return net.eval()


@torch.no_grad()
def commands(scene,p,net,feedback=1.,feed=1.):
    m,_,w=scene
    seed=drive_seed(p,m,w)
    feat=context(plan_features(p,m.actuator_forcerange[w.a,1]))
    bias,g=net(torch.from_numpy(feat))
    span=limits(m,w)
    rot=attitude(p['q'][:-1]).as_matrix()
    gain=decode_gains(g.numpy(),rot,span)
    return seed+span*feed*bias.numpy().clip(-.5,.5),feedback*gain


def rollout(scene,p,u,k,cap=.65,initial_velocity=(0.,0.)):
    """Only the initial q,v come from the goal. Observe live errors at 50 Hz."""
    m,d,w=scene
    n=len(p['q'])
    check_plan(p,n)
    if u.shape!=(n-1,29) or k.shape!=(n-1,29,70) or not np.isfinite(k).all() or not np.isfinite(u).all():
        raise ValueError('Invalid feed-forward command or gain shape')
    if not 0.<cap<=2. or abs(m.opt.timestep-.0005)>1.e-9:
        raise ValueError('Check motor range and integration period')
    limit=limits(m,w)*cap
    mujoco.mj_resetData(m,d)
    d.qpos[:]=p['q'][0]
    d.qvel[:]=p['v'][0]
    d.qvel[:2]+=initial_velocity
    d.ctrl[w.a]=d.qpos[w.q]
    mujoco.mj_forward(m,d)
    pose=np.empty_like(p['q'])
    rate=np.empty_like(p['v'])
    load=np.empty((n,2))
    ctrl=np.empty_like(u)
    dx=np.empty(70)
    for i in range(n):
        pose[i]=d.qpos
        rate[i]=d.qvel
        load[i]=w.loads(d)
        fall=bool(d.qpos[2]<.34 or d.xmat[w.pelvis,8]<.25)
        if fall or i==n-1:
            break
        mujoco.mj_differentiatePos(m,dx[:35],1.,p['q'][i],d.qpos)
        dx[35:]=d.qvel-p['v'][i]
        ctrl[i]=u[i]+np.clip(k[i]@dx,-limit,limit)
        d.ctrl[w.a]=ctrl[i]
        mujoco.mj_step(m,d,nstep=40)
        if any(warning.number for warning in d.warning):
            raise RuntimeError(f'MuJoCo warning at tick {i}')
        mujoco.mj_forward(m,d)
    return dict(q=pose[:i+1],v=rate[:i+1],ctrl=ctrl[:i],load=load[:i+1],fall=fall,
                index=np.arange(i+1))


def read_goal(folder,bank,hand,part,i):
    stem=f'point_{i:03d}'
    info=json.loads((bank/(stem+'.json')).read_text())
    side=split_side(info,part,hand)
    name=stem+'_'+side
    raw=bank/(name+'.npz')
    record=json.loads((folder/(name+'.json')).read_text())
    if (info['index']!=i or record['clip']!=i or record['hand']!=hand or record['split']!=part
            or record['side']!=side or sha256(raw.read_bytes()).hexdigest()!=record['sha256']):
        raise ValueError('Reference provenance mismatch')
    with np.load(raw) as f:
        x=f['x']
    with np.load(folder/(name+'.npz')) as f:
        p=dict(f)
    check_plan(p,len(x))
    location='Lower Half' if side=='near' else 'Upper Half'
    shots=[round(50*(e['start']-info['original_frame'])/info['fps']) for e in info['events']
           if e['location']==location]
    return p,x,[j for j in shots if 0<=j<len(x)],name


def run(args):
    from .mimic_motor import build
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False,parents=True)
    if len(args.ids)!=len(set(args.ids)):
        raise ValueError('Duplicate validation point')
    net=restore(args.model,args.hand)
    scene=build(args.hand)
    rows=[]
    for i in args.ids:
        p,x,shots,name=read_goal(args.goals,args.bank,args.hand,args.split,i)
        ref=motor_eval.target(x,scene)
        t=monotonic()
        u,k=commands(scene,p,net,args.feedback,args.feed)
        act=rollout(scene,p,u,k,args.cap,args.initial_velocity)
        duration=monotonic()-t
        act.update(motor_eval.geometry(act['q'],scene))
        result=motor_eval.score(ref,act,args.hand,shots,act['fall'])
        np.savez_compressed(args.out/(name+'.npz'),**act)
        row=dict(clip=i,runtime_s=duration,**result)
        rows.append(row)
        print(i,result['falls'],result['tracked'],round(result['xy_capped_m'],3),
              round(result['burst_match']or 0.,3),flush=True)
    score=motor_eval.combine(rows)
    cfg=json.loads(json.dumps(vars(args),default=str))
    cfg['sha256']=sha256(args.model.read_bytes()).hexdigest()
    (args.out/'metrics.json').write_text(json.dumps(dict(config=cfg,score=score,points=rows),
                                            indent=2,allow_nan=False))
    print('combined',json.dumps(score),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('model','bank','goals','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--hand',choices=('left','right'),required=True)
    p.add_argument('--split',choices=('train','validation','test'),default='validation')
    p.add_argument('--ids',type=int,nargs='+',required=True)
    p.add_argument('--feed',type=float,default=1.)
    p.add_argument('--feedback',type=float,default=1.)
    p.add_argument('--cap',type=float,default=.65)
    p.add_argument('--initial-velocity',nargs=2,type=float,default=(0.,0.))
    run(p.parse_args())


if __name__=='__main__':
    main()
