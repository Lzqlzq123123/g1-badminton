"""Free-base evaluation of the learned cadence selector without branch trials."""
import argparse
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch

from .mimic_motor import MimicMotor,build
from .mimic_track import initial
from .motor_clock import Clock,compile_requests,decide,policy_state
from .motor_horizon import measurements,step
from .motor_pool import load_actor
from .motor_ppo import Motion


@torch.no_grad()
def rollout(scene,ref,actor,clock,config,stability):
    m,d,w=scene
    if abs(m.opt.timestep-.0005)>1.e-10:
        raise ValueError('Expected native 0.5 ms integration')
    command,frames=compile_requests(ref,config['options'])
    mujoco.mj_resetData(m,d)
    d.qpos[:],d.qvel[:]=initial(ref.ref,0)
    d.ctrl[w.a]=d.qpos[w.q]
    mujoco.mj_forward(m,d)
    last=torch.zeros(1,29)
    previous=torch.full((1,),-1,dtype=torch.long)
    rows=[]
    fallen=False
    for i in range(ref.n):
        pos,spot,normal=measurements(w,ref.site,d)
        arrived=fallen or i+1==ref.n
        if not arrived:
            q=torch.from_numpy(d.qpos[None]).float()
            v=torch.from_numpy(d.qvel[None]).float()
            if i%config['hold']==0:
                x=ref.observe(q,v,torch.tensor([i]),last)[0]
                logits=clock.actor(policy_state(x,previous,frames.shape[1]))
                previous=decide(logits,previous,stability)
            obs,base=command.observe(q,v,frames[i,previous],last)
            last=actor.predict(obs)
            ctrl=(base+ref.scale*last)[0].numpy().astype(float)
        else:
            ctrl=d.ctrl[w.a].copy()
        rows.append(dict(q=d.qpos.copy(),v=d.qvel.copy(),ctrl=ctrl,
                         load=w.loads(d),clearance=pos[:2],spot=spot,normal=normal,
                         choice=previous.item(),index=i))
        if arrived:
            break
        step(m,d,w,ctrl)
        fallen=bool(d.qpos[2]<.34 or 1.-2.*(d.qpos[4]**2+d.qpos[5]**2)<.25)
    data={key:np.stack([r[key] for r in rows]) for key in rows[0]}
    error=np.linalg.norm(data['q'][:,:2]-ref.q[:len(rows),:2].numpy(),axis=1)
    stat=dict(fall=fallen,planned_s=.02*(ref.n-1),seconds=.02*(len(rows)-1),
              mean_xy_m=float(error.mean()),stability=stability,
              choices=np.bincount(data['choice'],minlength=frames.shape[1]).tolist())
    return stat,data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','bank'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--models',type=Path,nargs='+',required=True)
    p.add_argument('--ids',type=int,nargs='+',required=True)
    p.add_argument('--split',choices=['validation','test','train'],default='validation')
    p.add_argument('--stability',type=float,default=0.)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    results=[]
    for path in args.models:
        record=torch.load(path,map_location='cpu',weights_only=True)
        opt=record['config']
        hand=opt['hand']
        control=torch.load(opt['model'],map_location='cpu',weights_only=True)
        cfg=control['config']
        if cfg['hand']!=hand:
            raise ValueError('Mixed motor and clock handedness')
        frozen=load_actor(control)
        actor=MimicMotor.load(cfg['base'])
        clock=Clock(opt['width'],len(opt['options']))
        clock.load_state_dict(record['policy'])
        clock.eval()
        scene=build(hand)
        for idx in args.ids:
            began=monotonic()
            name=f'point_{idx:03d}'
            meta=json.loads((args.bank/(name+'.json')).read_text())
            if meta['split']!=args.split:
                raise ValueError('Mismatched split')
            ref=Motion(scene[0],actor,args.bank,args.bank,hand,idx,align=cfg.get('align',False),
                       agility=scene[2],preview=True,jump=bool(cfg.get('spring')),
                       racket=bool(cfg.get('racket')),task_gain=cfg.get('task_gain',0.))
            stat,data=rollout(scene,ref,frozen,clock,opt,args.stability)
            stem=path.parent.name+'_'+path.stem+'_'+name+'_'+ref.side
            np.savez_compressed(args.out/(stem+'.npz'),**data)
            row=dict(model=str(path),clip=idx,side=ref.side,hand=hand,
                     elapsed_s=monotonic()-began,**stat)
            results.append(row)
            print(json.dumps(row,allow_nan=False),flush=True)
    (args.out/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
