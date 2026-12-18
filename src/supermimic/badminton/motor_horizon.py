"""Short-horizon policy selection for known video-based motion goals.

Each candidate runs the same trained residual controller in its own full
free-base MuJoCo simulation. Only motor commands are sent to the main model.
There is no reference reset or hand-written force. This is an imitation
evaluation, not an autonomous shuttle policy.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch

from .mimic_motor import MimicMotor,build
from .mimic_track import initial
from .motor_pool import load_actor
from .motor_ppo import Motion
from .motor_turn import condition


# (smoothing time, speed feedforward, preview offset in 50 Hz frames)
REQUESTS=((0.,0.,0),(.081,0.,0),(.076,.068,0),(.111,.124,0),
          (0.,0.,3),(0.,0.,-2),(.074,0.,5),(.064,.12,-3),(.055,.1,4))


def frames(n,offset):
    if n<1 or offset.ndim!=1 or not len(offset) or offset.dtype!=torch.long:
        raise ValueError('Expected one integer preview offset per branch')
    t=torch.arange(n,device=offset.device)[:,None]+offset
    return t.clamp(0,n-1)+n*torch.arange(len(offset),device=t.device)


def pack(motion,options):
    """Construct separate preview requests without copying measured results."""
    whole=copy(motion)
    whole.extend([copy(motion) for _ in options[1:]])
    requests=[]
    for tau,lead,_ in options:
        m=copy(motion)
        if tau or lead:
            condition(m,tau,lead)
        requests.append(m)
    for name in ('q','v','markers'):
        target='command_'+name
        setattr(whole,target,torch.cat([getattr(m,target,getattr(m,name)) for m in requests]))
    whole.command_ref=copy(whole.ref)
    whole.command_ref.root_pos_w=whole.command_q[:,:3]
    whole.command_ref.root_lin_vel_w=whole.command_v[:,:3]
    return whole,frames(motion.n,torch.tensor([row[-1] for row in options]))


def clone(m,source,copies):
    mask=mujoco.mjtState.mjSTATE_INTEGRATION
    snapshot=np.empty(mujoco.mj_stateSize(m,mask))
    mujoco.mj_getState(m,source,snapshot,mask)
    for d in copies:
        mujoco.mj_setState(m,d,snapshot,mask)


def step(m,d,body,command):
    d.ctrl[body.a]=command
    mujoco.mj_step(m,d,nstep=40)
    mujoco.mj_forward(m,d)
    if any(w.number for w in d.warning):
        raise FloatingPointError('Unstable branch')


def choose(cost,failed,last,switch):
    if (cost.shape!=failed.shape or cost.ndim!=2 or not cost.size or
            not np.isfinite(cost).all() or switch<0. or not 0<=last<cost.shape[1]):
        raise ValueError('Malformed cost or candidate set')
    n=len(cost)
    first=np.where(failed,np.arange(n)[:,None],n).min(axis=0)
    valid=first==first.max()
    scores=cost.mean(axis=0)
    scores[last]-=switch
    return int(np.argmin(np.where(valid,scores,np.inf)))


def loss(q,v,feet,spot,axis,target,speed,stance,racket,face,impact):
    """Score momentary balance and timely movement in SI units."""
    norm=lambda x:np.linalg.norm(x,axis=1)
    quat=q[:,3:7]
    lean=1.-2.*(quat[:,1]**2+quat[:,2]**2)
    bad=(q[:,2]<.34)|(lean<.25)
    xy=norm(q[:,:2]-target[:2])
    depth=abs(q[:,2]-target[2])
    err=v[:,:2]-speed[:2]
    measured=norm(err)
    lag=norm(q[:,:2]-target[:2]+.145*err)
    yaw=1.-np.minimum(1.,abs(quat@target[3:7]))
    joints=np.sqrt(np.mean((q[:,7:]-target[7:])**2,axis=1))
    timing=abs(feet[:,2]-stance[2])
    smooth=np.minimum(abs(feet[:,:2]-stance[:2]),.30).mean(axis=1)
    air=np.maximum(0.,min(.155,np.min(stance[:2]))-feet[:,:2].min(axis=1))
    winding=.44*np.maximum(0.,.86-lean)**2+1.8*np.maximum(0.,.64-lean)
    contact=norm(spot-racket)
    angle=np.maximum(0.,1.-axis@face)
    return (1.43*xy+.79*lag+.16*measured+.85*depth+3.85*yaw+.22*joints+
            .22*timing+.56*smooth+.43*air+winding+
            (.15+impact*1.56)*contact+(.06+.31*impact)*angle),bad


def measurements(body,site,d):
    feet=d.geom_xpos[body.foot_capsules].mean(axis=1)
    return (np.r_[body.sole_clearance(d),np.linalg.norm(feet[0,:2]-feet[1,:2])],
            d.site_xpos[site].copy(),d.site_xmat[site].reshape(3,3)[:,2].copy())


def energy(phase):
    """Alternative bounded knee-extension timings around a planned launch."""
    a=np.asarray(phase)
    if a.ndim!=2 or a.shape[1]!=8 or not len(a):
        raise ValueError('Expected the 50 Hz jump phase')
    k=np.arange(len(a))
    pulse=a[:,0]**2
    def shift(ticks):
        return np.interp(k+ticks,k,pulse,left=0.,right=0.)
    return np.column_stack([.64*shift(3),1.21*shift(2),1.3*shift(0),
                            1.15*shift(-3),1.51*shift(-1),.89*shift(-1)])


def boost(m,d,body,gain):
    """Jacobian-transpose proposal to the PD servos, only on low feet.

    The numbers here are joint-position adjustments in radians. No force
    is applied to a link or to the root. MuJoCo resolves all ground loads.
    """
    target=np.zeros(29)
    height=body.sole_clearance(d)
    J=np.empty((3,35))
    for leg,group in enumerate(body.foot_capsules):
        weight=np.clip(1.-max(0.,height[leg]-.015)/.076,0.,1.)
        if not weight:
            continue
        point=d.geom_xpos[group].mean(axis=0)
        mujoco.mj_jac(m,d,J,None,point,m.geom_bodyid[group[0]])
        sl=slice(leg*6,leg*6+6)
        requested=-207.*weight*gain*J[2,6:18][sl]
        target[sl]=requested/m.actuator_gainprm[body.a[sl],0]
    cap=np.array([.53,.21,.15,.62,.45,.18]*2)
    target[:12]=cap*np.tanh(target[:12]/cap)
    return target


def aerial(q,v,feet,phase):
    """Keep height, vertical speed, low foot and landing in phase."""
    push,flight,land,_,height,vz,low,_=phase
    vertical=np.minimum(np.abs(v[:,2]-vz),3.5)
    below=np.maximum(0.,min(.19,low)-feet[:,:2].min(axis=1))
    return (.29*push*vertical+flight*(2.68*abs(q[:,2]-height)+4.7*below+.087*vertical)
            +.18*land*vertical)


def plan(scene,motion,model,frame,start,count,last,prev,worlds,stop,switch,
         force=None,sport=0.):
    m,d,body=scene
    k=frame.shape[1]
    if force is not None and not np.any(force[start:stop]>.001):
        k-=force.shape[1]
        force=None
    worlds=worlds[:k]
    if last>=k:
        last=0
    clone(m,d,worlds)
    prev=prev[:k]
    q=np.repeat(d.qpos[None],k,axis=0)
    v=np.repeat(d.qvel[None],k,axis=0)
    actions=[]
    hidden=[]
    scores=[]
    unsafe=[]
    # Retain a state only to cross-check the replay of the selected commands.
    for j in range(start,stop):
        x,base=motion.observe(torch.from_numpy(q).float(),torch.from_numpy(v).float(),
                              frame[j,:k],prev)
        prev=model.predict(x)
        u=(base+motion.scale*prev).numpy()
        if force is not None:
            for i,gain in enumerate(force[j]):
                if gain>.001:
                    index=k-force.shape[1]+i
                    # The first branch snapshot contains the integration state
                    # but not derived foot positions. Use the measured plant.
                    system=d if j==start else worlds[index]
                    u[index]+=boost(m,system,body,gain)
        if not np.isfinite(u).all():
            raise FloatingPointError('Policy returned a nonfinite command')
        results=[]
        for a,scratch in enumerate(worlds):
            step(m,scratch,body,u[a])
            q[a]=scratch.qpos
            v[a]=scratch.qvel
            results.append(measurements(body,motion.site,scratch))
        i=j+1
        feet,spots,axes=map(np.stack,zip(*results))
        error,bad=loss(q,v,feet,spots,axes,motion.q[i].numpy(),motion.v[i].numpy(),
                       motion.feet[i].numpy(),motion.spot[i].numpy(),
                       motion.axis[i].numpy(),motion.activity[i].item())
        if sport:
            phase=motion.phase[i].numpy()
            width=np.clip(motion.feet[i,2].item(),.59,.84)
            extra=np.maximum(0.,width-feet[:,2]) if width>.59 else 0.
            contact=np.linalg.norm(spots-motion.spot[i].numpy(),axis=1)
            error+=sport*(aerial(q,v,feet,phase)+.63*extra+
                          1.96*motion.activity[i].item()*contact)
        scores.append(error)
        unsafe.append(bad)
        if j-start<count:
            actions.append(u)
            hidden.append(prev)
            compare=q.copy(),v.copy()
    winner=choose(np.stack(scores),np.stack(unsafe),last,switch)
    review=dict(tick=start,choice=winner,costs=np.mean(scores,axis=0).tolist(),
                failed=np.any(unsafe,axis=0).tolist())
    return (np.stack(actions)[:,winner],hidden[-1][winner:winner+1].expand(frame.shape[1],-1),
            [a[winner] for a in compare],review)


@torch.no_grad()
def track(scene,reference,model,horizon=22,commit=7,candidates=7,switch=.008,
          drive=0.,sport=0.):
    if not (1<=commit<=horizon<=65 and 1<=candidates<=len(REQUESTS) and switch>=0.):
        raise ValueError('Invalid planning budget')
    m,d,body=scene
    if abs(m.opt.timestep-.0005)>1.e-10 or not reference.base.spatial:
        raise ValueError('Require native 0.5 ms G1 and the spatial actor')
    options=REQUESTS[:candidates]
    force=None
    if not 0.<=drive<=2. or not 0.<=sport<=4. or ((drive or sport) and not hasattr(reference,'phase')):
        raise ValueError('A jump controller and finite weights are required')
    if drive:
        options+=((0.,0.,0),(0.,0.,0),(0.,0.,0),(0.,0.,0),
                  (0.,0.,-2),(.064,.09,1))
        force=drive*energy(reference.phase.numpy())
    motion,frame=pack(reference,options)
    copies=[mujoco.MjData(m) for _ in options]
    mujoco.mj_resetData(m,d)
    d.qpos[:],d.qvel[:]=initial(reference.ref,0)
    d.ctrl[body.a]=d.qpos[body.q]
    mujoco.mj_forward(m,d)
    prev=torch.zeros((len(options),29))
    last=0
    rows=[]
    reviews=[]
    def observe(i,command):
        feet,spot,normal=measurements(body,motion.site,d)
        rows.append(dict(q=d.qpos.copy(),v=d.qvel.copy(),ctrl=command.copy(),
                         load=body.loads(d),clearance=feet[:2],spot=spot,normal=normal,
                         index=i,choice=last))
    seen=0
    failed=False
    while seen<reference.n-1:
        n=min(commit,reference.n-1-seen)
        end=min(seen+horizon,reference.n-1)
        controls,prev,expected,review=plan(scene,motion,model,frame,seen,n,last,
                                           prev,copies,end,switch,force,sport)
        reviews.append(review)
        last=review['choice']
        for u in controls:
            observe(seen,u)
            step(m,d,body,u)
            seen+=1
            if d.qpos[2]<.34 or 1.-2.*(d.qpos[4]**2+d.qpos[5]**2)<.25:
                failed=True
                break
        if failed:
            break
        if not (np.array_equal(expected[0],d.qpos) and np.array_equal(expected[1],d.qvel)):
            raise ArithmeticError(f'Replay diverged at tick {seen}')
    observe(seen,d.ctrl[body.a])
    data={key:np.stack([r[key] for r in rows]) for key in rows[0]}
    stat=dict(fall=failed,planned_s=(reference.n-1)*.02,seconds=seen*.02,
              mean_xy_m=float(np.linalg.norm(data['q'][:,:2]-reference.q[:seen+1,:2].numpy(),axis=1).mean()),
              branches=candidates,horizon=horizon,commit=commit,switch=switch,
              drive=drive,sport=sport,
              counts=np.bincount(data['choice'],minlength=len(options)).tolist())
    return stat,data,reviews


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank','model','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--split',choices=('validation','train','test'),default='validation')
    p.add_argument('--ids',type=int,nargs='+',required=True)
    p.add_argument('--horizon',type=int,default=22)
    p.add_argument('--commit',type=int,default=7)
    p.add_argument('--candidates',type=int,default=7)
    p.add_argument('--switch',type=float,default=.008)
    p.add_argument('--drive',type=float,default=0.,help='Strength of leg-servo proposals at takeoff')
    p.add_argument('--sport',type=float,default=0.,help='Tracking costs on jump phase, arm and stride')
    args=p.parse_args()
    torch.set_num_threads(1)
    pack=torch.load(args.model,map_location='cpu',weights_only=True)
    config=pack['config']
    actor=MimicMotor.load(config['base'])
    policy=load_actor(pack)
    hand=config['hand']
    if not config.get('preview') or any(config.get(k) for k in ('run_offset','request_tau','request_lead')):
        raise ValueError('Use a spatial stride policy without a prior phase correction')
    scene=build(hand)
    args.out.mkdir(exist_ok=False,parents=True)
    results=[]
    for idx in args.ids:
        started=monotonic()
        name=f'point_{idx:03d}'
        meta=json.loads((args.bank/(name+'.json')).read_text())
        if meta['split']!=args.split:
            raise ValueError('Wrong split')
        ref=Motion(scene[0],actor,args.bank,args.bank,hand,idx,
                   align=config.get('align',False),agility=scene[2],preview=True,
                   jump=bool(config.get('spring')),racket=bool(config.get('racket')),
                   sole=bool(config.get('sole')),task_gain=config.get('task_gain',0.))
        stat,data,reviews=track(scene,ref,policy,args.horizon,args.commit,args.candidates,
                                 args.switch,args.drive,args.sport)
        stem=args.model.parent.name+'_'+args.model.stem+'_'+name+'_'+ref.side
        np.savez_compressed(args.out/(stem+'.npz'),**data)
        (args.out/(stem+'.json')).write_text(json.dumps(reviews,allow_nan=False))
        row=dict(model=str(args.model),clip=idx,side=ref.side,hand=hand,
                 elapsed_s=monotonic()-started,**stat)
        print(json.dumps(row,allow_nan=False),flush=True)
        results.append(row)
    (args.out/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
