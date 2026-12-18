"""Learn when to change cadence from matched free-base Warp rollouts.

The eight candidates start from identical physical states, action history
and reference windows. Only the request to a frozen whole-body actor may
change. Compare the candidates after stepping independent contacts. Retain
only the first few ticks of one option, then branch again. At evaluation
the network sees one observation and carries out only its own choice.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .motor_clock import Clock,compile_requests,policy_state
from .motor_horizon import REQUESTS
from .motor_ppo import SaveOnStop,foot_state


def objective(q,v,feet,spot,axis,ref,speed,stance,racket,face,impact,phase,sport):
    """Vectorized counterpart of motor_horizon.loss with variable references."""
    norm=lambda d: torch.linalg.vector_norm(d,dim=-1)
    lean=1.-2.*q[:,4:6].square().sum(1)
    bad=(q[:,2]<.34)|(lean<.25)
    xy=q[:,:2]-ref[:,:2]
    err=v[:,:2]-speed[:,:2]
    yaw=1.-(q[:,3:7]*ref[:,3:7]).sum(1).abs().clamp_max(1.)
    joints=(q[:,7:]-ref[:,7:]).square().mean(1).sqrt()
    timing=(feet[:,2]-stance[:,2]).abs()
    smooth=(feet[:,:2]-stance[:,:2]).abs().clamp_max(.30).mean(1)
    low=feet[:,:2].amin(1)
    air=(stance[:,:2].amin(1).clamp_max(.155)-low).relu()
    contact=norm(spot-racket)
    angle=(1.-(axis*face).sum(1)).relu()
    impact=impact.reshape(-1)
    loss=(1.43*norm(xy)+.79*norm(xy+.145*err)+.16*norm(err)
          +.85*(q[:,2]-ref[:,2]).abs()+3.85*yaw+.22*joints+.22*timing
          +.56*smooth+.43*air+.44*(.86-lean).relu().square()+1.8*(.64-lean).relu()
          +(.15+1.56*impact)*contact+(.06+.31*impact)*angle)
    if sport:
        push,flight,land,_,height,vz,sole,_=phase.unbind(1)
        vertical=(v[:,2]-vz).abs().clamp_max(3.5)
        below=(sole.clamp_max(.19)-low).relu()
        width=(stance[:,2].clamp_max(.84)-feet[:,2]).relu()*(stance[:,2]>.59)
        aerial=(.29*push*vertical+flight*(2.68*(q[:,2]-height).abs()+4.7*below+.087*vertical)
                +.18*land*vertical)
        loss=loss+sport*(aerial+.63*width+1.96*impact*contact)
    return loss,bad


def score(cost,fallen,valid,k):
    if (cost.ndim!=2 or not len(cost) or cost.shape!=fallen.shape or k<2 or
            cost.shape[1]%k or valid.shape!=(cost.shape[1],)):
        raise ValueError('Expected complete groups and paired state scores')
    t=torch.arange(len(cost),device=cost.device)[:,None]
    live=t<valid[None]
    failed=((fallen&live).int().cumsum(0)>0)&live
    # The same denominator applies across the whole group. Replace a fall
    # and its aftermath with a cost above that of ordinary tracking errors.
    losses=cost.masked_fill(failed,10.).masked_fill(~live,0.)
    w=(1.+t*(.86/len(cost)))*live
    total=(losses*w).sum(0)/w.sum(0).clamp_min(1.)
    return (total+4.*failed.any(0)).reshape(-1,k)


def target(cost):
    """Higher is better. A flat set of options carries no ranking evidence."""
    best=cost.amin(1,keepdim=True)
    regret=cost-best
    spread=regret.mean(1,keepdim=True)
    logits=-(regret/(.012+.52*spread)).clamp_max(5.)
    return logits,(spread[:,0]/.089).clamp_max(1.).sqrt()


def select(cost,prediction,previous,teacher,switch):
    labels=torch.arange(cost.shape[1],device=cost.device)
    best=(cost-switch*(labels==previous[:,None])).argmin(1)
    return torch.where(torch.rand(cost.shape[0],device=cost.device)<teacher,best,prediction)


class Groups:
    """Copy only the integration state and policy memory at group boundaries."""
    def __init__(self,env,actor,k):
        self.env,self.actor,self.k=env,actor,k
        self.bank,self.table=compile_requests(env.motion,REQUESTS[:k])
        self.start=torch.arange(0,env.worlds,k,device=env.device)
        self.actions=torch.arange(env.worlds,device=env.device)%k
        self.prev=torch.full_like(self.start,-1)

    def fields(self):
        e=self.env
        return e.q,e.v,e.last,e.frame,e.age,*e.clear

    def expand(self,values,ids):
        for field,src in zip(self.fields(),values,strict=True):
            field.copy_(src.index_select(0,ids).repeat_interleave(self.k,dim=0))

    @torch.no_grad()
    def gather(self,policy,cfg):
        import warp as wp
        e=self.env
        r=e.motion
        self.expand(self.fields(),self.start)
        valid=r.last[e.frame]-e.frame
        frame=e.frame[self.start]
        obs=r.observe(e.q[self.start],e.v[self.start],frame,e.last[self.start])[0]
        x=policy_state(obs,self.prev,self.k)
        pred=policy.actor(x).argmax(1)
        cost,fall=[],[]
        overflow=torch.zeros((),device=e.device,dtype=torch.bool)
        for t in range(cfg.horizon):
            ix=self.table[e.frame,self.actions]
            state,base=self.bank.observe(e.q,e.v,ix,e.last)
            action=self.actor.predict(state)
            e.ctrl[:,e.act]=base+r.scale*action
            wp.capture_launch(e.graph,stream=e.stream)
            e.frame=torch.minimum(e.frame+1,r.last[e.frame])
            e.last=action
            e.age+=1
            if t+1==cfg.hold:
                saved=[a.clone() for a in self.fields()]
            i=e.frame
            feet=foot_state(e.geom_pos,e.geom_rot,e.capsules,e.size)
            c,b=objective(e.q,e.v,feet,e.spot,e.axis,r.q[i],r.v[i],r.feet[i],
                          r.spot[i],r.axis[i],r.activity[i],r.phase[i],cfg.sport)
            cost.append(c)
            fall.append(b)
            overflow|=(e.overflow&e.mask).ne(0).any()
        value=score(torch.stack(cost),torch.stack(fall),valid,self.k)
        if overflow or not torch.isfinite(value).all() or not torch.isfinite(x).all():
            raise FloatingPointError('Invalid parallel physics or observation')
        action=select(value,pred,self.prev,cfg.teacher,cfg.switch)
        self.expand(saved,self.start+action)
        failed=torch.stack(fall[:cfg.hold]).any(0)[self.start+action]
        reset=failed|(valid[self.start]<=cfg.hold)
        if cfg.reset:
            reset|=torch.rand(reset.shape,device=e.device)<cfg.reset
        self.prev=torch.where(reset,-1,action)
        e.reset(reset.repeat_interleave(self.k))
        # Exclude observations with too little time to compare options.
        logits,weights=target(value)
        weights=weights*(valid[self.start]>=cfg.hold)
        predicted=value.gather(1,pred[:,None])[:,0]
        stats=torch.stack([value[:,0].mean(),predicted.mean(),value.amin(1).mean(),
                           weights.mean(),failed.float().mean(),reset.float().mean(),
                           (pred==value.argmin(1)).float().mean(),e.age.float().mean()])
        return (x,logits,weights),stats,valid.clamp_max(cfg.horizon).sum()


def update(policy,optimizer,history,batch,updates):
    X,Y,W=[torch.cat(group,0) for group in zip(*history)]
    for _ in range(updates):
        take=torch.randint(len(X),(batch,),device=X.device)
        truth=Y[take]
        z=policy.actor(X[take])
        error=F.cross_entropy(z,truth.softmax(1),reduction='none')
        # Match relative regrets as well. Differences are invariant to
        # adding a common score to all available options.
        centered=lambda a:a-a.mean(1,keepdim=True)
        fit=F.smooth_l1_loss(centered(z),centered(truth),reduction='none').mean(1)
        loss=((error+.33*fit)*W[take]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.actor.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    return loss.detach()


def train(args,stop):
    from .motor_pool import load_actor
    from .motor_ppo import Parallel

    if (not 1<=args.hold<=args.horizon<=100 or args.substeps<1 or
            not 2<=args.candidates<=len(REQUESTS) or args.worlds<1 or args.worlds%args.candidates
            or not all(0.<=x<=1. for x in (args.teacher,args.reset,args.takeoffs,args.sprints))
            or min(args.iterations,args.log,args.every,args.history,args.updates,args.batch)<1):
        raise ValueError('Invalid branching settings')
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    record=torch.load(args.model,map_location='cpu',weights_only=True)
    cfg=record['config'].copy()
    if (not all(cfg.get(k) for k in ('preview','agility','spring')) or
            any(cfg.get(k) for k in ('run_offset','request_tau','request_lead','sole'))):
        raise ValueError('Use an unshifted spatial motor policy with aerial observations')
    cfg.update(worlds=args.worlds,substeps=args.substeps,prioritize=0.,teacher_start=0.,
               sprints=args.sprints,takeoffs=args.takeoffs,beginnings=.23)
    for key in ('base','fit','source','individual'):
        if cfg.get(key):
            cfg[key]=Path(cfg[key])
    args.out.mkdir(parents=True,exist_ok=False)
    env=Parallel(SimpleNamespace(**cfg))
    actor=load_actor(record).to(env.device).requires_grad_(False)
    groups=Groups(env,actor,args.candidates)
    width=env.observe()[0].shape[1]+args.candidates
    clock=Clock(width,args.candidates).to(env.device)
    optimizer=torch.optim.AdamW(clock.actor.parameters(),lr=args.lr,fused=True)
    metadata=json.loads(json.dumps(vars(args),default=str))
    metadata.update(width=width,options=REQUESTS[:args.candidates],hand=cfg['hand'],
                    frames=env.motion.n,clips=len(env.motion.ref.motion_ends),
                    groups=len(groups.start),device=torch.cuda.get_device_name())
    (args.out/'config.json').write_text(json.dumps(metadata,indent=2))
    print('setup',cfg['hand'],metadata['groups'],metadata['frames'],flush=True)
    begin=monotonic()
    history=[]
    live=torch.zeros((),device=env.device,dtype=torch.int64)
    rolling=[]
    for i in range(1,args.iterations+1):
        data,metrics,count=groups.gather(clock,args)
        history.append(data)
        if len(history)>args.history:
            history.pop(0)
        live+=count
        loss=update(clock,optimizer,history,args.batch,args.updates)
        steps=i*args.worlds*args.horizon
        rolling.append(torch.cat((loss[None],metrics)))
        if i==1 or i%args.log==0:
            vals=torch.stack(rolling).mean(0).tolist()
            rolling.clear()
            names=('loss','base','predicted','best','weight','fall','reset','accuracy','age')
            row=dict(iteration=i,steps=steps,valid=int(live),groups=i*len(groups.start),
                     **dict(zip(names,vals,strict=True)))
            row.update(elapsed_s=monotonic()-begin,sps=steps/(monotonic()-begin))
            print(json.dumps(row,allow_nan=False),flush=True)
        if i%args.every==0 or i==args.iterations or stop.requested:
            dst=args.out/f'clock_{i:05d}.pt'
            tmp=dst.with_suffix('.tmp')
            torch.save(dict(policy=clock.state_dict(),iteration=i,config=metadata,steps=steps,
                            optimizer=optimizer.state_dict(),rng=torch.cuda.get_rng_state()),tmp)
            tmp.replace(dst)
        if stop.requested:
            break


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('out','model'):
        p.add_argument('--'+key,required=True,type=Path)
    for key,val in dict(worlds=4096,iterations=1800,horizon=26,hold=7,substeps=14,
                        candidates=8,batch=2048,updates=4,history=48,log=10,every=100,
                        seed=334221).items():
        p.add_argument('--'+key,type=int,default=val)
    for key,val in dict(sprints=.33,takeoffs=.19,teacher=.64,switch=.009,
                        sport=1.36,lr=.00068,reset=.035).items():
        p.add_argument('--'+key,type=float,default=val)
    with SaveOnStop() as stop:
        train(p.parse_args(),stop)


if __name__=='__main__':
    main()
