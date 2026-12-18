"""PPO for selecting the timing of motion requests above a learned G1 policy.

The physical time, on-court measurements and reward targets never warp.
An action chooses *what the frozen motor controller is asked to track* for
a short interval. Only its 29 joint targets reach the MuJoCo actuators.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import torch
from torch import nn

from .motor_turn import condition


def clock_frames(ends, shifts):
    """One lookup table for all options. No peeking into adjacent clips."""
    if (ends.ndim != 1 or shifts.ndim != 1 or not len(ends) or not len(shifts)
            or ends.dtype != torch.long or shifts.dtype != torch.long or ends[0] < 1
            or (ends[1:] <= ends[:-1]).any()):
        raise ValueError("Malformed clip boundaries or time shifts")
    n = int(ends[-1])
    t = torch.arange(n, device=ends.device)
    region = torch.searchsorted(ends,t,right=True)
    first = torch.cat((ends.new_zeros(1),ends[:-1]))[region]
    times = (t[:,None]+shifts).clamp(first[:,None],ends[region,None]-1)
    return times + n*torch.arange(len(shifts),device=ends.device)


def compile_requests(motion, options):
    """Prepare alternate commands without changing scoring or reset states."""
    if not len(options) or tuple(options[0]) != (0.,0.,0):
        raise ValueError("The first action must retain the original motion")
    ref, k = motion.ref, len(options)
    ends = ref.motion_ends
    if int(ends[-1]) != motion.n:
        raise ValueError("Inconsistent clip bank")
    table = clock_frames(ends,ends.new_tensor([offset for _,_,offset in options]))
    command = copy(motion)
    command.n = k*motion.n
    fields = {name:torch.cat([v]*k) for name,v in vars(ref).items() if name!='motion_ends'}
    boundaries = torch.cat([ends+i*motion.n for i in range(k)])
    command.command_ref = SimpleNamespace(**fields,motion_ends=boundaries)
    command.last = torch.repeat_interleave(boundaries-1,torch.diff(boundaries,prepend=ends.new_zeros(1)))
    for name in ('turn','phase','jump_cues','arm_gain','face_goals'):
        if hasattr(motion,name):
            setattr(command,name,torch.cat([getattr(motion,name)]*k))
    inputs = []
    for tau,lead,_ in options:
        m = copy(motion)
        if tau or lead:
            condition(m,tau,lead)
        inputs.append(m)
    for name in ('q','v','markers'):
        key = 'command_'+name
        setattr(command,key,torch.cat([getattr(r,key,getattr(r,name)) for r in inputs]))
    command.command_ref.root_pos_w = command.command_q[:,:3]
    command.command_ref.root_lin_vel_w = command.command_v[:,:3]
    return command,table


class Clock(nn.Module):
    def __init__(self,width,actions):
        super().__init__()
        def mlp(n):
            return nn.Sequential(nn.Linear(width,256),nn.LayerNorm(256),nn.SiLU(),
                                 nn.Linear(256,128),nn.SiLU(),nn.Linear(128,n))
        self.actor=mlp(actions)
        self.value=mlp(1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,x):
        return self.actor(x),self.value(x).squeeze(-1)


def fold_rewards(r,done,gamma):
    """A macro decision gets no reward or bootstrap across a reset."""
    total = torch.zeros_like(r[0])
    discount = torch.ones_like(total)
    for score,stop in zip(r,done,strict=True):
        total = total+discount*score
        discount = discount*gamma*(~stop)
    return total,discount


def advantages(r,discount,values,gae):
    error=r+discount*values[1:]-values[:-1]
    adv=torch.empty_like(r)
    tail=0.
    for t in reversed(range(len(r))):
        tail=error[t]+discount[t]*gae*tail
        adv[t]=tail
    return adv,adv+values[:-1]


def update(net,opt,x,action,old,adv,target,batch,epochs,entropy):
    """Clipped categorical PPO. Compute KL on all options, not just samples."""
    log0=old.log_softmax(-1)
    original=log0.gather(1,action[:,None]).squeeze(1)
    adv=(adv-adv.mean())/(adv.std(unbiased=False)+1.e-6)
    rows=[]
    for _ in range(epochs):
        for ix in torch.randperm(len(x),device=x.device).split(batch):
            logits,values=net(x[ix])
            logp=logits.log_softmax(-1)
            ratio=(logp.gather(1,action[ix,None]).squeeze(1)-original[ix]).exp()
            clipped=torch.minimum(ratio*adv[ix],ratio.clamp(.82,1.18)*adv[ix])
            h=-(logp.exp()*logp).sum(-1).mean()
            kl=(log0[ix].exp()*(log0[ix]-logp)).sum(-1).mean()
            vf=nn.functional.smooth_l1_loss(values,target[ix])
            loss=-clipped.mean()+.56*vf-entropy*h+.18*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            rows.append(torch.stack((clipped.mean(),vf,h,kl)).detach())
    return torch.stack(rows).mean(0).unbind()


def policy_state(observations,previous,k):
    # A separate null state at a point boundary avoids the preference that
    # encoding every reset as a previous choice of option zero would create.
    code=(previous[:,None]==torch.arange(k,device=observations.device)).float()
    return torch.cat((observations,code),dim=1)


def decide(logits,previous,stability):
    """Optional logit margin against switching a valid previous choice."""
    if not 0.<=stability<=5.:
        raise ValueError('Invalid stability margin')
    same=previous[:,None]==torch.arange(logits.shape[1],device=logits.device)
    return (logits+stability*same).argmax(dim=1)


@torch.no_grad()
def sample(env,actor,clock,bank,table,previous,cfg):
    k=table.shape[1]
    rows,transitions=[],[]
    for _ in range(cfg.steps):
        x=policy_state(env.observe()[0],previous,k)
        logits,value=clock(x)
        # Gumbel max samples in a single asynchronous CUDA operation.
        choice=(logits-torch.empty_like(logits).exponential_().log()).argmax(1)
        rewards,stops=[],[]
        active=choice
        for _ in range(cfg.hold):
            ix=table[env.frame,active]
            obs,cmd=bank.observe(env.q,env.v,ix,env.last)
            reward,done,statistics=env.advance(cmd,actor.mean(obs),actor)
            rewards.append(reward*cfg.reward_scale)
            stops.append(done)
            transitions.append(statistics)
            # Finish the segment using the unchanged controller after a
            # reset. There is no option or reward carried to the next rally.
            active=torch.where(done,0,active)
        total,discount=fold_rewards(rewards,stops,cfg.gamma)
        previous=torch.where(discount>0.,choice,-1)
        rows.append((x,choice,logits,value,total,discount))
    x=policy_state(env.observe()[0],previous,k)
    next_value=clock(x)[1]
    stats=torch.stack(transitions)
    X,A,L,V,R,D=(torch.stack(v) for v in zip(*rows))
    adv,target=advantages(R,D,torch.cat((V,next_value[None])),cfg.gae)
    if stats[:,-1].any() or not (torch.isfinite(stats).all() and torch.isfinite(target).all()):
        raise FloatingPointError("Overflow or non-finite Warp rollout")
    batch=tuple(y.flatten(0,1) for y in (X,A,L,adv,target))
    return batch,previous,stats.mean(0)


def train(args,stop):
    from .motor_horizon import REQUESTS
    from .motor_pool import load_actor
    from .motor_ppo import Parallel

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    started=monotonic()
    record=torch.load(args.model,map_location='cpu',weights_only=True)
    cfg=record['config'].copy()
    if (not cfg.get('preview') or any(cfg.get(k) for k in
            ('run_offset','request_tau','request_lead','sole'))):
        raise ValueError("Use the spatial motor actor with unshifted requests")
    if not (1<=args.hold<=20 and 2<=args.candidates<=len(REQUESTS) and
            1<=args.steps and args.iterations>0 and args.worlds>=1 and
            0.<args.reward_scale<=1. and 0.<args.gamma<1. and 0.<=args.gae<=1.):
        raise ValueError("Invalid macro-action settings")
    cfg.update(worlds=args.worlds,substeps=args.substeps,prioritize=0.,teacher_start=0.,
               sprints=args.sprints,takeoffs=args.takeoffs,beginnings=.16,
               swing_step=args.swing_step)
    for key in ('base','fit','source','individual'):
        if cfg.get(key):
            cfg[key]=Path(cfg[key])
    args.out.mkdir(parents=True,exist_ok=False)
    env=Parallel(SimpleNamespace(**cfg))
    actor=load_actor(record).to(env.device).requires_grad_(False)
    options=REQUESTS[:args.candidates]
    bank,table=compile_requests(env.motion,options)
    width=env.observe()[0].shape[1]+len(options)
    clock=Clock(width,len(options)).to(env.device)
    opt=torch.optim.AdamW(clock.parameters(),lr=args.lr,fused=True)
    prev=torch.full_like(env.frame,-1)
    cfg=json.loads(json.dumps(vars(args),default=str))
    cfg.update(width=width,options=options,hand=record['config']['hand'],
               frames=env.motion.n,clips=len(env.motion.ref.motion_ends),
               device=torch.cuda.get_device_name())
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    print('setup',cfg['hand'],cfg['clips'],cfg['frames'],round(monotonic()-started,1),flush=True)
    begin=monotonic()
    for i in range(1,args.iterations+1):
        batch,prev,scores=sample(env,actor,clock,bank,table,prev,args)
        info=update(clock,opt,*batch,args.batch,args.epochs,args.entropy)
        steps=i*args.steps*args.worlds*args.hold
        if i==1 or i%args.log==0:
            idx=torch.arange(len(options),device=env.device)
            fractions=(batch[1][:,None]==idx).float().mean(0)
            row=dict(iteration=i,steps=steps,options=steps//args.hold,
                     stats=scores.tolist(),usage=fractions.tolist(),
                     **dict(zip(('surrogate','vf','entropy','kl'),torch.stack(info).tolist(),strict=True)))
            row.update(elapsed_s=monotonic()-begin,sps=steps/(monotonic()-begin))
            print(json.dumps(row,allow_nan=False),flush=True)
        if i%args.every==0 or i==args.iterations or stop.requested:
            dst=args.out/f'clock_{i:05d}.pt'
            tmp=dst.with_suffix('.tmp')
            torch.save(dict(policy=clock.state_dict(),iteration=i,config=cfg,steps=steps,
                            optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state()),tmp)
            tmp.replace(dst)
        if stop.requested:
            break


def main():
    from .motor_ppo import SaveOnStop

    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('model','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    for key,default in (('worlds',4096),('iterations',950),('steps',8),('hold',6),
                        ('substeps',14),('candidates',9),('batch',4096),('epochs',3),
                        ('log',5),('every',50),('seed',571324)):
        ap.add_argument('--'+key,type=int,default=default)
    for key,default in (('lr',.00028),('gamma',.986),('gae',.87),('entropy',.015),
                        ('reward-scale',.055),('sprints',.43),('takeoffs',.134),
                        ('swing-step',4.62)):
        ap.add_argument('--'+key,type=float,default=default)
    with SaveOnStop() as stop:
        train(ap.parse_args(),stop)


if __name__=='__main__':
    main()
