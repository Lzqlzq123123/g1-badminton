"""Train waist and striking-arm corrections on top of a frozen full-body PPO actor.

The learner sees live proprioception and the motion request. No shuttle state
or future measured robot state is supplied. Score the next physical pose in
the original time frame, including the cases when running led to a fall.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn.functional import pad

from .motor_face import WIDTH


class Strike(nn.Module):
    """Add a limited command to the three waist and seven gripping-arm motors."""
    def __init__(self,width,hand):
        super().__init__()
        if hand not in ('left','right') or width<WIDTH+68:
            raise ValueError('Need a racket observation and a valid hand')
        self.arm=15 if hand=='left' else 22
        self.register_buffer('limits',torch.tensor([.226,.136,.165,.69,.67,.61,.69,.73,.74,.70]),
                             persistent=False)

        def layers(out):
            return nn.Sequential(nn.Linear(width+29,256),nn.ELU(),nn.Linear(256,160),nn.ELU(),
                                 nn.Linear(160,out))
        self.actor=layers(10)
        self.critic=layers(1)
        for head in (self.actor,self.critic):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def features(self,x,base):
        # Upweight the relative face, speed and contact features. The
        # frozen controller's intended command also identifies its phase.
        return torch.cat((x[...,:-WIDTH],x[...,-WIDTH:]*1.75,base),-1)

    def forward(self,x):
        return self.actor(x),self.critic(x).squeeze(-1)

    def apply_to(self,base,raw):
        delta=raw.tanh()*self.limits
        return base+pad(delta[...,:3],(12,14))+pad(delta[...,3:],(self.arm,22-self.arm))


class Composed(nn.Module):
    def __init__(self,runner,net):
        super().__init__()
        self.runner=runner
        self.strike=net

    def predict(self,x):
        base=self.runner.predict(x)
        z=self.strike.actor(self.strike.features(x,base))
        return self.strike.apply_to(base,z)


def objective(quality,fallen,activity,raw):
    """Soft conjunction of position, strings and angle measured on one tick."""
    xy,gap,face,pose,height=quality.unbind(-1)
    near=1./(1.+(xy/.35).square())
    centre=1./(1.+(gap/.215).square())
    square=1./(1.+(1.-face).clamp_min(0.)*12.)
    ready=(gap<=.25)&(face>=.90630778703665)&(xy<=.35)&~fallen
    # Continue to give a gradient for hard or initially unreachable shots.
    placement=.24*near+.26*centre+.28*square+.83*near*centre*square
    reward=(.28+1.92*activity)*(placement+.23*ready)
    reward-=.18*xy.clamp_max(1.5)+.075*pose+.11*height
    reward-=.092*raw.tanh().square().mean(-1)
    return torch.where(fallen,-3.,reward),ready


def advantage(reward,done,values,gamma,gae):
    """Return one value advantage per motor command, cutting at every reset."""
    a=torch.zeros_like(reward[0])
    out=torch.empty_like(reward)
    for i in reversed(range(len(reward))):
        a=reward[i]-values[i]+gamma*(~done[i])*(values[i+1]+gae*a)
        out[i]=a
    return out


def logp(raw,mean,std):
    # Identical exploration scale for both policies within a PPO update.
    return -.5*((raw-mean)/std).square().sum(-1)


def update(net,opt,samples,std,epochs,batch,clip=.18,target_kl=.018):
    obs,raw,old,adv,ret=samples
    if len(obs)%batch:
        raise ValueError('Incomplete PPO minibatch')
    adv=(adv-adv.mean())/adv.std().clamp_min(1.e-6)
    history=[]
    for _ in range(epochs):
        epoch=[]
        for ix in torch.randperm(len(obs),device=obs.device).split(batch):
            mean,v=net(obs[ix])
            change=logp(raw[ix],mean,std)-old[ix]
            ratio=change.exp()
            objective=torch.minimum(ratio*adv[ix],ratio.clamp(1.-clip,1.+clip)*adv[ix])
            critic=(v-ret[ix]).square().mean()
            loss=-objective.mean()+.52*critic+.008*mean.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            epoch.append(torch.stack(((ratio-1.-change).mean(),critic,objective.mean())).detach())
        history.append(torch.stack(epoch).mean(0))
        if float(history[-1][0])>target_kl:
            break
    return torch.stack(history).mean(0)


class Commands:
    """Actions have already passed both the base and the correction squashes."""
    drive=None

    @staticmethod
    def command(z):
        return z


@torch.no_grad()
def rollout(env,actor,net,cfg):
    states=[]
    rows=[]
    values=[]
    for _ in range(cfg.horizon):
        x,command=env.observe()
        before=actor.predict(x)
        obs=net.features(x,before)
        mean,value=net(obs)
        raw=mean+cfg.std*torch.randn_like(mean)
        z=net.apply_to(before,raw)
        activity=env.motion.activity[env.frame+1]
        # Parallel records the post-step errors before resetting finished
        # worlds. Never score a new starting pose as a successful intercept.
        ordinary,done,diagnostic=env.advance(command,z,Commands)
        quality,fallen=env.tracking
        reward,ready=objective(quality,fallen,activity,raw)
        reward=(reward+cfg.balance*ordinary)*cfg.reward_scale
        states.append((obs,raw,logp(raw,mean,cfg.std),reward,done))
        values.append(value)
        active=activity>.88
        rows.append(torch.stack((reward.mean(),(active&ready).float().sum(),
                     active.float().sum(),fallen.float().sum(),quality[:,1].mean(),
                     diagnostic[-1],diagnostic[-2])))
    x,_=env.observe()
    values.append(net.critic(net.features(x,actor.predict(x))).squeeze(-1))
    obs,raw,old,reward,done=[torch.stack(v) for v in zip(*states,strict=True)]
    v=torch.stack(values)
    adv=advantage(reward,done,v,cfg.gamma,cfg.gae)
    return (tuple(x.flatten(0,1) for x in (obs,raw,old,adv,adv+v[:-1])),
            torch.stack(rows).sum(0))


def train(args,stop):
    from .motor_pool import load_actor
    from .motor_ppo import Parallel
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    base=torch.load(args.model,map_location='cpu',weights_only=True)
    cfg=base['config'].copy()
    if ('policy' not in base or not cfg.get('racket') or cfg.get('run_offset')
            or not cfg.get('preview') or args.horizon<2 or args.worlds<=0 or args.batch<=1
            or args.iterations<=0 or args.epochs<1 or args.log<1 or args.every<1
            or args.worlds*args.horizon%args.batch or not 0.<args.std<1.
            or not 0.<args.gamma<1. or not 0.<args.gae<=1. or args.balance<0.
            or not 0.<args.reward_scale<=1. or not 0.<args.lr<.01):
        raise ValueError('Expected a frozen racket PPO checkpoint and valid training settings')
    args.out.mkdir(parents=True,exist_ok=False)
    # Keep exactly the same motor observations while dropping unused rewards.
    cfg.update(worlds=args.worlds,substeps=args.substeps,prioritize=0.,teacher_start=0.,
               sprints=.38,takeoffs=.125,beginnings=.15,braking=1.,interval_speed=0.,
               stride_speed=0.,swing_step=0.,pursuit=.65,lift=0.,agility=.57,spring=.42,
               momentum=.25,racket=1.25)
    for key in ('base','fit','source','individual'):
        if cfg.get(key):
            cfg[key]=Path(cfg[key])
    env=Parallel(SimpleNamespace(**cfg))
    actor=load_actor(base).to(env.device).requires_grad_(False)
    net=Strike(cfg['width'],cfg['hand']).to(env.device)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr,fused=True)
    info=json.loads(json.dumps(vars(args),default=str))
    info.update(hand=cfg['hand'],parent_iteration=int(base['iteration']),frames=env.motion.n,
                clips=len(env.motion.ref.motion_ends),device=torch.cuda.get_device_name(),
                variables=sum(p.numel() for p in net.parameters()))
    (args.out/'config.json').write_text(json.dumps(info,indent=2))
    t0=monotonic()
    with (args.out/'train.jsonl').open('x') as log:
        for i in range(1,args.iterations+1):
            samples,stats=rollout(env,actor,net,args)
            rew,hits,total,falls,gap,broken,limits=stats.tolist()
            if broken or not torch.isfinite(stats).all():
                raise RuntimeError(f'Invalid physical sample statistics {stats}')
            kl,value,pg=update(net,opt,samples,args.std,args.epochs,args.batch).tolist()
            if i==1 or not i%args.log or i==args.iterations or stop.requested:
                row=dict(iteration=i,steps=i*args.worlds*args.horizon,seconds=monotonic()-t0,
                         reward=rew/args.horizon,active_ready=hits/max(1.,total),active=int(total),
                         falls=int(falls),gap=gap/args.horizon,limits=int(limits),broken=int(broken),
                         kl=kl,critic=value,surrogate=pg)
                line=json.dumps(row,allow_nan=False)
                print(line,flush=True)
                print(line,file=log,flush=True)
            if i==args.iterations or not i%args.every or stop.requested:
                path=args.out/f'strike_{i:05d}.pt'
                tmp=path.with_suffix('.tmp')
                torch.save(dict(mode='strike',config=base['config'],training=info,iteration=i,
                                frozen=base['policy'],strike=net.state_dict(),optimizer=opt.state_dict(),
                                rng=torch.cuda.get_rng_state()),tmp)
                tmp.replace(path)
            if stop.requested:
                break


def main():
    from .motor_ppo import SaveOnStop
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    for name,value in (('worlds',4096),('substeps',14),('horizon',32),('iterations',1200),
                       ('batch',8192),('epochs',3),('every',100),('log',5),('seed',52412)):
        ap.add_argument('--'+name,type=int,default=value)
    for name,value in (('std',.212),('balance',.125),('lr',.00019),('gamma',.954),
                       ('gae',.89),('reward-scale',.24)):
        ap.add_argument('--'+name,type=float,default=value)
    with SaveOnStop() as stop:
        train(ap.parse_args(),stop)


if __name__=='__main__':
    main()
