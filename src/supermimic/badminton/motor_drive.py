"""Residual PPO for regaining balance around dynamics-fitted video goals.

A fitted goal predicts a neutral motor setpoint. A frozen imitation policy
gives a first local correction. PPO observes the actual floating base,
joint deviations and support preview to learn to run, land and recover in
closed loop. Only PD setpoints are written during a rollout.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from .deadline import log_probability,advantage
from .motor_ppo import Parallel
from .motor_reflex import plan_features,limits,select_entries
from .motor_reflex_eval import restore,commands
from .motor_plan import check_plan


def errors(q,v,goal,velocity):
    from mjlab.utils.lab_api.math import quat_conjugate,quat_mul
    rot=quat_mul(quat_conjugate(goal[:,3:7]),q[:,3:7])
    vec=rot[:,1:]*torch.where(rot[:,:1]>=0.,1.,-1.)
    length=vec.norm(dim=1,keepdim=True).clamp_min(1.e-7)
    angle=2.*torch.atan2(length,rot[:,:1].abs())
    return torch.cat([q[:,:3]-goal[:,:3],vec*(angle/length),q[:,7:]-goal[:,7:],v-velocity],1)


def segment_indices(lengths):
    if not lengths or min(lengths)<2:
        raise ValueError('Each reference must contain at least one transition')
    sizes=torch.tensor(lengths,dtype=torch.long)
    right=sizes.cumsum(0)
    return tuple(z.repeat_interleave(sizes) for z in (right-sizes,right-1))


def window_indices(ix,last):
    return torch.minimum(torch.stack([ix,ix+2,ix+6,ix+13],1),last[ix,None])


def effort(base,u,span,scale):
    return base+u.tanh()*span*scale


def features(q,v,reference,speed,gain,preview,previous,span,weight):
    from mjlab.utils.lab_api.math import quat_apply_inverse
    delta=errors(q,v,reference,speed)
    prior=(gain@delta[...,None]).squeeze(-1)/span
    prior=prior.clamp(-weight,weight)
    att=reference[:,3:7]
    pos=quat_apply_inverse(att,delta[:,:3])
    vel=quat_apply_inverse(att,delta[:,35:38])
    state=torch.cat([pos*6.,delta[:,3:6]*5.,delta[:,6:35]*3.,
                     vel*1.6,delta[:,38:41]*.58,delta[:,41:]*.21],1)
    obs=torch.cat([state,prior*3.,previous,preview],1)
    return obs.clamp(-5.,5.),prior*span


def quality(q,v,ref,refv,foot,stance,tip,aim,axis,normal,z,previous):
    """Per-step costs use the measured state at the end of a motor interval."""
    xy=(q[:,:2]-ref[:,:2]).norm(dim=1)
    ht=(q[:,2]-ref[:,2]).abs()
    rot=(1.-(q[:,3:7]*ref[:,3:7]).sum(1).abs()).clamp_min(0.)
    dv=(v[:,:3]-refv[:,:3]).square().sum(1)
    dq=(q[:,7:]-ref[:,7:]).square().mean(1)
    legs=(foot-stance).square().sum(2).mean(1)
    gap=(tip-aim).norm(dim=1)
    face=(axis*normal).sum(1).clamp(-1.,1.)
    speed=refv[:,:2].norm(dim=1)
    planned=q[:,:2]-ref[:,:2]+.25*(v[:,:2]-refv[:,:2])
    closing=planned.square().sum(1)
    burst=(speed>2.15).float()
    along=(v[:,:2]*refv[:,:2]).sum(1)/speed.clamp_min(.2)
    flying=(stance[:,:,2].amin(1)>.105).float()
    clearance=(foot[:,:,2]-stance[:,:,2]).square().mean(1)
    reward=(.16+.19/(1.+(xy/.13).square())+.17/(1.+rot*160.)
            +.12/(1.+(ht/.048).square())+.15/(1.+dq/.023)
            +(.16+.22*burst)/(1.+dv/.52)
            +(.14+.12*burst)/(1.+closing/.031)
            +.18/(1.+legs/.014)+(.075+.24*flying)/(1.+clearance/.0024)
            +.19/(1.+(gap/.17).square())+.065*face)
    reward-=.014*z.square().mean(1)+.018*(z-previous).square().mean(1)
    reward-=.0015*(v[:,6:].abs()-26.).relu().square().mean(1)
    fallen=(q[:,2]<.34)|(ht>.35)|(rot>.21)|(xy>1.04)|(v[:,6:].abs().amax(1)>65.)
    reward=torch.where(fallen,-3.,reward)
    rows=torch.stack([reward,fallen.float(),xy,ht,rot,gap,face,legs.sqrt(),
                      speed,burst,burst*(along>=.8*speed),burst*along,burst*speed],1)
    return reward,fallen,rows


class Drive(nn.Module):
    def __init__(self,inputs,width=384,std=-1.37):
        super().__init__()
        def tower(out):
            return nn.Sequential(nn.Linear(inputs,width),nn.ELU(),nn.Linear(width,width),nn.ELU(),
                                 nn.Linear(width,width//2),nn.ELU(),nn.Linear(width//2,out))
        self.actor=tower(29)
        self.critic=tower(1)
        self.logstd=nn.Parameter(torch.full((29,),float(std)))
        nn.init.orthogonal_(self.actor[-1].weight,.018)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self,x):
        return self.actor(x),self.logstd.clamp(-2.9,-.61).exp(),self.critic(x).flatten()


def agent(cfg):
    return Drive(cfg['inputs'],cfg['width'],cfg['std'])


def update(net,opt,x,u,old,v,gae,epochs,batch,max_kl,critic_weight=.5):
    # A large norm in the critic must not cancel an unrelated actor update.
    actor_params=[net.logstd,*net.actor.parameters()]
    returns=gae+v
    a=(gae-gae.mean())/(gae.std(unbiased=False)+1.e-6)
    stats=[]
    for _ in range(epochs):
        rows=[]
        for i in torch.randperm(len(x),device=x.device).split(batch):
            mu,std,pred=net(x[i])
            delta=(log_probability(u[i],mu,std)-old[i]).clamp(-12.,12.)
            ratio=delta.exp()
            policy=-torch.minimum(a[i]*ratio,a[i]*ratio.clamp(.81,1.19)).mean()
            critic=(pred-returns[i]).square().mean()
            loss=policy+critic_weight*critic-.00043*std.log().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            an=nn.utils.clip_grad_norm_(actor_params,1.)
            cn=nn.utils.clip_grad_norm_(net.critic.parameters(),2.)
            opt.step()
            with torch.no_grad():
                rows.append(torch.stack([(ratio-1.-delta).mean().clamp_min(0.),policy,
                                         critic,an,cn,std.mean(),(abs(ratio-1.)>.19).float().mean()]))
        stats.extend(rows)
        if float(torch.stack(rows)[:,0].mean())>max_kl:
            break
    out=torch.stack(stats).mean(0)
    if not out.isfinite().all():
        raise FloatingPointError('Invalid optimizer update')
    return dict(updates=len(stats),**dict(zip(('kl','actor','critic','actor_grad',
                                    'critic_grad','std','clipped'),out.tolist(),strict=True)))

def encode(scene,p,net,feed,feedback):
    from .motor_eval import geometry
    m,d,w=scene
    u,k=commands(scene,p,net,feedback,feed)
    state=geometry(p['q'],scene)
    feet=[]
    orientation=[]
    torso=m.body('near/torso_link').id
    import mujoco
    for q in p['q']:
        d.qpos[:]=q
        mujoco.mj_fwdPosition(m,d)
        feet.append(d.geom_xpos[w.foot_capsules].mean(axis=1))
        orientation.append(d.xmat[torso].reshape(3,3)[:,2].copy())
    return [p['q'],p['v'],plan_features(p,m.actuator_forcerange[w.a,1]),
            np.concatenate([u,u[-1:]]),np.concatenate([k,k[-1:]]),np.stack(feet),
            state['spot'],state['normal'],p['load'][:,:,:,2].sum(2),np.stack(orientation)]


class Goals:
    def __init__(self,scene,plans,net,feed,feedback,device):
        table=[]
        lengths=[]
        for p in plans:
            n=len(p['q'])
            check_plan(p,n)
            lengths.append(n)
            table.append([np.asarray(t,dtype='f')for t in encode(scene,p,net,feed,feedback)])
        first,last=segment_indices(lengths)
        self.first,self.last=first.to(device),last.to(device)
        m,_,w=scene
        self.site=m.site('near/sweet_spot').id
        self.span=torch.tensor(limits(m,w),dtype=torch.float32,device=device)
        def array(segments):
            return torch.as_tensor(np.concatenate(segments),device=device)
        self.q,self.v,self.plan,self.base,self.gain,self.feet,self.tip,self.axis,self.load,self.up=(
            array(rows) for rows in zip(*table,strict=True))
        self.n=len(self.q)
        self.clips=len(table)
        self.windows=window_indices(torch.arange(self.n,device=device),self.last)

    def observe(self,q,v,i,previous,cap):
        x,du=features(q,v,self.q[i],self.v[i],self.gain[i],self.plan[self.windows[i]].flatten(1),
                      previous,self.span,cap)
        return x,self.base[i]+du


def training_goals(args):
    records=select_entries(args.manifest,args.hand)
    for path,row in records:
        # Use only the motion-fit arrays, including unsolved teacher suffixes.
        with np.load(path) as f:
            plan={k:f['fit_'+k] for k in ('q','v','load','tau')}
        plan['t']=np.arange(row['planned'])*.02
        yield plan


class Courts(Parallel):
    def __init__(self,args):
        import warp as wp
        from .mimic_motor import build
        wp.init()
        self.device=device=torch.device('cuda:0')
        self.worlds=args.worlds
        self.stride=args.substeps
        self.agility=True
        self.momentum=False
        self.cap=args.cap
        self.scale=args.scale
        self.starts=args.starts
        self.speed=args.speed
        self.support=args.support
        self.jitter=args.jitter
        net=restore(args.reflex,args.hand)
        self.motion=g=Goals(build(args.hand),training_goals(args),net,args.feed,args.feedback,device)
        idx=torch.arange(g.n,device=device)
        self.valid=idx[idx+12<=g.last]
        self.begins=idx[(idx==g.first)&(idx+12<=g.last)]
        fast=idx[(g.v[:,:2].norm(dim=1)>2.2)|(g.feet[:,:,2].amin(1)>.11)]
        self.fast=torch.maximum(fast-15,g.first[fast])
        if not len(self.fast) or not len(self.begins):
            raise ValueError('Bank has no active recovery targets')
        m,d,w=build(args.hand,.02/self.stride)
        if not args.native_bed:
            m.geom('near/strings').solref[:]=[.014,.95]
        m.opt.iterations=60
        m.opt.tolerance=1.e-6
        self.capture_physics(m,d,w)
        if self.support:
            self.body_axes=wp.to_torch(self.data.xmat)[:,m.body('near/torso_link').id,:,2]
        self.reset(self.age==0)

    @torch.no_grad()
    def reset(self,mask):
        g=self.motion
        def draw(items):
            return items[torch.randint(len(items),(self.worlds,),device=self.device)]
        p=torch.rand(self.worlds,device=self.device)
        i=torch.where(p<self.starts,draw(self.begins),draw(self.valid))
        i=torch.where(p>1.-self.speed,draw(self.fast),i)
        v=g.v[i]
        if self.jitter:
            v[:,:2]+=torch.randn_like(v[:,:2])*self.jitter
        self.frame=torch.where(mask,i,self.frame)
        self.age=torch.where(mask,0,self.age)
        self.q.copy_(torch.where(mask[:,None],g.q[i],self.q))
        self.v.copy_(torch.where(mask[:,None],v,self.v))
        for a in self.clear:
            a.masked_fill_(mask.reshape(-1,*[1]*(a.ndim-1)),0.)
        self.last=torch.where(mask[:,None],0.,self.last)

    def observe(self):
        return self.motion.observe(self.q,self.v,self.frame,self.last,self.cap)

    @torch.no_grad()
    def step(self,u,base):
        import warp as wp
        g=self.motion
        self.ctrl[:,self.act]=effort(base,u,g.span,self.scale)
        wp.capture_launch(self.graph,stream=self.stream)
        self.frame=self.frame+1
        self.age=self.age+1
        k=self.frame
        foot=self.geom_pos[:,self.capsules].mean(2)
        z=u.tanh()
        reward,fall,stats=quality(self.q,self.v,g.q[k],g.v[k],foot,g.feet[k],
                                  self.spot,g.tip[k],self.axis,g.axis[k],z,self.last)
        if self.support:
            from .motor_support import credit
            from .motor_ppo import foot_state
            sole=foot_state(self.geom_pos,self.geom_rot,self.capsules,self.size)[:,:2]
            bonus=credit(self.q,self.v,g.q[k],g.v[k],foot,g.feet[k],g.load[k],sole,
                         self.body_axes,g.up[k])
            reward=torch.where(fall,reward,reward+self.support*bonus)
            stats[:,0]=reward
        self.last=z
        done=fall|(k>=g.last[k])
        faults=((self.overflow&self.mask)!=0)
        output=torch.cat([stats.mean(0),torch.stack([self.age.float().mean(),
                          (self.overflow!=0).float().sum(),faults.float().sum()])])
        self.reset(done)
        return reward,done,output

def train(args,stop):
    if (args.starts<0. or args.speed<0. or args.starts+args.speed>1. or not 0.<=args.support<=4. or
            not 0.<args.scale<=2. or not 0.<args.cap<=1.2 or args.jitter<0.
            or min(args.substeps,args.horizon,args.epochs,args.every,args.iterations,args.batch)<1):
        raise ValueError('Invalid exercise settings')
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    args.out.mkdir(exist_ok=False,parents=True)
    env=Courts(args)
    device=env.device
    obs,base=env.observe()
    cfg=json.loads(json.dumps(vars(args),default=str))
    cfg.update(inputs=obs.shape[1],clips=env.motion.clips,frames=env.motion.n,
               reflex_hash=sha256(args.reflex.read_bytes()).hexdigest(),
               bank_hash=sha256(args.manifest.read_bytes()).hexdigest())
    net=agent(cfg).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=args.lr,fused=True)
    initial=0
    if args.resume:
        checkpoint=torch.load(args.resume,weights_only=True,map_location=device)
        for key in ('reflex_hash','hand','inputs','width','worlds','horizon'):
            if cfg[key]!=checkpoint['config'][key]:
                raise ValueError(f'Incompatible {key} for continuation')
        net.load_state_dict(checkpoint['policy'])
        opt.load_state_dict(checkpoint['optim'])
        initial=checkpoint['iteration']
        torch.cuda.set_rng_state(checkpoint['rng'].cpu())
    cfg['initial']=initial
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    t=monotonic()
    lr=args.lr
    count=args.worlds*args.horizon
    for j in range(1,args.iterations+1):
        i=initial+j
        log=[]
        with torch.no_grad():
            for _ in range(args.horizon):
                mu,std,value=net(obs)
                u=mu+torch.randn_like(mu)*std
                prob=log_probability(u,mu,std)
                r,done,stats=env.step(u,base)
                log.append((obs,u,prob,value,r,done,stats))
                obs,base=env.observe()
            X,U,P,V,R,D,s=(torch.stack(a) for a in zip(*log))
            if s[:,-1].any() or not s.isfinite().all():
                raise RuntimeError(f'Invalid Warp transition {s.mean(0)}')
            gae=advantage(R,V,D,net(obs)[2],gamma=args.gamma)
        opt.param_groups[0]['lr']=lr
        stats=update(net,opt,X.flatten(0,1),U.flatten(0,1),P.flatten(),V.flatten(),
                     gae.flatten(),args.epochs,args.batch,args.kl*1.7)
        if j==1 or j%args.log==0 or j==args.iterations or stop.requested:
            metrics=s.mean(0).tolist()
            elapsed=monotonic()-t
            names=('reward','fall','xy','height','rotation','tip','axis','feet','speed','fast',
                   'matched','along','desired','age','warnings','overflow')
            row=dict(iteration=i,decisions=i*count,sps=int(j*count/elapsed),elapsed_s=elapsed,
                     lr=lr,**dict(zip(names,metrics,strict=True)),**stats)
            row['match_rate']=row['matched']/max(row['fast'],1.e-9)
            row['along_ratio']=row['along']/max(row['desired'],1.e-9)
            line=json.dumps(row,allow_nan=False)
            print(line,flush=True)
            with (args.out/'train.jsonl').open('a')as f:
                print(line,file=f)
        if not i%args.every or j==args.iterations or stop.requested:
            path=args.out/f'drive_{i:05d}.pt'
            temp=path.with_suffix('.tmp')
            torch.save(dict(iteration=i,config=cfg,policy=net.state_dict(),
                            optim=opt.state_dict(),rng=torch.cuda.get_rng_state()),temp)
            temp.replace(path)
            if stop.requested:
                raise SystemExit(128+stop.reason)
        if stats['kl']>args.kl*1.38:
            lr=max(args.lr*.13,lr*.82)
        elif stats['kl']<args.kl*.67:
            lr=min(args.lr*1.3,lr*1.09)


def main():
    from .motor_ppo import SaveOnStop
    p=argparse.ArgumentParser(description=__doc__)
    for path in ('reflex','manifest','out'):
        p.add_argument('--'+path,type=Path,required=True)
    p.add_argument('--hand',choices=('left','right'),required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--native-bed',action='store_true')
    for name,value in dict(seed=96743,worlds=4096,iterations=1800,horizon=32,substeps=14,
                           every=150,log=5,epochs=4,batch=8192,width=384).items():
        p.add_argument('--'+name,type=int,default=value)
    for name,value in dict(lr=.00056,std=-1.52,kl=.016,gamma=.985,scale=.665,cap=.42,
                           starts=.17,speed=.26,jitter=.095,feed=1.,feedback=.73,support=0.).items():
        p.add_argument('--'+name,type=float,default=value)
    with SaveOnStop()as stop:
        train(p.parse_args(),stop)


if __name__=='__main__':
    main()
