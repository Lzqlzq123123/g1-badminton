"""Learn local whole-body correction laws shared across video segments.

The policy consumes a short window from the independent dynamics fit. It
outputs a correction to inverse dynamics and a matrix multiplying 70 *live*
position and velocity errors. Matrix supervision comes from training clips
only. There is no point number, absolute court position or phase as input.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from .motor_plan import check_plan,drive_seed,split_side


OFFSETS=(-3,-1,0,1,3,7,13)
# Typical perturbations around a feasible pose, in SI units and radians.
RADIUS=np.r_[[.023,.023,.011,.036,.036,.06],[.051]*12,[.05]*3,[.082]*14,
             [.165,.165,.108,.36,.36,.45],[.64]*12,[.75]*3,[.97]*14]


def limits(m,w):
    return m.actuator_forcerange[w.a,1]/m.actuator_gainprm[w.a,0]


def attitude(q):
    return Rotation.from_quat(q[:,3:7],scalar_first=True)


def tangent(q,v,a,b):
    rel=attitude(q).inv()*attitude(a)
    return np.column_stack([a[:,:3]-q[:,:3],rel.as_rotvec(),a[:,7:]-q[:,7:],b-v])


def encode_gains(gain,error,rot,span):
    """Express linear translation and world velocity error in the target pelvis."""
    g=gain.astype(np.float64,copy=True)
    x=error.astype(np.float64,copy=True)
    for s in (slice(0,3),slice(35,38)):
        g[:,:,s]=g[:,:,s]@rot
        x[:,s]=np.einsum('nij,ni->nj',rot,x[:,s])
    return g*RADIUS/span[:,None],x/RADIUS


def decode_gains(g,rot,span):
    k=g*span[:,None]/RADIUS
    for s in (slice(0,3),slice(35,38)):
        k[:,:,s]=k[:,:,s]@rot.transpose(0,2,1)
    return k


def plan_features(plan,force):
    q,v,load=plan['q'],plan['v'],plan['load']
    rot=attitude(q).as_matrix()
    speed=np.einsum('nij,ni->nj',rot,v[:,:3])
    # Per-capsule target ground reaction vectors preserve both which foot
    # carries the load and whether its heel or forefoot is about to lift.
    reaction=load.reshape(len(q),8,3)@rot
    tau=plan['tau'][:,6:].copy()
    tau[0]=tau[1]
    tau[-1]=tau[-2]
    f=np.c_[(q[:,2]-.72)*6.,rot[:,2],q[:,7:],speed*.54,v[:,3:6]*.36,
            v[:,6:]*.18,reaction.reshape(len(q),-1)/82.,tau/force*2.]
    return f.clip(-6.,6.).astype('f')


def context(x):
    idx=np.arange(len(x)-1)[:,None]+np.asarray(OFFSETS)
    return x[idx.clip(0,len(x)-1)].reshape(len(idx),-1)


class Reflex(nn.Module):
    def __init__(self,inputs,width=512,depth=3):
        super().__init__()
        self.register_buffer('mu',torch.zeros(inputs))
        self.register_buffer('sigma',torch.ones(inputs))
        self.register_buffer('prior',torch.zeros(29,70))
        body=[]
        for i in range(depth):
            body.extend([nn.Linear(inputs if not i else width,width),nn.SiLU()])
        self.body=nn.Sequential(*body)
        self.bias=nn.Linear(width,29)
        self.gain=nn.Linear(width,29*70)

    @torch.no_grad()
    def calibrate(self,x,g):
        self.mu.copy_(x.mean(0))
        self.sigma.copy_(x.std(0).clamp_min(.077))
        self.prior.copy_(g.clamp(-.33,.33).mean(0))

    def forward(self,x):
        h=self.body(((x-self.mu)/self.sigma).clamp(-5.,5.))
        return .12*self.bias(h),self.prior+.028*self.gain(h).unflatten(-1,(29,70))


def imitation_loss(bias,gain,target,teacher,delta,gain_weight=1.,align=.62):
    """Fit both the feedback derivative and correction at the expert's pose."""
    diff=gain-teacher
    expected=(gain@delta.unsqueeze(-1)).squeeze(-1)
    # Changes of foot contact can cause discontinuous feedback. Limit their
    # influence so isolated Jacobian spikes cannot erase a whole minibatch.
    e=bias+expected-target
    gain_loss=(diff.square().clamp_max(8.)/(1.+(diff/.125).square())).sum(-1).mean()
    ctrl_loss=(e.square()/(1.+(e/.24).square())).mean()
    small=bias.square().mean()
    loss=100.*(gain_weight*gain_loss+align*ctrl_loss+.037*small)
    stats=torch.stack([gain_loss,ctrl_loss,small]).detach().sqrt()
    return loss,stats


def select_entries(manifest,hand):
    entries=[]
    seen=set()
    for item in json.loads(manifest.read_text())['entries']:
        path=Path(item['path'])
        row=json.loads(path.with_suffix('.json').read_text())
        if row['hand']!=hand or row['split']!='train' or row['clip'] in seen:
            raise ValueError('Training requires unique matching training records only')
        clip=row['clip']
        stem=f'point_{clip:03d}'
        meta=json.loads((Path(row['bank'])/(stem+'.json')).read_text())
        side=split_side(meta,'train',hand)
        source=Path(row['bank'])/path.name
        if (path.stem!=stem+'_'+side or row['side']!=side or item['clip']!=clip
                or sha256(path.read_bytes()).hexdigest()!=item['sha256']
                or sha256(source.read_bytes()).hexdigest()!=row['sha256']):
            raise ValueError(f'Mismatched teacher or motion file {path}')
        seen.add(clip)
        entries.append((path,row))
    if not entries:
        raise ValueError('No physics demonstrations')
    return entries


def tensors(path,row,m,w):
    from .motor_distill import load_teacher
    with np.load(path) as f:
        p={k:f['fit_'+k]for k in ('q','v','load','tau')}
    n=row['planned']
    p['t']=np.arange(n)*.02
    check_plan(p,n)
    data,_=load_teacher(path,0,n)
    q,v,u,k,idx,_=data
    x=context(plan_features(p,m.actuator_forcerange[w.a,1]))[idx]
    dx=tangent(p['q'][idx],p['v'][idx],q,v)
    rot=attitude(p['q'][idx]).as_matrix()
    span=limits(m,w)
    gain,delta=encode_gains(k,dx,rot,span)
    target=(u-drive_seed(p,m,w)[idx])/span
    speed=np.linalg.norm(v[:,:2],axis=1)
    return [np.asarray(a,dtype='f')for a in (x,target,gain,delta,speed)]


def dataset(manifest,hand,device):
    from .mimic_motor import build
    m,_,w=build(hand)
    records=select_entries(manifest,hand)
    pieces=[tensors(path,row,m,w)for path,row in records]
    return tuple(torch.as_tensor(np.concatenate(rows),device=device)
                 for rows in zip(*pieces,strict=True)),len(records)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    device=torch.device(args.device)
    args.out.mkdir(exist_ok=False,parents=True)
    data,clips=dataset(args.manifest,args.hand,device)
    x,u,k,dx,speed=data
    fast=torch.nonzero(speed>2.1).flatten()
    cfg=json.loads(json.dumps(vars(args),default=str))
    cfg.update(inputs=x.shape[1],clips=clips,frames=len(x),fast=len(fast),
               manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest())
    print('data',args.hand,clips,len(x),len(fast),flush=True)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    net=Reflex(x.shape[1],args.width,args.depth).to(device)
    net.calibrate(x,k)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,fused=device.type=='cuda')
    start=monotonic()
    logs=[]
    for step in range(1,args.steps+1):
        a=step/args.steps
        lr=float(args.lr*(.09+.91*np.cos(.5*np.pi*a)**2))
        opt.param_groups[0]['lr']=lr
        ix=torch.randint(len(x),(args.batch,),device=device)
        b=round(args.batch*args.fast)
        if len(fast) and b:
            ix[:b]=fast[torch.randint(len(fast),(b,),device=device)]
        bias,gain=net(x[ix])
        loss,stat=imitation_loss(bias,gain,u[ix],k[ix],dx[ix],args.gain,args.align)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        logs.append(torch.cat([loss.detach().view(1),stat]))
        if step==1 or not step%200 or step==args.steps:
            vals=torch.stack(logs).mean(0).tolist()
            logs=[]
            r=dict(step=step,elapsed_s=monotonic()-start,lr=float(lr),
                   **dict(zip(('loss','gain','act','bias'),vals,strict=True)))
            line=json.dumps(r,allow_nan=False)
            print(line,flush=True)
            with (args.out/'train.jsonl').open('a') as f:
                print(line,file=f)
        if not step%args.every or step==args.steps:
            name=args.out/f'reflex_{step:05d}.pt'
            tmp=name.with_suffix('.tmp')
            torch.save(dict(config=cfg,step=step,policy=net.state_dict(),optim=opt.state_dict(),
                            rng=(torch.cuda.get_rng_state()if device.type=='cuda'else torch.get_rng_state())),tmp)
            tmp.replace(name)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--hand',choices=('left','right'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--width',type=int,default=512)
    p.add_argument('--depth',type=int,default=3)
    p.add_argument('--steps',type=int,default=6600)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--gain',type=float,default=1.)
    p.add_argument('--align',type=float,default=.62)
    p.add_argument('--fast',type=float,default=.15)
    p.add_argument('--seed',type=int,default=1723)
    p.add_argument('--every',type=int,default=1650)
    train(p.parse_args())


if __name__=='__main__':
    main()
