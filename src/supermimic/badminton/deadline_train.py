"""PPO for the motor layer. All step counts refer to acted-on Warp worlds."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from .deadline import Arrival,advantage,log_probability,update

def save(folder,model,opt,iteration,steps,physics,nobs,settings):
    path=folder/f"wbc_{iteration:05d}.pt"
    if path.exists():
        raise FileExistsError(path)
    temp=path.with_suffix(".part")
    gpu=next(model.parameters()).is_cuda
    data=dict(actor_critic=model.state_dict(),optimizer=opt.state_dict(),obs_size=nobs,
        iteration=iteration,decisions=steps,substeps=physics,settings=settings,
        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if gpu else None)
    torch.save(data,temp)
    temp.replace(path)
    return path

def restore(path,model,opt):
    old=torch.load(path,map_location="cpu",weights_only=True)
    model.load_state_dict(old["actor_critic"])
    opt.load_state_dict(old["optimizer"])
    torch.set_rng_state(old['cpu_rng'])
    if old['cuda_rng'] is not None and next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state(old['cuda_rng'])
    return old['iteration'],old['decisions'],old['substeps']

def train(args):
    from .deadline_warp import Court
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    folder=Path(args.out)
    folder.mkdir(parents=True,exist_ok=False)
    env=Court(args.worlds,args.dt,args.hand)
    obs=env.observe()
    model=Arrival(obs.shape[1]).to(env.device)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr,eps=1e-5,fused=True)
    start=0
    if args.resume:
        start,env.control_count,env.physics_count=restore(args.resume,model,opt)
        for group in opt.param_groups:
            group["lr"]=args.lr
    config=dict(**vars(args),device=torch.cuda.get_device_name(),initial_iter=start,
        base_settings={k.name:hashlib.sha256(k.read_bytes()).hexdigest()
                     for k in Path(__file__).parent.glob("deadline*.py")})
    (folder/"config.json").write_text(json.dumps(config,indent=2))
    save(folder,model,opt,start,env.control_count,env.physics_count,obs.shape[1],config)
    t0=time.monotonic()
    lr=args.lr
    for k in range(start+1,start+args.iters+1):
        env.difficulty=min(1.,k/args.ramp)
        batch=[]
        with torch.no_grad():
            for _ in range(args.horizon):
                mu,std,v=model(obs)
                u=mu+std*torch.randn_like(mu)
                log=log_probability(u,mu,std)
                new,r,done,stats=env.advance(u)
                batch.append((obs,u,log,v,r,done,stats))
                obs=new
            x,u,log,v,r,done,stats=[torch.stack(col) for col in zip(*batch,strict=True)]
            bootstrap=model(obs)[2]
            gae=advantage(r,v,done,bootstrap)
        if env.overflows.item() or stats[:,:,13].sum().item() or not torch.isfinite(r).all():
            raise RuntimeError(f'Invalid physics or contact capacity {env.overflows.item()}')
        scores=update(model,opt,x.flatten(0,1),u.flatten(0,1),log.flatten(),v.flatten(),gae.flatten(),
                      epochs=args.epochs,batch_size=args.batch)
        if scores["kl"]>.022:
            lr=max(lr*.72,args.lr*.08)
        elif scores["kl"]<.007:
            lr=min(args.lr*1.65,lr*1.10)
        for g in opt.param_groups:
            g["lr"]=lr
        a=stats.sum((0,1)).tolist()
        n=x.shape[0]*x.shape[1]
        record=dict(iteration=k,worlds=env.n,decisions=env.control_count,substeps=env.physics_count,
                    wall_s=time.monotonic()-t0,dt=args.dt,lr=lr,curriculum=env.difficulty,
                    reward=r.mean().item(),fall_count=int(a[2]),attempts=int(a[0]),arrivals=int(a[1]),
                    miss_m=a[3]/max(1,a[0]),long=int(a[7]),long_ok=int(a[8]),
                    reverse=int(a[9]),reverse_ok=int(a[10]),speed=a[4]/n,
                    slip_proxy=a[5]/n,up=a[6]/n,vy_command=a[11]/n,
                    motor_residual=a[12]/n,**scores)
        if (k-start)==1 or k%args.every==0 or k==start+args.iters:
            save(folder,model,opt,k,env.control_count,env.physics_count,obs.shape[1],config)
        line=json.dumps(record,allow_nan=False)
        with (folder/'steps.jsonl').open('a') as f:
            print(line,file=f)
        print(line,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--resume')
    p.add_argument('--hand',choices=('left','right'),default='right')
    p.add_argument('--worlds',type=int,default=4096)
    p.add_argument('--seed',type=int,default=261216)
    p.add_argument('--horizon',type=int,default=32)
    p.add_argument('--iters',type=int,default=400)
    p.add_argument('--ramp',type=int,default=150)
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--lr',type=float,default=4.e-4)
    p.add_argument('--dt',type=float,default=.002)
    p.add_argument('--every',type=int,default=10)
    train(p.parse_args())

if __name__=="__main__":
    main()
