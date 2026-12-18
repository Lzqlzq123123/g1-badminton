"""Brake and recover with the same motors after an imitation point.

Fit the last few steps after the last swing. Refuse to splice in a new
simulation state. Only a *controller* is appended. At execution all free
coordinates, velocities, contacts and warm starts continue without a reset.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def join(prior,tail):
    t=prior['t']
    n=int(np.searchsorted(t,tail['t'][0]))
    if (n==0 or n>=len(t) or t[n]!=tail['t'][0] or not np.all(np.diff(tail['t'])>0.)
            or prior['hits'][n:,0].any() or prior['recoil'][n:].any()
            or tail['hits'][:,0].any() or tail['recoil'].any()):
        raise ValueError('Recovery must begin after all strokes at an existing control time')
    for field in ('q','v','warm'):
        if not np.array_equal(prior[field][n],tail[field][0]):
            raise ValueError('Inconsistent transition state '+field)
    result={}
    for field in ('t','q','v','ctrl','K','warm','hits','steps','recoil'):
        states=field in ('t','q','v','warm','hits')
        if len(tail[field])!=len(tail['t'])-int(not states):
            raise ValueError('Invalid recovery shape '+field)
        result[field]=np.concatenate([prior[field][:n],tail[field]])
    return result


def decelerate(t,on,start,speed):
    """Suggest one additional step for a moving player, then double stance."""
    k=int(np.searchsorted(t,start,side='right'))-1
    if k<0 or t[-1]-t[k]<.78 or speed<0.:
        raise ValueError('Insufficient braking interval')
    base=int(np.argmax(on[k]))
    load=on.copy()
    sec=t-t[k]
    load[sec>0.]=168.
    if speed>1.:
        load[(sec>0.)&(sec<.176)]=np.eye(2)[base]*336.
        load[(sec>.246)&(sec<.507)]=np.eye(2)[1-base]*336.
    return load


def target(model,prior,start,cut,duration,left):
    import mujoco
    from .g1_fit import Target,recover_pose
    from .motor_assay import render_pose
    m=model.m
    d=mujoco.MjData(m)
    cut=min(len(prior['t'])-1,cut)
    if cut-start<4 or start<1 or prior['hits'][start:,0].any():
        raise ValueError('Expected a post-impact deceleration segment')
    sl=slice(start,cut+1)
    q=prior['q'][sl]
    t=prior['t'][sl]
    x=render_pose(q)
    dx=np.gradient(x,t,axis=0)
    dx[:,:3]=prior['v'][sl,:3]
    dx[:,6:]=prior['v'][sl,6:]
    on=[]
    for pose in q:
        d.qpos[:]=pose
        mujoco.mj_fwdPosition(m,d)
        f=model.mot.sole_clearance(d)
        stance=(f<.011).astype(float)
        on.append(stance*336./max(1.,stance.sum()))
    on=np.array(on)
    if not on[-1].any():
        on[-1,np.argmin(f)]=336.
    anchor=t[-1]
    extend=np.arange(1,round(duration/.01)+1)*.01
    t=np.r_[t,anchor+extend]
    def pad(z):
        return np.pad(z,((0,len(extend)),(0,0)),mode='edge')
    path,vel,_=recover_pose(t,pad(x),pad(dx),pad(on),anchor,left)
    # Slow into the base of support, allowing natural forward travel.
    speed=np.linalg.norm(dx[-1,:2])
    if speed>1.:
        sec=np.maximum(0.,t-anchor)
        distance=.238*(1.-np.exp(-sec/.238))
        path[len(x):,:2]=x[-1,:2]+distance[len(x):,None]*dx[-1,:2].clip(-2.6,2.6)
        vel[len(x):,:2]=np.gradient(path[:,:2],t,axis=0)[len(x):]
    on=decelerate(t,pad(on),anchor,speed)
    rot=Rotation.from_euler('xyz',path[:,3:6]).as_quat(scalar_first=True)
    rot[1:]*=np.cumprod(np.where((rot[1:]*rot[:-1]).sum(1)<0.,-1.,1.))[:,None]
    if rot[0]@q[0,3:7]<0.:
        rot=-rot
    goals=np.column_stack([path[:,:3],rot,path[:,6:]])
    goals[:len(q)]=q
    for i in range(1,len(goals)):
        dv=np.empty(35)
        mujoco.mj_differentiatePos(m,dv,t[i]-t[i-1],goals[i-1],goals[i])
        vel[i,3:6]=dv[3:6]
    vel[:len(q)]=prior['v'][sl]
    return Target(t,goals,vel,on,np.zeros((len(t),8)))


def solve(args):
    from .mimic_motor import build
    from .g1_ddp import Model,Objective,BodyCost,run
    from .g1_fit import Solver,optimize
    meta=json.loads((args.plan/'metrics.json').read_text())
    prior=dict(np.load(args.plan/'control.npz'))
    m,_,mot=build(meta['hand'])
    model=Model(m,mot,threads=args.threads)
    start,cut=np.searchsorted(prior['t'],[args.begin,args.cut])
    goal=target(model,prior,start,cut,args.seconds,meta['hand']=='left')
    inv=Solver(m,mot,threads=args.threads)
    fit,_=optimize(inv,goal,args.steps,(.041,.109,.26,.59,1.22,2.45),
                   release=.82,pinned=4,verbose=35)
    obj=Objective(model,dict(fit,t=goal.t,hits=goal.hits),.28,28.,1.,False,1.22,1.16)
    obj.body_cost=BodyCost(model,1.3,1.,1.35,.65,.055)
    # Preserve position, velocity and native acceleration warm starts at
    # the join. The subsequent motor law operates on its own measured error.
    head={k:v[start:] for k,v in prior.items()}
    obj.X[:4]=np.column_stack([head['q'][:4],head['v'][:4]])
    out,hist=run(obj,commit=9,prior=head,until=goal.t[3],horizon=68,loops=7,reg=.9)
    if out['t'][-1]!=goal.t[-1]:
        raise ValueError('Could not find a stable braking step')
    whole=join(prior,out)
    end_speed=float(np.linalg.norm(whole['v'][-1,:3]))
    print('End speed',end_speed,'height',whole['q'][-1,2],flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/'finish.npz',**out)
    doc=dict(config=vars(args),hand=meta['hand'],side=meta['side'],history=hist,
             final_speed_mps=end_speed,original=str(args.plan.resolve()))
    (args.out/'metrics.json').write_text(json.dumps(doc,default=str,indent=2,allow_nan=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--begin',type=float,required=True)
    ap.add_argument('--cut',type=float,required=True)
    ap.add_argument('--seconds',type=float,default=1.37)
    ap.add_argument('--threads',type=int,default=7)
    ap.add_argument('--steps',type=int,default=124)
    solve(ap.parse_args())


if __name__=='__main__':
    main()
