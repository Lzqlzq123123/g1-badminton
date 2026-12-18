"""A post-serve retreat driven only by the 29 G1 motors.

Re-use the footfall sequence of a front-to-midcourt return. Remove its
stroke and solve for arm balance and ground loads from the service follow-
through. The original service stays intact through launch. During a point
only the future motor reference changes. Balance and actual stepping remain
subject to the observed state, contact dynamics and racket recoil.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def route(serve,step):
    start=np.asarray(serve['home'])
    delta=start-np.asarray(step['home'])
    end=delta+np.asarray(step['finish_home'])
    if (any(serve[k]!=step[k] for k in ('hand','side')) or
            np.linalg.norm(delta)>.081 or not 0.<abs(start[0])<2.4 or
            not 3.<abs(end[0])<5. or not end[0]*start[0]>0. or not abs(end[1])<1.5):
        raise ValueError('Expected a matching front to midcourt run')
    return end


def check(original,trial,cut,end):
    for key in ('t','q','v','warm','hits','ctrl','K','recoil'):
        stop=cut+int(key in ('t','q','v','warm'))
        if (len(trial[key])<stop or not np.array_equal(trial[key][:stop],original[key][:stop])
                or not np.isfinite(trial[key]).all()):
            raise ValueError('Service prefix changed or trajectory diverged')
    if np.any(trial['hits'][cut:]) or np.any(trial['recoil'][cut:]):
        raise ValueError('Unexpected stroke in service follow-through')
    gap=float(np.linalg.norm(trial['q'][-1,:2]-end))
    speed=float(np.linalg.norm(trial['v'][-1,:3]))
    if gap>.087 or speed>.29:
        raise ValueError(f'Incomplete recovery (gap={gap:.4f}, speed={speed:.4f})')
    return gap,speed


def reserve(p,data,args,end):
    from .g1_transition import overlap_table
    finish=np.asarray(end)
    if (finish.shape!=(2,) or not np.any(np.linalg.norm(p.starts-finish,axis=1)<1.e-6)
            or not np.linalg.norm(data['q'][-1,:2]-finish)<.087):
        raise ValueError('No compatible receiving stance after service')
    if args.overlap:
        # The last row represents the initial turn. A service can give
        # way to an approach if their projected positions are compatible.
        p.overlap[-1]=overlap_table([data,*p.book],args.lead,args.overlap,
                                     args.projection_limit)[0,1:]
    p.stance=finish
    p.nom[p.free:,:2]=finish


def retreat(m,source,step,cut,ready,finish,ticks,arm,release=0):
    import mujoco
    from scipy.interpolate import CubicSpline
    from .g1_fit import Target
    if not 82<=ticks<=200 or cut+12>=len(source['t']) or not 0.<=arm<=.8:
        raise ValueError('Invalid recovery length, cut or arm blend')
    t=np.linspace(0.,1.,ticks+1)
    # A smooth acceleration with a short two-foot plant before the
    # push. Accelerate the slow preparation of a longer net return.
    old=np.linspace(0.,1.,len(step['q']))
    def sample(key):
        return CubicSpline(old,step[key],axis=0)(t)
    goal=Target.constant(ready,len(t))
    q=sample('q')
    q[:,:2]+=ready[:2]-step['q'][0,:2]
    on=np.clip(sample('on'),0.,1200.)
    load=sample('load')
    # Do not request a second stroke during recovery. Keep a fraction
    # of the natural counter-motion and match the actual serving arm.
    q[:,22:]=ready[22:]+arm*(q[:,22:]-ready[22:])
    if q[0,3:7]@ready[3:7]<0.:
        q[:,3:7]*=-1.
    if finish[3:7]@q[-1,3:7]<0.:
        finish=finish.copy()
        finish[3:7]*=-1.
    b=12
    w=(.5-.5*np.cos(np.linspace(0.,np.pi,b)))[:,None]
    if release:
        if not 24<=release<=min(len(q)-b,len(source['q'])-cut):
            raise ValueError('Need a complete serving-arm recovery')
        # The legs may initiate the run while the wrist and shoulder
        # finish their service motion. Keep the first six samples including
        # the measured entry velocity coherent before changing support.
        def blend(span):
            u=np.clip((np.arange(release)-5.)/(span-6.),0.,1.)
            return (.5-.5*np.cos(np.pi*u))[:,None]
        mix=np.column_stack([np.repeat(blend(16),19,axis=1),
                             np.repeat(blend(release),17,axis=1)])
        q[:release]=source['q'][cut:cut+release]*(1.-mix)+mix*q[:release]
    else:
        q[:b]=source['q'][cut:cut+b]*(1.-w)+w*q[:b]
    q[-b:]=q[-b:]*(1.-w)+w*finish
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    goal.on[:]=on
    goal.q[:]=q
    for j in range(1,len(q)-1):
        mujoco.mj_differentiatePos(m,goal.v[j],.02,q[j-1],q[j+1])
    goal.v[0]=source['v'][cut]
    goal.stride=.42
    return goal,dict(q=q,load=load)


def settle(plan,stop,extra):
    """Give the forward optimizer time to brake at a double support."""
    if not 0<=extra<=60:
        raise ValueError('Invalid duration of final plant')
    out=dict(t=np.r_[plan['t'],plan['t'][-1]+.01*np.arange(1,extra+1)],
             q=np.vstack((plan['q'],np.tile(stop,(extra,1)))))
    for key in ('hits','v','tau'):
        out[key]=np.pad(plan[key],((0,extra),(0,0)))
    return out


def solve(args):
    from .g1_skills import equilibrium
    from .g1_fit import Solver,optimize
    from .g1_ddp import Model,Objective,BodyCost,run
    from .g1_calibrate import fit
    from .mimic_motor import build
    doc=json.loads((args.serve/'metrics.json').read_text())
    origin=json.loads((args.step/'metrics.json').read_text())
    end=route(doc,origin)
    cut=doc['lead']+args.delay
    if not 4<=args.delay<=38:
        raise ValueError('Cut after the service contact and before settling')
    args.out.mkdir(parents=True,exist_ok=False)
    m,_,motor=build(doc['hand'])
    sim=Model(m,motor,args.threads)
    ready,command=equilibrium(m,motor,doc['hand'],doc['home'])
    stop,_=equilibrium(m,motor,doc['hand'],end)
    with np.load(args.serve/'control.npz') as f:
        prior=dict(f)
    with np.load(args.step.with_suffix('.npz')) as seed:
        target,init=retreat(m,prior,seed,cut,ready,stop,args.ticks,args.arm,args.release)
    result,progress=optimize(Solver(m,motor,args.threads),target,args.iterations,
                            [.023,.047,.083,.14,.244,.42,.72,1.17,1.72,2.38],
                            init=init,verbose=24,pinned=5 if args.release else 2,
                            fix_load=False,terminal=8,release=.52)
    np.savez_compressed(args.out/'recovery.npz',t=target.t,hits=target.hits,
                        desired=target.q,desired_v=target.v,on=target.on,**result)
    plan=dict(t=np.r_[prior['t'][:cut+1],prior['t'][cut]+target.t[1:]],
              hits=np.vstack((prior['hits'][:cut+1],target.hits[1:])),
              tau=np.vstack((np.zeros((cut,35)),result['tau'])))
    for key in ('q','v'):
        plan[key]=np.vstack((prior[key][:cut+1],result[key][1:]))
    if args.settle:
        plan=settle(plan,stop,args.settle)
    obj=Objective(sim,plan,effort=.246,terminal=24.,racket=0.,pose=1.38,rate=1.16)
    obj.U[:cut]=prior['ctrl'][:cut]
    obj.recoil[:cut]=prior['recoil'][:cut]
    obj.body_cost=BodyCost(sim,2.36,1.21,2.32,.51,rim=.105,limb=.046,shaft=2.4)
    extra=args.settle
    a=np.r_[.5-.5*np.cos(np.linspace(0.,np.pi,24)),np.ones(extra)][:,None]
    n=len(a)
    obj.X[-n:]=obj.X[-n:]*(1.-a)+a*np.r_[stop,np.zeros(35)]
    obj.X[-n:,3:7]/=np.linalg.norm(obj.X[-n:,3:7],axis=1,keepdims=True)
    obj.U[-n:]=obj.U[-n:]*(1.-a)+a*command
    obj.U[cut:],gain,defect=fit(sim,obj.X[cut:,:36],obj.X[cut:,36:],obj.U[cut:],7)
    full_gain=np.concatenate((prior['K'][:cut],gain))
    trial,history=run(obj,commit=9,log=3,prior=prior,until=prior['t'][cut],horizon=args.horizon,
                      initial_gain=full_gain,loops=args.loops,reg=.72,carry=True,close_gaps=1)
    if len(trial['t'])!=len(plan['t']):
        raise ValueError('Unstable exit')
    gap,speed=check(prior,trial,cut,end)
    doc.update(finish_home=end.tolist(),follow=len(trial['ctrl'])-doc['lead'],
               exit=dict(source=str(args.serve),step=str(args.step),cut=cut,gap=gap,speed=speed,
                         options=vars(args),inverse=progress,defect=defect,forward=history))
    np.savez_compressed(args.out/'control.npz',**trial,standing=command,rest_gain=prior['rest_gain'])
    (args.out/'metrics.json').write_text(json.dumps(doc,default=str,allow_nan=False,indent=2))
    print('arrival',end,gap,speed,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('serve','step','out'):
        p.add_argument('--'+key,type=Path,required=True)
    for key,val in dict(ticks=113,delay=7,horizon=68,iterations=202,loops=8,threads=1,release=0).items():
        p.add_argument('--'+key,type=int,default=val)
    p.add_argument('--arm',type=float,default=.22)
    p.add_argument('--settle',type=int,default=0)
    solve(p.parse_args())


if __name__=='__main__':
    main()
