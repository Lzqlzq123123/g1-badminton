"""Solve a feedback transition from a moving service recovery to a return.

The seed is a target for an offline optimization only. Neither the blend nor
the simulated post-serve state is substituted into a live robot. At run time
a selection must follow an observed return, before the new start time.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


def seed(serve,step,delta,cut,hit,ramp):
    """Combine two known tasks on their original actuator time grid."""
    from .g1_transition import blend
    launch,=np.flatnonzero(serve['hits'][:,0])
    lead,=np.flatnonzero(step['hits'][:,0])
    start=hit-int(lead)
    stop=start+ramp
    if (not launch+4<=cut<=start or ramp<4 or stop>len(serve['ctrl'])
            or ramp+20>=lead or np.shape(delta)!=(2,) or not np.isfinite(delta).all()
            or any(not np.all(a['steps']==20) for a in (serve,step))):
        raise ValueError('Transition would overlap a contact or change the clock')
    keys=('q','v','ctrl','K')
    out={k:np.concatenate((serve[k][:start],step[k])) for k in (*keys,'hits','recoil','steps')}
    out['t']=np.r_[serve['t'][:start],serve['t'][start]+step['t']]
    if not np.allclose(np.diff(out['t']),.01,atol=1.e-12,rtol=0.):
        raise ValueError('Invalid actuator time grid')
    out['q'][start:,:2]+=delta
    out['hits'][hit,1:3]+=delta
    old=tuple(serve[k][start:stop] for k in keys)
    new=tuple(out[k][start:stop] for k in keys)
    for k,x in zip(keys,blend(old,new),strict=True):
        out[k][start:stop]=x
    return out


@dataclass
class Reply:
    name: str
    stroke: int
    start: int
    hit: int
    origin: int
    plan: dict

    def reserve(self,p):
        """Write future commands and reference states only, never plant state."""
        lo=self.origin+self.start
        end=len(self.plan['ctrl'])-self.origin
        if (p.last_stroke!=-1 or self.start<p.step or end>=len(p.u)
                or not p.available()[self.stroke] or not self.start<self.hit<end):
            raise ValueError('Incompatible post-service reception')
        for name,dest in (('q',p.nom),('v',p.speed),('ctrl',p.u),('K',p.K),
                          ('hits',p.plan['hits']),('recoil',p.plan['recoil'])):
            dest[self.start:end]=self.plan[name][lo:self.origin+end]
        p.saved=max(0,p.free-self.start)
        p.last_stroke=self.stroke
        p.free=end
        p.changed_stance=not np.allclose(p.stance,p.finishes[self.stroke],atol=1.e-7,rtol=0.)
        if p.changed_stance:
            p.stance=p.finishes[self.stroke].copy()
            p.nom[end:,:2]=p.stance
        return self.start


def load(folder,player,serve,origin,original):
    info=json.loads((folder/'metrics.json').read_text())
    cfg=info['config']
    if Path(cfg['serve']).resolve()!=serve.resolve():
        return None
    role=player.names.index(info['role'])
    i=cfg['start']+origin
    j=cfg['hit']+origin
    plan=dict(np.load(folder/'control.npz'))
    if (info['hand']!=player.hand or info['side']!=player.side or info['origin']!=origin
            or not origin<i<j<len(plan['ctrl']) or not np.all(plan['steps']==20)
            or not np.array_equal(np.flatnonzero(plan['hits'][i:,0]),[j-i])
            or not np.allclose(plan['hits'][j,1:4],player.points[role],atol=1.e-8,rtol=0.)
            or not np.allclose(plan['q'][-1,:2],player.finishes[role],atol=.09,rtol=0.)):
        raise ValueError('Mismatched reception role')
    for name in ('q','v','ctrl','K','warm','hits','recoil'):
        n=i+int(name in ('q','v','warm'))
        if not np.array_equal(plan[name][:n],original[name][:n]) or not np.isfinite(plan[name]).all():
            raise ValueError('A response must start with the original service')
    return Reply(folder.name,role,cfg['start'],cfg['hit'],origin,plan)


def pick(player,now,state,reach):
    """Score pre-solved transitions against the current free shuttle flight."""
    from .video_pair import Air
    state=np.asarray(state)
    if player.last_stroke!=-1 or state[2]<=.013 or abs(state[3])<1.e-6:
        return None
    flight=Air(now,state[:3],state[3:])
    deadline,_=flight.fault()
    best=None
    for r in player.replies:
        t=.01*r.hit
        if (max(now,.01*player.step)>r.start*.01+1.e-10 or t>=deadline
                or not player.available()[r.stroke]):
            continue
        target=r.plan['hits'][r.hit+r.origin,1:4]
        if target[0]*state[3]<=0.:
            continue
        predicted=flight.state(t)
        error=float(np.linalg.norm(target-predicted[:3]))
        if error<reach and (best is None or error<best[0][0]):
            best=((error,r.hit,r.stroke,predicted),r)
    return best


def braking(prior,hit,extra,pose,stand,gain):
    """Extend the offline goal with a double-support deceleration period."""
    if (not 1<=extra<=60 or hit!=np.flatnonzero(prior['hits'][:,0])[-1]
            or len(prior['ctrl'])-hit<50):
        raise ValueError('Need a full two-contact trajectory before braking')
    target=dict(q=pose,v=np.zeros(35),warm=np.zeros(35),hits=np.zeros(8),
                ctrl=stand,K=gain,steps=20,recoil=np.zeros(35))
    out={k:np.concatenate([prior[k],np.broadcast_to(v,(extra,*np.shape(v)))])
         for k,v in target.items()}
    out['t']=np.r_[prior['t'],prior['t'][-1]+.01*np.arange(1,extra+1)]
    return out


def solve(args):
    import mujoco
    from .g1_ddp import Model,BodyCost,refine_prior,run,hit_terms
    from .mimic_motor import build
    folders=(args.serve,args.step)
    doc,skill=[json.loads((p/'metrics.json').read_text()) for p in folders]
    if ('exit' not in doc or 'service' not in doc or doc['hand']!=skill['hand']
            or doc['side']!=skill['side']):
        raise ValueError('Need a moving service and a compatible return')
    serve,step=[dict(np.load(f/'control.npz')) for f in folders]
    origin=doc['lead']-round(doc['service']['fall_seconds']*100)
    delta=np.subtract(doc['finish_home'],skill['home'])
    if np.linalg.norm(delta)>.081:
        raise ValueError('The reply cannot start from this stance')
    cut=origin+args.start
    hit=origin+args.hit
    base=seed(serve,step,delta,cut,hit,args.ramp)
    end=np.asarray(skill.get('finish_home',skill['home']))+delta
    m,_,motor=build(doc['hand'])
    model=Model(m,motor,args.threads,contact_segments=args.contact_segments)
    prior,freeze=serve,cut
    if args.brake_from:
        from .g1_skills import equilibrium
        from .g1_tempo import terminal_target
        prior=dict(np.load(args.brake_from/'control.npz'))
        if (prior['q'].shape!=base['q'].shape or not np.array_equal(prior['hits'],base['hits'])
                or not np.array_equal(prior['q'][:cut+1],serve['q'][:cut+1])):
            raise ValueError('The two-contact prefix must match the task')
        freeze=len(prior['ctrl'])-args.brake_ticks
        if not hit+10<=freeze<=len(prior['ctrl'])-28:
            raise ValueError('Braking must follow the second contact')
        rest,stand=equilibrium(m,motor,doc['hand'],end)
        base=braking(prior,hit,args.settle,rest,stand,step['rest_gain'])
    args.out.mkdir(parents=True,exist_ok=False)
    obj=refine_prior(model,base,effort=.225,terminal=17.,racket=7.5,pose=1.28,rate=1.1)
    if args.brake_from:
        obj.X,obj.U=terminal_target(obj.X,obj.U,hit,np.r_[rest,np.zeros(35)],
                                    stand,fade=args.settle+25)
        obj.terminal=30.
    obj.body_cost=BodyCost(model,1.88,1.04,2.47,.395,rim=.098,limb=.034,shaft=1.64)
    trial,history=run(obj,commit=args.commit,log=2,prior=prior,until=base['t'][freeze],
                      horizon=args.horizon,loops=args.loops,reg=.61,carry=True,
                      initial_gain=base['K'],use_bridge=True,close_gaps=args.close_gaps)
    np.savez_compressed(args.out/'control.npz',**trial)
    (args.out/'rollout.json').write_text(json.dumps(history,allow_nan=False))
    if len(trial['q'])!=len(base['q']) or np.min(trial['q'][:,2])<.32:
        raise ValueError('Unstable reception')
    for k in ('q','v','warm','ctrl','K','hits','recoil'):
        n=cut+int(k in ('q','v','warm'))
        if not np.array_equal(trial[k][:n],serve[k][:n]):
            raise ValueError('The service changed during refinement')
    result=hit_terms(model,mujoco.MjData(m),np.r_[trial['q'][hit],trial['v'][hit]],
                     trial['hits'][hit])[0]
    gap=float(np.linalg.norm(trial['q'][-1,:2]-end))
    speed=float(np.linalg.norm(trial['v'][-1,:3]))
    print('return',result,'gap',gap,'end speed',speed,flush=True)
    if gap>.085 or speed>.30 or np.linalg.norm(result[:3])>.15:
        raise ValueError('The reach or braking tolerance is exceeded')
    info=dict(origin=origin,role=args.step.name,hand=doc['hand'],side=doc['side'],
              request=trial['hits'][hit,1:4].tolist(),gap=gap,speed=speed,residual=result.tolist(),
              config=vars(args))
    (args.out/'metrics.json').write_text(json.dumps(info,default=str,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for folder in ('serve','step','out'):
        p.add_argument('--'+folder,required=True,type=Path)
    for key,value in dict(start=101,hit=252,ramp=29,horizon=77,loops=9,commit=10,
                          close_gaps=1,threads=1).items():
        p.add_argument('--'+key.replace('_','-'),type=int,default=value)
    p.add_argument('--contact-segments',action='store_true')
    p.add_argument('--brake-from',type=Path)
    p.add_argument('--settle',type=int,default=22)
    p.add_argument('--brake-ticks',type=int,default=64)
    solve(p.parse_args())


if __name__=='__main__':
    main()
