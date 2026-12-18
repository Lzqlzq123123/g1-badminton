"""Re-solve the motor commands before a predicted joint-limit excursion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .g1_ddp import BodyCost,Model,TailCost,hit_terms,refine_prior,window


def excess(q,limits):
    return np.maximum(0.,np.maximum(limits[:,0]-q[...,7:],q[...,7:]-limits[:,1]))


class Brake:
    """Charge for predicted overshoot without clipping state or velocity."""

    def __init__(self,limits,weight,seconds):
        if (limits.shape!=(29,2) or not np.isfinite(limits).all() or
                np.any(np.diff(limits,axis=1)<.05) or
                not 0.<weight<=15. or not 0.<=seconds<=.05):
            raise ValueError('Invalid joint range or prediction horizon')
        self.lo=limits[:,0]+.022
        self.hi=limits[:,1]-.022
        self.scale=(weight/.019)**2
        self.dt=seconds

    def __call__(self,start,x,H=None,grad=None):
        projection=x[...,7:36]+self.dt*x[...,42:71]
        d=projection-projection.clip(self.lo,self.hi)
        if H is not None:
            i=np.arange(6,35)
            j=i+35
            w=self.scale*(d!=0.)
            H[:,i,i]+=w
            H[:,i,j]+=w*self.dt
            H[:,j,i]+=w*self.dt
            H[:,j,j]+=w*self.dt**2
            grad[:,i]+=self.scale*d
            grad[:,j]+=self.scale*self.dt*d
        return self.scale*(d*d).sum(-1)


def region(t,contact,k):
    """Keep the last impact fixed if there is time to brake after it."""
    if not 0<=k<len(t):
        raise ValueError('Invalid joint event')
    a=np.searchsorted(t,t[k]-.48-1.e-9)
    b=min(len(t)-1,np.searchsorted(t,t[k]+.37-1.e-9))
    for j in contact:
        if a<=j<k and t[k]-t[j]>.16:
            a=j+1
    return int(a),int(b)


def state(data):
    return np.column_stack([data['q'],data['v']])


def continue_from(model,prior,j,best):
    """Roll out the previous feedback on the changed state after a local solve."""
    old=state(prior)
    n=len(prior['ctrl'])
    b=j+len(best['U'])
    if (not 0<=j<b<=n or not np.array_equal(best['X'][0],old[j]) or
            not np.array_equal(prior['warm'][j],best['warm'][0])):
        raise ValueError('The motor branch must start from its exact previous state')
    out={k:v.copy() for k,v in prior.items()}
    x=old.copy()
    x[j:b+1]=best['X']
    out['ctrl'][j:b]=best['U']
    out['warm'][j:b+1]=best['warm']
    out['K'][j:b]=best['K']
    if b<n:
        control=prior['ctrl'][b:]
        y,u,w=model.shoot(x[b],out['warm'][b],old[b:],control,prior['steps'][b:],
                          prior['K'][b:],np.zeros_like(control),[0.],.60,prior['recoil'][b:])
        x[b:]=y[0]
        out['ctrl'][b:]=u[0]
        out['warm'][b:]=w[0]
    out['q'],out['v']=x[:,:36],x[:,36:]
    return out


def backtrack(model,prior,j,best,fractions):
    """Line search in feedback policies, propagating the complete suffix for each."""
    fractions=np.asarray(fractions,dtype=float)
    if (fractions.ndim!=1 or not 0<len(fractions)<=256 or
            not np.all((0.<=fractions)&(fractions<=1.))):
        raise ValueError('Invalid correction fractions')
    n=len(prior['ctrl'])
    b=j+len(best['U'])
    x=state(prior)
    if (not 0<=j<b<=n or not np.array_equal(best['X'][0],x[j]) or
            not np.array_equal(prior['warm'][j],best['warm'][0])):
        raise ValueError('The motor branch must start from its exact previous state')
    gain=prior['K'].copy()
    gain[j:b]=best['K']
    # Keep the controller error relative to the prior. Subtract its
    # contribution from the new controls before varying feedforward.
    du=np.zeros_like(prior['ctrl'][j:])
    error=model.diff(x[j:b],best['X'][:-1])
    du[:b-j]=best['U']-prior['ctrl'][j:b]-np.einsum('nux,nx->nu',gain[j:b],error)
    y,u,w=model.shoot(x[j],prior['warm'][j],x[j:],prior['ctrl'][j:],prior['steps'][j:],
                      gain[j:],du,fractions,.6,prior['recoil'][j:])
    for i,f in enumerate(fractions):
        data={k:v.copy() for k,v in prior.items()}
        data['q'][j:]=y[i,:,:36]
        data['v'][j:]=y[i,:,36:]
        data['warm'][j:]=w[i]
        data['ctrl'][j:]=u[i]
        data['K'][j:b]=gain[j:b]
        yield float(f),data


def certify(model,plan):
    """Independent forward propagation, without feedback, for every motor tick."""
    x=state(plan)
    u=plan['ctrl']
    y,_,_=model.shoot(x[0],plan['warm'][0],x,u,plan['steps'],np.zeros_like(plan['K']),
                      np.zeros_like(u),[0.],.60,plan['recoil'])
    error=float(np.max(np.abs(y[0]-x)))
    if not np.isfinite(error) or error>1.e-7:
        raise ValueError(f'The solution is not continuous in free dynamics ({error})')
    return error


def evaluate(model,plan,ref,contacts):
    x=state(plan)
    dx=model.diff(state(ref),x)
    e=excess(plan['q'],model.m.jnt_range[1:])
    d=mujoco.MjData(model.m)
    hits=np.array([hit_terms(model,d,x[i],plan['hits'][i])[0] for i in contacts]).reshape(-1,7)
    return dict(peak=float(e.max()),energy=float((e*e).sum()),
                root=float(np.linalg.norm(dx[:,:3],axis=1).max()),
                tilt=float(np.linalg.norm(dx[:,3:6],axis=1).max()),
                final=float(np.linalg.norm(dx[-1,:3])),
                speed=float(np.linalg.norm(dx[-1,35:38])),hits=hits)


def admissible(scores,original):
    if (scores['root']>.14 or scores['tilt']>.28 or scores['final']>.045 or scores['speed']>.22):
        return False
    for s,delta in [(slice(0,3),.016),(slice(3,6),.018),(slice(6,7),.36)]:
        current=np.linalg.norm(scores['hits'][:,s],axis=1)
        previous=np.linalg.norm(original['hits'][:,s],axis=1)
        if np.any(current>previous+delta):
            return False
    return True


def solve(model,prior,limit,cycles,loops,pieces,weight,seconds,line_search=False):
    contacts=np.flatnonzero(prior['hits'][:,0])
    data=prior
    baseline=scores=evaluate(model,data,prior,contacts)
    tried=np.zeros(len(prior['q']),int)
    summary=[]
    for _ in range(cycles):
        risk=excess(data['q'],model.m.jnt_range[1:]).max(1)
        risk[tried>=2]=0.
        k=int(risk.argmax())
        if risk[k]<=limit:
            break
        a,b=region(data['t'],contacts,k)
        repeat=tried[k]>0
        if line_search and repeat:
            b=min(len(data['t'])-1,np.searchsorted(data['t'],data['t'][k]+.89))
            b=int(b)
        focus=(data['t']>=data['t'][k]-.125)&(data['t']<=data['t'][k]+.125)
        tried[focus]+=1
        obj=refine_prior(model,data,effort=.265,terminal=24.,racket=6.8,pose=.95,rate=.89)
        level=weight*(1.55 if repeat else 1.)
        obj.body_cost=BodyCost(model,level,.65,1.4,.44,rim=.08)
        brake=Brake(model.m.jnt_range[1:],level*.61,seconds)
        obj.visual_cost=TailCost(obj,10. if line_search and repeat else 4.6,.24,previous=brake)
        best,line=window(obj,a,obj.X[a],data['warm'][a],horizon=b-a,loops=loops,
                         pieces=pieces,initial_gain=data['K'],use_bridge=True,reg=.63)
        def choices():
            yield 1.,continue_from(model,data,a,best)
            if line_search:
                yield from backtrack(model,data,a,best,[.83,.67,.51,.36,.23,.13,.07,.035])

        selected=None
        for fraction,trial in choices():
            score=evaluate(model,trial,prior,contacts)
            local=float(excess(trial['q'][focus],model.m.jnt_range[1:]).max())
            accept=bool(admissible(score,baseline) and local<risk[k]-.001 and
                        score['peak']<=scores['peak']+.0002 and score['energy']<scores['energy'])
            rank=(not accept,score['peak'],score['energy'])
            if selected is None or rank<selected[0]:
                selected=rank,trial,score,local,accept,fraction
            if accept and local<=limit:
                break
        _,trial,score,local,accept,fraction=selected
        row=dict(time=float(data['t'][k]),first=a,last=b,old=float(risk[k]),new=local,
                 accepted=accept,fraction=fraction,peak=score['peak'],end_m=score['final'],
                 end_speed=score['speed'],cost=line[-1][0])
        print(json.dumps(row),flush=True)
        summary.append(row)
        if accept:
            data,scores=trial,score
    return data,dict(initial=baseline['peak'],final=scores['peak'],passes=summary,
                     continuity=certify(model,data)),scores['hits']


def main():
    from .mimic_motor import build
    from .g1_skills import equilibrium
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--cycles',type=int,default=6)
    p.add_argument('--loops',type=int,default=8)
    p.add_argument('--pieces',type=int,default=2)
    p.add_argument('--limit',type=float,default=.019)
    p.add_argument('--weight',type=float,default=4.7)
    p.add_argument('--seconds',type=float,default=.012)
    p.add_argument('--line-search',action='store_true')
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    desc=json.loads((args.source/'metrics.json').read_text())
    hand=desc['hand']
    m,_,mot=build(hand)
    model=Model(m,mot,threads=args.threads)
    with np.load(args.source/'control.npz') as f:
        prior=dict(f)
    data,stats,errors=solve(model,prior,args.limit,args.cycles,args.loops,args.pieces,
                            args.weight,args.seconds,args.line_search)
    if 'lead' in desc:
        ready,_=equilibrium(m,mot,hand,desc.get('finish_home',desc['home']))
        delta=model.diff(np.r_[ready,np.zeros(35)],state(data)[-1])
        desc.update(residual=errors[0].tolist(),end_position=float(np.linalg.norm(delta[:3])),
                    end_posture=float(np.linalg.norm(delta[3:35])),
                    end_speed=float(np.linalg.norm(delta[35:38])))
    else:
        desc.update(events=[[float(data['t'][i]),float(np.linalg.norm(e[:3])),
                            float(np.degrees(np.linalg.norm(e[3:6]))),float(e[6])]
                        for i,e in zip(np.flatnonzero(data['hits'][:,0]),errors,strict=True)])
    desc.update(brake=stats,brake_settings=vars(args),refined_from=str(args.source))
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out/'control.npz',**data)
    (args.out/'metrics.json').write_text(json.dumps(desc,default=str,allow_nan=False,indent=2))
    print('peak',stats['initial'],stats['final'],'continuity',stats['continuity'])


if __name__=='__main__':
    main()
