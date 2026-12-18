"""Move a free arm out of a predicted racket sweep.

A fast string bed can graze the opposite shoulder entirely between servo
ticks. Forecast the native substeps, then test short shoulder/elbow inputs
with joint feedback. Only motor commands can leave this module.
"""
from __future__ import annotations

import numpy as np
import mujoco

from .g1_clearance import Guide


def options(hand,steps,dt,when,span):
    """Return small, smooth pulses ending by the end of the arm solve."""
    if (hand not in ('left','right') or steps.ndim!=1 or len(steps)<2
            or not np.all(steps>=1) or not 0.<dt<.01 or span.shape!=(29,)
            or not 0.<=when<=dt*steps.sum()+1.e-8):
        raise ValueError('Invalid free-arm forecast')
    arm=22 if hand=='left' else 15
    mid=dt*(np.cumsum(steps)-steps*.5)
    duration=min(.069,max(.024,.61*when))
    phase=np.clip((mid-(when-duration))/duration,0.,1.)
    pulse=np.sin(np.pi*phase)**2
    axes=np.eye(4)
    diagonals=np.array([[1.,1.,0.,0.],[1.,-1.,0.,0.],
                        [1.,0.,1.,0.],[1.,0.,-1.,0.]])/np.sqrt(2.)
    basis=np.vstack([axes,diagonals])
    moves=np.vstack([np.zeros(4),*[gain*basis for gain in (.075,-.075,.165,-.165,.34,-.34)]])
    delta=np.zeros((len(moves),len(steps),29))
    delta[:,:,arm:arm+4]=np.einsum('bj,t,j->btj',moves,pulse,span[arm:arm+4])
    return delta


def choose(clearance,size,excess,cost,margin):
    """Require real separation and bounded joint excursion before a switch."""
    if (clearance[0]>=margin or not np.isfinite([clearance,size,excess,cost]).all()):
        return 0
    valid=(clearance>=max(.003,clearance[0]+.002))&(excess<.035)
    if not valid.any():
        return 0
    deficit=np.maximum(0.,margin-clearance)
    score=(deficit/.002)**2+(size/.24)**2+(np.minimum(cost,120.)/50.)**2+(excess/.007)**2
    return int(np.argmin(np.where(valid,score,np.inf)))


def _observe(model,state,warm,commands,steps,pairs,cutoff):
    """Record the worst signed gap, including contacts between motor ticks."""
    m=model.m
    d=mujoco.MjData(m)
    d.qpos[:],d.qvel[:],d.qacc_warmstart[:]=state[:36],state[36:],warm
    k=0
    best=None
    for u,count in zip(commands,steps,strict=True):
        d.ctrl[model.mot.a]=u
        for _ in range(int(count)):
            mujoco.mj_step(m,d)
            for a,b in pairs:
                # Geometry transforms after mj_step refer to the input pose.
                dist=mujoco.mj_geomDistance(m,d,a,b,cutoff,None)
                if dist<cutoff:
                    best=dist,k*m.opt.timestep,a,b
                    cutoff=max(.00001,dist)
                    if dist<=0.:
                        return best
            k+=1
    return best


def _pairs(m,hand):
    name='near/'+('right' if hand=='left' else 'left')+'_'
    tools=[m.geom('near/'+s).id for s in ('strings','shaft')]
    opponents=[g for g in range(m.ngeom) if m.geom(g).name.startswith(name) and
               m.geom(g).name.endswith('_collision') and m.geom_bodyid[g]>=16]
    return [(a,b) for b in opponents for a in tools]


def detect(model,state,warm,commands,steps,hand,margin=.006):
    pairs=_pairs(model.m,hand)
    return _observe(model,state,warm,commands,steps,pairs,margin)


def prepare(model,state,warm,path,U,steps,K,cap,base,hand,margin,residual):
    """Select an alternative based on the current native state, before aiming."""
    if not 0.<margin<=.045:
        raise ValueError('Expected free-arm clearance up to 45 mm')
    risk=detect(model,state,warm,base,steps,hand,min(.008,margin))
    if risk is None:
        return None,{}
    m=model.m
    gap,when,a,b=risk
    changes=options(hand,steps,m.opt.timestep,when,model.span)
    X,commands,W=model.shoot(state,warm,path,U[None]+changes,steps,K,
                             np.zeros_like(U),np.zeros(len(changes)),cap)
    # Inspect the exact substeps around the close pass. Check the rest of
    # the winning candidate below for contacts with other free-arm links.
    boundaries=np.r_[0,np.cumsum(steps)]*m.opt.timestep
    lo=max(0,int(np.searchsorted(boundaries,when-.026))-1)
    hi=min(len(steps),int(np.searchsorted(boundaries,when+.026)))
    clearance=[]
    for x,c,w in zip(X,commands,W,strict=True):
        row=_observe(model,x[lo],w[lo],c[lo:hi],steps[lo:hi],[(a,b)],margin+.006)
        clearance.append(row[0] if row else margin+.006)
    arm=22 if hand=='left' else 15
    joints=X[:,:,7+arm:14+arm]
    lower,upper=m.jnt_range[1+arm:8+arm].T
    excursion=np.maximum(0.,np.maximum(lower-joints,joints-upper)).max(axis=(1,2))
    scale=np.linalg.norm(changes/model.span,axis=2).max(axis=1)
    costs=np.array([np.linalg.norm(residual(x[-1])) for x in X])
    clearance=np.asarray(clearance)
    report=dict(time=when,tool=m.geom(a).name,link=m.geom(b).name,gap=gap,
                before=float(costs[0]),best_gap=float(max(clearance)),applied=False)
    for _ in range(5):
        k=choose(clearance,scale,excursion,costs,margin)
        if not k:
            break
        if detect(model,state,warm,commands[k],steps,hand,.002) is None:
            report.update(applied=True,peak=float(scale[k]),forecast_cost=float(costs[k]),
                          clearance_lower_bound=float(min(margin,clearance[k])))
            return changes[k],report
        clearance[k]=-1.
    return None,report

def pulse(t,center):
    """Compact C2 posture change with zero velocity at closest approach."""
    width=.266
    u=np.maximum(0.,1.-abs(t-center)/width)
    return u**3*(10.+u*(-15.+6.*u)),30.*u**2*(1.-u)**2*np.sign(center-t)/width


def _close_passes(m,x,t,plan,pairs):
    """Screen dense version of the teacher, including the last tick of the swing."""
    d=mujoco.MjData(m)
    times=t[plan['hits'][:,0]!=0]
    for i,count in enumerate(plan['steps']):
        if not np.any((times>=t[i]-.116)&(times<=t[i]+.245)):
            continue
        d.qpos[:]=x[i,:36]
        d.qvel[:]=x[i,36:]+plan['recoil'][i]
        d.qacc_warmstart[:]=plan['warm'][i]
        d.ctrl[:]=plan['ctrl'][i]
        worst={}
        for k in range(int(count)):
            before=d.qpos.copy()
            mujoco.mj_step(m,d)
            for pair in pairs:
                distance=mujoco.mj_geomDistance(m,d,*pair,.064,None)
                if distance<worst.get(pair,(.064,))[0]:
                    worst[pair]=(distance,t[i]+k*m.opt.timestep,pair,before)
        yield from worst.values()


def _displace(m,arm,samples,center):
    from scipy.optimize import minimize
    d=mujoco.MjData(m)
    end=np.empty(6)
    J=np.empty((3,35))
    lower,upper=m.jnt_range[arm-6:arm+1].T
    index=slice(arm,arm+7)
    guides=[(pulse(np.array(time),center)[0],a,b,q) for _,time,(a,b),q in samples]

    def loss(z,check=False):
        value=np.sum((z/.2)**2)
        grad=z/.2**2
        closest=1.
        for scale,a,b,q in guides:
            d.qpos[:]=q
            d.qpos[index]+=scale*z
            mujoco.mj_fwdPosition(m,d)
            distance=mujoco.mj_geomDistance(m,d,a,b,.05,end)
            closest=min(closest,distance)
            if check:
                continue
            violation=d.qpos[index]-np.clip(d.qpos[index],lower+.04,upper-.04)
            value+=np.sum((violation/.027)**2)
            grad+=scale*violation/.027**2
            if distance>=.029 or abs(distance)<1.e-8:
                continue
            normal=(end[3:]-end[:3])/distance
            mujoco.mj_jac(m,d,J,None,end[3:],m.geom_bodyid[b])
            value+=((distance-.029)/.0035)**2
            grad+=scale*(distance-.029)/.0035**2*(normal@J[:,arm-1:arm+6])
        return closest if check else (.5*value,grad)

    result=minimize(loss,np.zeros(7),jac=True,method='L-BFGS-B',bounds=[(-.49,.49)]*7,
                    options=dict(maxiter=48))
    return result.x,loss(result.x,True)


class FreeArm(Guide):
    """Shape the free shoulder before a shot in the whole-body solve."""
    def __init__(self,model,hand,t,x,plan,weight,other=None):
        if (hand not in ('left','right') or not 0.<weight<=12. or x.shape!=(len(t),71)
                or len(plan['steps'])!=len(t)-1 or not (np.diff(t)>0.).all()):
            raise ValueError('Invalid arm guide')
        self.other=other
        self.ref=x.copy()
        self.report=[]
        arm=29 if hand=='left' else 22
        self.index=np.r_[arm:arm+7,arm+35:arm+42]
        self.diagonal=self.index-1
        self.gain=np.zeros((len(t),14))
        m=model.m
        ordered=dict(plan,ctrl=plan['ctrl'][:,np.argsort(model.mot.a)])
        samples=list(_close_passes(m,x,t,ordered,_pairs(m,hand)))
        while samples:
            gap,center,_,_=min(samples,key=lambda s:s[0])
            if gap>.016:
                break
            window=[s for s in samples if abs(s[1]-center)<.221]
            samples=[s for s in samples if abs(s[1]-center)>=.221]
            offset,after=_displace(m,arm,window,center)
            if after<gap+.002:
                continue
            self.add(t,center,offset,weight)
            self.report.append(dict(t=float(center),gap=float(gap),target=float(after),
                                    offset=offset.tolist()))

    def add(self,t,center,offset,weight):
        a,v=pulse(t,center)
        self.ref[:,self.index[:7]]+=a[:,None]*offset
        self.ref[:,self.index[7:]]+=v[:,None]*offset
        precision=1./np.square(np.r_[[.065]*7,[2.26]*7])
        self.gain=np.maximum(self.gain,weight**2*np.minimum(1.,3.*a[:,None])*precision)
