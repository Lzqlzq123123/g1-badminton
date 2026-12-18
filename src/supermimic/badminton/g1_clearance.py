"""Local arm detours for fast shaft crossings in a video trajectory.

Select candidate joint goals in scratch space. They enter only the running
cost of the full-body solver, which still has to land on the feet and reach
the unmodified, timed impact. No state, control or gain is copied to play.
"""
import numpy as np
import mujoco
from scipy.interpolate import BSpline
from scipy.optimize import minimize


def bend(model,x,t,hits,arm,probe):
    from .g1_ddp import hit_terms
    # Restrict the start and end angle and rate to the original values.
    knots=np.r_[np.repeat(t[0],3),np.linspace(t[0],t[-1],11),np.repeat(t[-1],3)]
    n=len(knots)-4
    basis=BSpline(knots,np.eye(n)[:,2:-2],3)
    B,V,A=(basis(t,i) for i in range(3))
    q=np.arange(arm,arm+7)
    vel=q+35
    lo,hi=model.m.jnt_range[q-6].T
    d=mujoco.MjData(model.m)
    markers=np.flatnonzero(hits[:,0])
    tasks=[hit_terms(model,d,x[i],hits[i])[0] for i in markers]
    precision=1./np.square([.004]*3+[.009]*3+[.30])
    H=np.zeros((len(x),99,99))
    grad=np.zeros((len(x),99))

    def objective(params):
        z=params.reshape(-1,7)
        y=x.copy()
        a,b,c=B@z,V@z,A@z
        y[:,q]+=a
        y[:,vel]+=b
        grad.fill(0.)
        H.fill(0.)
        loss=probe(y,H,grad).sum()
        for i,orig in zip(markers,tasks,strict=True):
            err,J=hit_terms(model,d,y[i],hits[i])
            err-=orig
            loss+=np.sum(err**2*precision)
            grad[i,:70]+=J.T@(precision*err)
        margin=y[:,q]-np.clip(y[:,q],lo+.015,hi-.015)
        loss+=np.sum((margin/.023)**2+(a/.235)**2+(b/4.8)**2+(c/260.)**2)
        g=(B.T@(grad[:,q-1]+margin/.023**2+a/.235**2)
           +V.T@(grad[:,vel-1]+b/4.8**2)+A.T@c/260.**2)
        return .5*loss,g.ravel()

    z=np.zeros((B.shape[1],7))
    best=minimize(objective,z.ravel(),jac=True,method='L-BFGS-B',
                  bounds=[(-.57,.57)]*z.size,options=dict(maxiter=78,ftol=1.e-7))
    y=x.copy()
    y[:,q]+=B@best.x.reshape(-1,7)
    y[:,vel]+=V@best.x.reshape(-1,7)
    return y


class Guide:
    """An additive position and velocity cost active only around crossings."""
    def __init__(self,model,hand,t,x,hits,weight,other=None):
        from .g1_ddp import BodyCost
        if (hand not in ('left','right') or not 0.<weight<=12. or len(t)<3
                or not (np.diff(t)>0.).all() or x.shape!=(len(t),71)
                or hits.shape!=(len(t),8)):
            raise ValueError('Invalid racket detour')
        self.other=other
        self.ref=x.copy()
        self.report=[]
        arm=22 if hand=='left' else 29
        self.index=np.r_[arm:arm+7,arm+35:arm+42]
        self.diagonal=self.index-1
        self.gain=np.zeros((len(t),14))
        probe=BodyCost(model,0.,0.,0.,0.,shaft=1.55,sweep=2.7)
        risk=probe(x)
        remaining=np.flatnonzero(risk>3.)
        while len(remaining):
            i=remaining[0]
            group=remaining[t[remaining]<t[i]+.16]
            a=max(0,np.searchsorted(t,t[i]-.19)-1)
            b=min(len(t),np.searchsorted(t,t[group[-1]]+.21)+1)
            remaining=remaining[len(group):]
            if b-a<9:
                continue
            span=slice(a,b)
            segment=self.ref[span]
            initial=probe(segment).sum()
            y=bend(model,segment,t[span],hits[span],arm,probe)
            final=probe(y).sum()
            if not final<initial*.93:
                continue
            self.report.append(dict(t=float(t[i]),before=float(initial),after=float(final),
                                    angle=float(np.max(abs(y[:,arm:arm+7]-segment[:,arm:arm+7])))))
            segment[:]=y
            w=np.minimum(t[span]-t[a],t[b-1]-t[span]).clip(0.,.09)/.09
            precision=1./np.square(np.r_[[.057]*7,[2.32]*7])
            self.gain[span]=np.maximum(self.gain[span],(weight*w[:,None])**2*precision)

    def __call__(self,start,x,H=None,grad=None):
        w=slice(start,start+x.shape[-2])
        diff=x[...,self.index]-self.ref[w][:,self.index]
        g=self.gain[w]*diff
        loss=(diff*g).sum(-1)
        if H is not None:
            H[:,self.diagonal,self.diagonal]+=self.gain[w]
            grad[:,self.diagonal]+=g
        if self.other is not None:
            loss+=self.other(start,x,H,grad)
        return loss
