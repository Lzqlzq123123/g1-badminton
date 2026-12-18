"""Offline motor adaptation from reference poses and velocities alone.

Re-evaluate each interval on a local copy of the G1 plant. Infer bounded
servo increments and a stabilizing feedback map. The live world never sees
the intermediate fitted states. No reference control, gains, prescribed
impulse, or ball trajectory is needed here.
"""
import numpy as np
from .g1_ddp import Objective,riccati


def inverse_step(B,err,weights,span,cap=.56,damping=.001):
    """Batched regularized inverse dynamics in units of actuator authority."""
    A=B*weights[:,None]*span
    e=err*weights
    J=A.transpose(0,2,1)
    H=J@A+damping*np.eye(len(span))
    step=-np.linalg.solve(H,J@e[...,None])[...,0]
    scale=np.maximum(1.,np.max(abs(step),axis=1,keepdims=True)/cap)
    return step*span/scale


def fit(model,q,v,initial,loops=6,pieces=1):
    if initial.shape!=(len(q)-1,29) or v.shape!=(len(q),35) or loops<1:
        raise ValueError('Expected a 100 Hz motion with one motor command per interval')
    n=len(initial)
    plan=dict(q=q,v=v,tau=np.zeros_like(v),t=.01*np.arange(n+1),hits=np.zeros((n+1,8)))
    obj=Objective(model,plan,racket=0.,effort=.21,terminal=18.,pose=1.2,rate=1.2)
    U=initial.copy()
    best=U.copy()
    jac=None
    w=np.sqrt(obj.Q)
    weights=np.inf*np.ones(n)
    history=[]
    # At torque saturation a finite difference can be identically zero.
    # Pull those predictions into a locally controllable region.
    neutral=.5*(q[:-1,7:]+q[1:,7:]+model.kd/model.kp*(v[:-1,6:]+v[1:,6:]))
    U=neutral+np.clip(U-neutral,-.97*model.span,.97*model.span)
    for j in range(loops+1):
        F,pred=model.linearize(q[:-1],v[:-1],U,obj.steps,pieces)
        err=model.diff(obj.X[1:],pred)
        cost=np.linalg.norm(err*w,axis=1)
        if jac is None:
            jac=F.copy()
            delta=err.copy()
        good=cost<weights
        jac[good],delta[good]=F[good],err[good]
        best[good],weights[good]=U[good],cost[good]
        history.append(float(np.mean(weights)))
        if j==loops or max(weights)<1.e-7:
            break
        B=jac[:,:,70:]
        step=inverse_step(B,delta,w,model.span,damping=.0002)
        # Saturation or a contact discontinuity can make the local inverse
        # unreliable. Try a smaller step on intervals that did not improve.
        U=best+step*np.where(good[:,None],1.,.33 if j%2 else .11)
    obj.U=best
    H,g=obj.quadratic(0,obj.X,best,0.)
    K,adjust=riccati(jac,delta,H,g)
    adjust=np.clip(adjust,-.21*model.span,.21*model.span)
    return best+adjust,K,history


def adapt(book,model,steps,initial='network'):
    scores=[]
    for clip in book:
        q,v=clip['q'],clip['v']
        if initial=='network':
            u=clip['ctrl']
        elif initial=='pd':
            u=q[1:,7:]+v[1:,6:]*model.kd/model.kp
        else:
            raise ValueError('Unknown starting point')
        clip['ctrl'],clip['K'],history=fit(model,q,v,u,steps)
        if 'hits' in clip:
            for i in np.flatnonzero(clip['hits'][:,0]):
                align(model,clip,i)
        scores.append(history)
    return scores


def align(model,clip,i):
    """Refine the requested racket pose in a short *offline* copy only.

    Use just the desired contact tick within the primitive and the local
    q/v window. Neither incoming nor outgoing shuttle velocity is provided.
    """
    import mujoco
    from .g1_ddp import compensate,window
    q,v=clip['q'],clip['v']
    n=len(q)
    if not 1<=i<n-1:
        raise ValueError('Need a strike inside the motion')
    h=np.zeros((n,8))
    obj=Objective(model,dict(q=q,v=v,tau=np.zeros_like(v),t=.01*np.arange(n),hits=h),
                  racket=2.6,effort=.21,terminal=16.,pose=1.4,rate=1.2)
    d=obj.d
    d.qpos[:]=q[i]
    d.qvel[:]=v[i]
    mujoco.mj_fwdPosition(model.m,d)
    r=d.site_xmat[model.site].reshape(3,3)[:,2].copy()
    J=np.empty((3,35))
    mujoco.mj_jacSite(model.m,d,J,None,model.site)
    h[i]=np.r_[1.,d.site_xpos[model.site]+.017*r,r,r@J@v[i]]
    K=clip['K']
    obj.U=clip['ctrl'].copy()
    x,_,warm=model.shoot(obj.X[0],np.zeros(35),obj.X,obj.U,obj.steps,K,
                        np.zeros_like(obj.U),[0.],.60)
    start=max(0,i-39)
    best,_=window(obj,start,x[0,start],warm[0,start],horizon=64,loops=6,reg=.55,
                  cap=.6,initial_gain=K)
    sl=slice(start,start+len(best['U']))
    clip['ctrl'][sl]=compensate(model,obj.X[sl],best['U'],best['X'][:-1],K[sl],.6)
    return best['cost']
