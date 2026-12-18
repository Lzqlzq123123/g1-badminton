"""Replan unstable G1 approaches from the launch state in a scratch world.

The forecast sees the incoming shuttle and the athlete's own balance. It
uses a nominal swing impulse. The live shot is solved separately and is
scored only after an actual collision with the freely moving racket.
"""
import numpy as np


def stretch(now,state,side,centres,leads,openings,radius,available):
    """Attempt a longer reach only if leaving would lose the point.

    This radius screens candidate body movements. Neither the actual racket
    nor the swept collision check has an enlarged hitting surface.
    """
    from .g1_exchange import contact_grid
    from .g1_tactics import adjudicate
    from .video_pair import Air
    rows=contact_grid(now,state,centres,leads,openings,radius,available)
    if not rows:
        return None
    flight=Air(now,state[:3],state[3:])
    t,fault=flight.fault()
    if fault!='ground' or adjudicate(1-side,fault,flight.state(t)[:3])==side:
        return None
    return next((r for r in rows if r[3][2]>.25 and r[3][0]*state[3]>0.),None)


def prepare_contact(predicted,time):
    """Neutral swing for the body planner before tactical selection."""
    from .g1_exchange import net_interval
    from .video_flight import shoot
    position,incoming=np.split(np.asarray(predicted),2)
    target=np.array([-3.7*np.sign(position[0]),0.,1.25])
    dt=net_interval(position,target,1.19,.14)
    outgoing=shoot(target-position,dt,steps=56)
    normal=outgoing-incoming
    normal/=np.linalg.norm(normal)
    return dict(point=position,incoming=incoming,outgoing=outgoing,
                normal=normal,time=time,side=int(position[0]>0.))


def needs_replan(x,contact,review,threshold=0.):
    if not review or not review.get('stable') or any(review['stable']):
        return False
    if threshold:
        errors=np.asarray(review.get('errors',[]))
        if (errors.shape!=(len(review['stable']),) or not np.isfinite(errors).all()
                or errors.min()<threshold):
            return False
    if not 48<=contact<len(x)-24:
        return False
    return np.linalg.norm(x[:contact+1,:2]-x[0,:2],axis=1).max()>.32


def admissible(x,y,miss):
    from .g1_approach import screen
    if y.shape!=x.shape or not np.isfinite(y).all() or not 0.<=miss<.162:
        return False
    _,ok=screen(x,y[None],np.array([miss]))
    return bool(ok[0])


def solve(obj,initial,warm,gain,loops,cap):
    """Carry unexecuted feedback into the next linearization, never reset."""
    from .g1_ddp import window
    n=len(obj.X)-1
    pred=np.empty_like(obj.X)
    u=np.empty((n,29))
    k=np.empty_like(gain)
    pred[0]=initial
    previous=None
    for start in range(0,n,22):
        best,_=window(obj,start,pred[start],warm,horizon=76,loops=loops,pieces=1,
                      reg=.67,cap=cap,initial_gain=gain,overlap=previous,use_bridge=True)
        length=min(22,n-start)
        stop=start+length
        pred[start+1:stop+1]=best['X'][1:length+1]
        warm=best['warm'][length]
        previous=(best,length)
        u[start:stop]=best['U'][:length]
        k[start:stop]=best['K'][:length]
        if np.linalg.norm(pred[stop,:3]-obj.X[stop,:3])>.32:
            return None
    return pred,u,k


def commit(p,x,u,k):
    """Write only a future reference and gains, leaving the live state alone."""
    n=p.free-p.step
    if (n<=0 or p.step<0 or p.free>len(p.u) or x.shape!=(n+1,71) or
            u.shape!=(n,29) or k.shape!=(n,29,70) or p.scale<=0. or
            not all(np.isfinite(a).all() for a in (x,u,k))):
        raise ValueError('Invalid reserved motion')
    w=slice(p.step,p.free)
    p.nom[w]=x[:-1,:36]
    p.speed[w]=x[:-1,36:]
    p.u[w]=u
    p.K[w]=k/p.scale


def protect(balance,first,stop,costs):
    """Apply stronger leg and joint penalties only in this approach window."""
    if not hasattr(balance,'prior_costs'):
        balance.prior_costs=balance.obj.body_cost,balance.probe,balance.brake,balance.ground
    balance.protected_until=max(getattr(balance,'protected_until',0),stop)
    balance.obj.body_cost,balance.probe,balance.brake,balance.ground=costs
    balance.next=min(first,balance.next)


def expire(balance,tick):
    if hasattr(balance,'prior_costs') and tick>=balance.protected_until:
        balance.obj.body_cost,balance.probe,balance.brake,balance.ground=balance.prior_costs
        del balance.prior_costs,balance.protected_until


def attempt(balance,contact,record,loops,threshold=0.):
    """Called at the first control tick of an already reserved footwork plan."""
    import mujoco
    from .g1_ddp import BodyCost,refine_prior
    from .g1_exchange import update_balance
    p=balance.p
    first,stop=p.step,p.free
    span=slice(first,stop+1)
    w=slice(first,stop)
    when=contact-first
    x=np.column_stack([p.nom[span],p.speed[span]])
    wider=record.get('stretch',False)
    if not wider and not needs_replan(x,when,record.get('approach_review'),threshold):
        return
    model=balance.model
    prior=dict(q=p.nom[span],v=p.speed[span],ctrl=p.u[w],hits=p.plan['hits'][span],
               recoil=p.plan['recoil'][w],t=(p.index[span]-p.index[first])*p.dt)
    if not prior['hits'][when,0] or np.count_nonzero(prior['hits'][:-1,0])!=1:
        raise ValueError('The step needs one upcoming stroke')
    if wider:
        from .g1_ddp import controller_prior
        event=prepare_contact(record['predicted'],prior['t'][when])
        obj=controller_prior(model,prior,[event],event['side'],.245,16.,5.25,1.06,1.04,2.1)
    else:
        obj=refine_prior(model,prior,.22,15.,1.4)
    if threshold:
        obj.body_cost=BodyCost(model,2.42,.75,3.65,.52,rim=.052,limb=.052)
        protect(balance,first,stop,(obj.body_cost,BodyCost(model,0.,0.,1.,0.),
                BodyCost(model,6.,.75,4.4,.45,rim=.052,limb=.052),
                BodyCost(model,0.,0.,0.,0.,rim=.052,limb=.052)))
    elif wider:
        obj.body_cost=BodyCost(model,2.41,.85,2.8,.45,rim=.076,limb=.038,shaft=1.6)
    else:
        obj.body_cost=BodyCost(model,1.32,.55,.57,.74,rim=.04)
    detail=record['launch_review']=dict(accepted=False,loops=loops)
    result=solve(obj,np.r_[p.d.qpos,p.d.qvel],p.d.qacc_warmstart.copy(),
                 p.K[w]*p.scale,loops,p.cap)
    if result is None:
        detail['diverged']=True
        return
    y,u,k=result
    d=mujoco.MjData(model.m)
    d.qpos[:]=y[when,:36]
    mujoco.mj_fwdPosition(model.m,d)
    tip=d.site_xpos[model.site]+.017*prior['hits'][when,0]*d.site_xmat[model.site].reshape(3,3)[:,2]
    miss=float(np.linalg.norm(tip-np.asarray(record['predicted'])[:3]))
    detail.update(miss=miss,end_error=float(np.linalg.norm(y[-1,:3]-x[-1,:3])))
    if admissible(x,y,miss):
        commit(p,y,u,k)
        if wider:
            p.plan['hits'][contact]=obj.hits[when]
            p.plan['recoil'][contact]=obj.recoil[when]
        update_balance(balance,first,stop)
        balance.next=first
        detail['accepted']=True
