"""Plan a soft planar route for a video-conditioned whole-body fit.

The video gives approximate pelvis positions. They can require the robot
to turn while both feet are in the air, or to cross several metres just
before hitting. Fit a minimum-acceleration path through *reachable disks*
around the contacts, penalizing changes of direction during flight. These
are priors, never commands to a pelvis actuator or edits to a rollout.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import factorized


def _disk(x,centre,radius):
    delta=x-centre
    r=np.maximum(np.linalg.norm(delta,axis=1),1.e-10)
    return centre+delta*np.minimum(1.,radius/r)[:,None]


def _curve(t,q,on,hits,recovery,anchors):
    # Use a coarser grid to avoid 1/dt^4 conditioning on the motor knots.
    n=max(6,round((t[-1]-t[0])/.04)+1)
    knots,h=np.linspace(t[0],t[-1],n,retstep=True)
    xy=np.column_stack([np.interp(knots,t,axis) for axis in q[:,:2].T])
    origin=xy[0].copy()
    xy-=origin
    I=diags(np.ones(n),format='csc')
    D=(I[1:]-I[:-1])/h
    A=(D[1:]-D[:-1])/h
    J=(A[1:]-A[:-1])/h
    # The inverse solve will handle exact pressure, sole pose and inertia.
    # Aerial pelvis motion can still differ a little from ballistic COM.
    grounded=np.interp(knots[1:-1],t,(on.max(1)>.5).astype(float))
    weight=1./(.61+5.4*grounded)**2
    i=np.flatnonzero(hits[:,0])
    f=(t[i]-t[0])/h
    ix=np.minimum(f.astype(int),n-2)
    a=diags(f-ix)
    C=I[ix]+a@(I[ix+1]-I[ix])
    centre=hits[i,1:3]-origin
    # Conservative horizontal reach, reduced for high hand positions and
    # low net lunges. Include the vertical extension during take-off.
    height=hits[i,3]-q[i,2]-.35
    radius=np.clip(np.sqrt(np.maximum(.0,1.02**2-height**2)),.61,1.01)
    # One contact constrains a window of roughly a third of a second.
    H=(I/.355**2+A.T@diags(weight)@A+J.T@J/72.**2)
    rhs=xy/.355**2
    # The skeleton may overshoot a corner before reversing. A shot with
    # a long return trip needs braking on approach, before the feet leave
    # the floor. Use both measured flight intervals to anticipate the turn.
    if len(i)>2:
        travel=np.diff(centre,axis=0)
        length=np.linalg.norm(travel,axis=1)
        direction=travel/np.maximum(length[:,None],1.e-6)
        rate=travel/np.diff(t[i])[:,None]
        desired=.36*rate[:-1]+.64*rate[1:]
        reverse=np.clip(-np.sum(direction[:-1]*direction[1:],axis=1),0.,1.)
        reverse*=np.clip((np.minimum(length[1:],length[:-1])-.9)/2.,0.,1.)
        diff=.5*(knots[1:]+knots[:-1])[:,None]-t[i[1:-1]]
        w=reverse*np.exp(-(diff/.20)**2)/.34**2
        H+=D.T@diags(w.sum(1))@D
        rhs+=D.T@(w@desired)
        if recovery and np.any(reverse):
            # On long reversals, an aerial turn or a late lunge concentrates
            # the entire trip into a few steps. Spread the displacement
            # between the two observed positions. A shallow start allows
            # braking before take-off and horizontal drift during flight.
            between=np.diff(t[i])[1:]
            anchor=_disk(C@xy if anchors is None else anchors[i]-origin,centre,radius)
            distance=anchor[2:]-anchor[1:-1]
            weight=recovery*reverse*np.clip((length[1:]/between-1.1)/.91,0.,1.)
            if anchors is not None:
                # A feasible jump can have a very different fore/aft hip
                # position from an image-only fit. Retain that advantage.
                middle=C[1:-1]
                pin=weight/.032**2
                H+=middle.T@diags(pin)@middle
                rhs+=middle.T@(pin[:,None]*anchor[1:-1])
            u=diff/between
            # Blend into cruising speed in the first third of the run.
            speed=.48+.74*np.clip((u-.06)/.33,0.,1.)
            w=weight*np.clip(1.+diff/.24,0.,1.)*np.clip((.92-u)/.25,0.,1.)/.25**2
            H+=D.T@diags(w.sum(1))@D
            rhs+=D.T@((w*speed)@(distance/between[:,None]))
            u=(knots[:,None]-t[i[1:-1]])/between
            a=np.clip(u,0.,1.)
            fraction=a*(.48+.86*a-.34*a*a)
            w=weight*np.sin(np.pi*a)**2/.114**2
            H+=diags(w.sum(1))
            rhs+=w@anchor[1:-1]+(w*fraction)@distance
    W=9./.087**2
    V=1./.53**2
    # Quadratic distance to the disks. Alternate a radial projection with
    # the banded solve. The Hessian is constant across both coordinates.
    P=(H+W*C.T@C+V*D.T@D).tocsc()
    solve=factorized(P[1:-1,1:-1])
    bc=P[1:-1,-1:].toarray()*xy[-1]
    x=xy.copy()
    for _ in range(80):
        r=rhs+W*C.T@_disk(C@x,centre,radius)+V*D.T@_disk(D@x,0.,3.47)
        old=x[1:-1].copy()
        x[1:-1]=solve(r[1:-1]-bc)
        if np.max(np.abs(x[1:-1]-old))<1.e-6:
            break
    return CubicSpline(knots,x+origin,bc_type='clamped')(t)


def prepare(t,q,v,on,hits,strength,start=0.,*,recovery=0.,anchors=None):
    """Keep the measured contact targets and the initial/final states fixed."""
    n=len(t)
    if (t.shape!=(n,) or n<3 or not (np.diff(t)>0.).all() or
            q.shape!=(n,36) or v.shape!=(n,35) or on.shape!=(n,2) or
            hits.shape!=(n,8) or not all(np.isfinite(a).all() for a in (t,q,v,on,hits))
            or not 0.<=strength<=1. or not 0.<=recovery<=4.
            or not np.isfinite(start) or start<0.):
        raise ValueError('Invalid route inputs')
    goal,speed=q.copy(),v.copy()
    if anchors is not None and (anchors.shape!=(n,2) or not np.isfinite(anchors).all()):
        raise ValueError('Need an aligned fitted route')
    if not strength or not np.any(hits[:,0]) or start>=t[-1]:
        return goal,speed
    x=_curve(t,q,on,hits,recovery,anchors)
    # Freeze previous contacts and fade smoothly through a requested cut.
    w=np.minimum(np.clip((t-max(t[0],start))/.38,0.,1.),
                 np.clip((t[-1]-t)/.38,0.,1.))
    w=strength*w**2*(3.-2.*w)
    change=w[:,None]*(x-q[:,:2])
    goal[:,:2]+=change
    active=w>0.
    speed[active,:2]+=np.gradient(change,t,axis=0)[active]
    return goal,speed


def recovery_targets(prior,begin,strength,recovery):
    """Blend from an accepted fit into a faster approach to the next return.

    Keep the old reference outside the transition. Only change the planar
    position and velocity costs. The inverse and forward solvers must still
    realize the requested change using joint torques and ground contacts.
    """
    t=prior['t']
    if not 0<=begin<len(t)-2 or not 0.<strength<=1. or not 0.<recovery<=4.:
        raise ValueError('Invalid recovery interval or gain')
    q=prior['q']
    path,_=prepare(t,q,prior['v'],prior['on'],prior['hits'],1.,
                   recovery=recovery,anchors=q[:,:2])
    desired=prior['desired'].copy()
    speed=prior['desired_v'].copy()
    a=np.clip(np.minimum(t-t[begin],t[-1]-t)/.48,0.,1.)
    weight=strength*a**3*(10.-15.*a+6.*a*a)
    delta=weight[:,None]*(path[:,:2]-desired[:,:2])
    desired[:,:2]+=delta
    use=weight>0.
    speed[use,:2]+=np.gradient(delta,t,axis=0)[use]
    return desired,speed
