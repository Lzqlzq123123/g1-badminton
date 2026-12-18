"""Causal arm corrections on top of a guided whole-body G1 controller.

Shot times and receiving zones are provided by the imitation task. The
controller forecasts one free flight from the latest shuttle state, tests
changes to the hitting arm in scratch MuJoCo worlds, and sends only joint
setpoints to the real simulation. It has no write access to the ball.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import mujoco
import numpy as np

from .g1_ddp import Model,compensate
from .g1_rally import reaction,required_speed,CORK,OFFSET,MASS
from .video_flight import shoot
from .video_pair import RADIUS


@dataclass
class Aim:
    position: np.ndarray
    incoming: np.ndarray
    outgoing: np.ndarray
    normal: np.ndarray


@dataclass
class NetGuard:
    """First-order clearance estimate for very low trajectories during aiming.

    Differentiate a free flight about the request once. Score a candidate
    using the velocity produced by its racket. Neither the solver nor the
    flight estimator can determine whether actual contact occurs.
    """
    desired: np.ndarray
    gradient: np.ndarray
    clearance: float
    minimum: float

    @classmethod
    def prepare(cls,aim,minimum):
        from .video_pair import Air
        if not 0.<=minimum<=.15:
            raise ValueError('Net buffer must be between 0 and 150 mm')
        if not minimum:
            return None
        def height(v):
            arc=Air(0.,aim.position,v)
            t=arc.net()
            if t is None:
                return np.nan
            _,y,z=arc.state(t)[:3]
            return float(z-CORK-1.524-.026*(y/3.05)**2)
        v=np.asarray(aim.outgoing,dtype=float)
        gap=height(v)
        # Preserve intentional terminal net errors in guided training.
        if not 0.<=gap<minimum:
            return None
        eps=.01
        gradient=np.array([(height(v+d)-height(v-d))/(2.*eps) for d in np.eye(3)*eps])
        if not np.all(np.isfinite(gradient)):
            return None
        return cls(v.copy(),gradient,gap,minimum)

    def height(self,velocity):
        return self.clearance+float(self.gradient@(velocity-self.desired))

    def penalty(self,velocity):
        return max(0.,self.minimum-self.height(velocity))/.006


def task(air,event,goal):
    y=air.state(event['time'])
    if goal is not None:
        out=shoot(np.asarray(goal['point'])-y[:3],goal['time']-event['time'],steps=56)
    else:
        out=np.asarray(event['outgoing'])
    n=out-y[3:]
    return Aim(y[:3],y[3:],out,n/np.linalg.norm(n))


def basis(hand,t,span):
    """Two smooth torque profiles per hitting-arm joint, one early and one late."""
    n=len(t)-1
    j=15 if hand=='left' else 22
    a=np.zeros((14,n,29))
    phase=(.5*(t[1:]+t[:-1])-t[0])/(t[-1]-t[0])
    identity=np.eye(7)[:,None,:]*span[None,None,j:j+7]
    a[:7,:,j:j+7]=identity*np.sin(np.pi*phase)[None,:,None]
    a[7:,:,j:j+7]=identity*(.5-.5*np.cos(np.pi*phase))[None,:,None]
    return a


def swing_modes(hand,t,span,variant):
    """Alternative bases for a single future swing from a fixed current state."""
    base=basis(hand,t,span)
    if not variant:
        return base
    if variant in (1,2):
        skip=min(len(t)-3,max(1,round((len(t)-1)*(.19 if variant==1 else .39))))
        return np.pad(basis(hand,t[skip:],span),((0,0),(skip,0),(0,0)))
    if variant==3:
        phase=(.5*(t[1:]+t[:-1])-t[0])/(t[-1]-t[0])
        w=np.sin(2.*np.pi*phase)[None,:,None]
        return np.concatenate([base,base*w])
    raise ValueError('Unknown swing mode')


def final_modes(hand,n,span):
    """Local wrist and shoulder speed corrections over the last four updates."""
    j=15 if hand=='left' else 22
    modes=np.zeros((14,n,29))
    width=min(n,4)
    scale=np.eye(7)*span[None,j:j+7]
    modes[:7,-1,j:j+7]=scale
    modes[7:,-width:-1,j:j+7]=scale[:,None,:]
    return modes


def chain_modes(hand,t,span):
    """Counter-rotate the trunk and change the acceleration of the arm.

    These smooth feedforward perturbations vanish at swing boundaries.
    Zero mean over the control intervals avoids a sustained waist target.
    The forward solve still includes torso feedback, contacts and torque
    limits. The loaded foot can react to a fast swing.
    """
    if hand not in ('left','right') or len(t)<3 or np.any(np.diff(t)<=0):
        raise ValueError('Expected a hand and increasing control times')
    # Use the exact integral average on each interval for nonuniform clocks.
    theta=(t-t[0])*(2.*np.pi/(t[-1]-t[0]))
    a=-np.diff(np.cos(theta))/np.diff(theta)
    j=15 if hand=='left' else 22
    idx=np.r_[j:j+7,12:15]
    modes=np.zeros((10,len(a),29))
    modes[np.arange(10),:,idx]=(span[idx]*np.r_[np.full(7,.87),np.full(3,.28)])[:,None]*a
    return modes


def correction(A,e,reg,cap):
    v=-A.T@np.linalg.solve(A@A.T+reg*np.eye(len(e)),e)
    return v*min(1.,cap/max(1.e-12,np.linalg.norm(v)))


def string_residual(delta,rotation,sign,fraction=0.):
    """Only penalize lateral error beyond a safe part of the true ellipse.

    The physical contact test is unchanged. Depth still has a sharp equality
    target. The 0.3 micrometre advance avoids sampling the contact one tick late.
    """
    face=sign*rotation[:,2]
    depth=delta@face
    tangent=delta-depth*face
    if fraction:
        radial=np.linalg.norm((tangent@rotation[:,:2])/RADIUS)
        scale=max(0.,1.-fraction/max(1.e-9,radial))
    else:
        scale=max(0.,1.-.045/max(1.e-9,np.linalg.norm(tangent)))
    return tangent*(scale/.009)+(depth-.0000003)*face/.0012


def range_residual(poses,limits,margin):
    """Signed peak excursion on each axis, including the swing interior."""
    lower=limits[:,0]+margin
    upper=limits[:,1]-margin
    lo=np.minimum(0.,poses.min(1)-lower)
    hi=np.maximum(0.,poses.max(1)-upper)
    return np.where(hi>abs(lo),hi,lo)/.025


def _stopping_position(q,v,seconds):
    if not 0.<=seconds<=.04:
        raise ValueError('Expected a braking preview of at most 40 ms')
    return q+seconds*v*np.minimum(np.abs(v)/54.,1.)


def stop_excess(q,v,limits,seconds):
    """Worst predicted violation in radians, ignoring the planning margin."""
    end=_stopping_position(q,v,seconds)
    return float(np.maximum(limits[:,0]-end,end-limits[:,1]).max(initial=0.))


def braking_residual(q,v,limits,margin,seconds):
    """Estimate the arm's remaining travel when the racket hits.

    For moderate speeds assume stopping distance proportional to squared
    speed, then cap the forecast time at the requested lookahead. This is a
    soft planning term only. Joint state and motor limits remain untouched.
    """
    endpoint=_stopping_position(q,v,seconds)
    return range_residual(endpoint[:,None,:],limits,margin)


def bounded_step(A,e,p,reg,cap,radius):
    """Damped least squares on a ball centred on the original swing.

    Clipping p + dx directly can discard a change of direction when most
    of the budget is spent in an old, now redundant direction. Introduce
    the multiplier for ||p + dx|| instead. The dual system only has as
    many rows as the task and joint-limit errors (usually 7 or 14).
    """
    dx=correction(A,e,reg,cap)
    if np.linalg.norm(p+dx)<=radius:
        return dx
    gram=A@A.T
    eye=np.eye(len(e))
    ap=A@p
    def proposal(lam):
        fraction=reg/(reg+lam)
        return fraction*p+A.T@np.linalg.solve(gram+(reg+lam)*eye,(1.-fraction)*ap-e)
    lo=0.
    # The positive semidefinite Hessian gives this upper bound on the
    # multiplier needed to put the proposal inside the ball.
    hi=max(reg,np.linalg.norm(A.T@(ap-e)+reg*p)/radius)
    for _ in range(31):
        mid=.5*(lo+hi)
        if np.linalg.norm(proposal(mid))>radius:
            lo=mid
        else:
            hi=mid
    dx=proposal(hi)-p
    return dx*min(1.,cap/max(1.e-12,np.linalg.norm(dx)))


def reduced_clock(steps,divider):
    """Preserve cumulative time to within half a coarse tick, including hits."""
    edges=np.rint(np.r_[0,np.cumsum(steps)]/divider).astype(int)
    return np.diff(edges)


def anchor(nominal,coarse):
    """Approximate tangent variation about the *fine* physical trajectory.

    The first coarse rollout is a local origin. Its absolute positions,
    orientations, velocities and contact timing cannot become a trial.
    """
    diff=coarse[1:]-coarse[0]
    result=nominal+diff
    quat=result[:,:,3:7]
    quat/=np.linalg.norm(quat,axis=-1,keepdims=True).clip(1.e-10)
    return result


def iterate(evaluate,width,loops,trim,fast=False,reach=0.,jacobian=None,*,polish=14,initial=None,
            proposal=None,report=None,adaptive=False):
    """Trust-region updates with optional one-sided and secant derivatives.

    Only the derivative computation changes in the accelerated solver. A
    change is accepted only after a complete physical forward evaluation.
    If a secant stops predicting the improvement, recompute the derivatives.
    """
    if reach and not .66<=reach<=2.6:
        raise ValueError('Invalid swing correction budget')
    if initial is not None and (loops or np.shape(initial)!=(width+polish,)):
        raise ValueError('Warm start requires a full swing vector and only refinement steps')
    params=np.zeros(width) if initial is None else np.array(initial,copy=True)
    if proposal is not None:
        if initial is not None or np.shape(proposal)!=(width,) or not np.isfinite(proposal).all():
            raise ValueError('Expected a finite initial swing in the current basis')
        candidates=np.array([0.,.55,1.])[:,None]*np.asarray(proposal)[None]
        candidates/=np.maximum(1.,np.linalg.norm(candidates,axis=1,keepdims=True)/(reach or .66))
        residuals=evaluate(candidates)
        scores=np.linalg.norm(residuals,axis=1)
        pick=int(np.argmin(scores))
        if not scores[pick]<.95*scores[0]:
            pick=0
        params,e=candidates[pick],residuals[pick]
        if report is not None:
            report.update(cold_cost=float(scores[0]),prior_index=pick,prior_costs=scores[1:].tolist())
    else:
        e=evaluate(params[None])[0]
    history=[float(np.linalg.norm(e))]
    trial_steps=np.array([1.,.75,.5,.3,.18,.08,.035,.012,.004])
    reg=.05
    radius=min(.94,.55*reach) if reach else .66
    A=None
    central_key=None
    central=None
    refresh=False
    saved=0
    stalled=0
    one_key=None
    one=None
    if adaptive and not fast:
        raise ValueError('The adaptive derivative requires accelerated aiming')
    for step in range(loops+trim):
        if np.linalg.norm(e)<(.0024 if fast else .00045):
            break
        if step==loops:
            if initial is None:
                params=np.r_[params,np.zeros(polish)]
            reg=.006
            radius=reach or 1.42
            A=None
            stalled=0
        i=step if step<loops else step-loops
        if adaptive and i>=4 and stalled>=3 and history[-1]>.025:
            # End only this basis. Late wrist and waist modes still get a
            # fresh Jacobian and can escape a stationary shoulder solution.
            if step<loops and trim:
                continue
            break
        if A is None:
            eps=(.00035,.00009,.000025,.000006)[min(3,i)]
            if fast and not refresh and jacobian is not None and history[-1]>.04:
                try:
                    A=jacobian(params,min(eps,.000022))
                    if not np.isfinite(A).all():
                        raise FloatingPointError('Nonfinite tangent')
                except FloatingPointError:
                    # A coarse contact transition can be numerically unstable
                    # even when the full-rate evaluation is well conditioned.
                    refresh=True
            if A is None and adaptive and stalled<2:
                # A rejected coarse tangent first gets a new derivative
                # through the native 0.5 ms plant. Only double the number
                # of probes if that one-sided approximation also stalls.
                h=min(eps,.000011 if refresh else .000022)
                key=(h,params.tobytes())
                if key!=one_key:
                    one=((evaluate(params+h*np.eye(len(params)))-e)/h).T
                    one_key=key
                A=one
            elif A is None and fast and not refresh:
                h=min(eps,.000022)
                A=((evaluate(params+h*np.eye(len(params)))-e)/h).T
            elif A is None:
                # A rejected step changes regularization but not the
                # candidate. If epsilon is unchanged these deterministic
                # full-rate G1 rollouts are bitwise identical. Do not reuse
                # secants or a one-sided/coarse derivative for this branch.
                key=(eps,params.tobytes())
                if key!=central_key:
                    block=eps*np.eye(len(params))
                    trial=evaluate(params+np.vstack([block,-block]))
                    central=((trial[:len(params)]-trial[len(params):])/(2.*eps)).T
                    central_key=key
                A=central
            saved=0
        if reach:
            delta=bounded_step(A,e,params,reg,.38 if step<loops else .62,radius)
        else:
            delta=correction(A,e,reg,.30 if step<loops else .55)
        sizes=trial_steps if not fast or refresh else trial_steps[[0,2,4,6]]
        prop=params+sizes[:,None]*delta
        prop/=np.maximum(1.,np.linalg.norm(prop,axis=1,keepdims=True)/radius)
        ys=evaluate(prop)
        cost=np.linalg.norm(ys,axis=1)
        j=int(np.argmin(cost))
        stalled=stalled+1 if cost[j]>=history[-1]*.99985 else 0
        secant=None
        if cost[j]<np.linalg.norm(e):
            if fast:
                dx=prop[j]-params
                dy=ys[j]-e
                dev=dy-A@dx
                # A small successful correction in the same contact mode.
                if (saved<2 and cost[j]<.55*history[-1] and dx@dx>1.e-14
                        and np.linalg.norm(dev)<.46*np.linalg.norm(dy)):
                    secant=A+np.outer(dev,dx)/(dx@dx)
                    saved+=1
                refresh=cost[j]>.84*history[-1]
            params,e=prop[j],ys[j]
            reg=max(.0000003,reg*(.12 if sizes[j]>=.5 else 1.2))
        else:
            reg=min(500.,reg*8.)
            refresh=True
        A=secant
        history.append(float(np.linalg.norm(e)))
    return params,history,e


def follow_ticks(hits,contact,requested):
    """Preview only reserved controls, leaving subsequent impacts independent."""
    if not 0<=requested<=8:
        raise ValueError('Expected 0 to 8 follow-through ticks')
    length=min(requested,len(hits)-1-contact)
    other=np.flatnonzero(hits[contact+1:contact+length+1,0])
    return int(other[0]) if len(other) else length


def follow_risk(q,v,limits,dt,margin=0.):
    """Signed worst excursion for each joint including sub-tick reversals.

    Use Hermite extrema only to score a prospective motor command. Neither
    the contact detector nor the simulator consumes interpolated states.
    """
    dt=np.asarray(dt,dtype=float)
    if (q.ndim!=3 or q.shape!=v.shape or dt.shape!=(q.shape[1]-1,)
            or limits.shape!=(q.shape[-1],2) or not np.all(dt>0)):
        raise ValueError('Inconsistent follow-through samples')
    dq=np.diff(q,axis=1)
    v0=v[:,:-1]*dt[None,:,None]
    v1=v[:,1:]*dt[None,:,None]
    a=v0+v1-2*dq
    b=3*dq-2*v0-v1
    # Solve 3 a x^2 + 2 b x + v0 = 0. Use the root with larger
    # numerator and Vieta for the second to avoid cancellation.
    det=b*b-3*a*v0
    num=-b-np.copysign(np.sqrt(np.maximum(0.,det)),b)
    x=np.divide(num,3*a,out=np.zeros_like(num),where=(a!=0.)&(det>=0.))
    y=np.divide(v0,num,out=np.zeros_like(num),where=(num!=0.)&(det>=0.))
    low=q.min(1)
    high=q.max(1)
    for u in (x,y):
        u=np.clip(u,0.,1.)
        pos=q[:,:-1]+u*(v0+u*(b+u*a))
        low=np.minimum(low,pos.min(1))
        high=np.maximum(high,pos.max(1))
    lo=np.minimum(0.,low-limits[:,0]-margin)
    hi=np.maximum(0.,high-limits[:,1]+margin)
    return np.where(hi>abs(lo),hi,lo)


def accept_follow(before,after,contact,trial):
    """Guard accuracy of the actual racket task when adjusting braking."""
    return (after<before and np.linalg.norm(trial[:7])<=max(.045,np.linalg.norm(contact[:7])))


def contact_risk(probe,x):
    """L2 norm of non-floor overlaps in excess of 2 mm at each pose."""
    if probe is None:
        return np.zeros(x.shape[:-1])
    return np.sqrt(probe(x))*.0035


def accept_clearance(before,after,old,new,contact,trial):
    """Require a real improvement without trading wrist safety for separation."""
    return (after<=max(.015,before+.004) and new<=max(.008,old+.001)
            and (after<before or new<old-.0005)
            and np.linalg.norm(trial[:7])<=max(.045,np.linalg.norm(contact[:7])))


def swing_batch(model,state,warm,path,commands,steps,gain,cap,*,recoil=None,contact=None):
    """Reuse only *identical* motor prefixes of late wrist perturbations.

    A finite-difference block contains many copies of the same run-up.
    These rollouts have one initial state, linear feedback and nominal
    motion in common. Split only at servo ticks, including the exact
    acceleration warm start. The real plant is never rewound.
    """
    batch,n=commands.shape[:2]
    shift=np.zeros((n,29))
    shared=[]
    split=(n if contact is None else contact)-4
    if batch>=8 and split>=3:
        groups={}
        for i,cmd in enumerate(commands):
            groups.setdefault(cmd[:split].tobytes(),[]).append(i)
        shared=max(groups.values(),key=len)
    if len(shared)<5:
        return model.shoot(state,warm,path,commands,steps,gain,shift,np.zeros(batch),cap,recoil)
    copy=shared[1:]
    unique=np.ones(batch,dtype=bool)
    unique[copy]=False
    initial=model.shoot(state,warm,path,commands[unique],steps,gain,shift,
                        np.zeros(unique.sum()),cap,recoil)
    # The first row of the group precedes all omitted rows.
    first=shared[0]
    tail=model.shoot(initial[0][first,split],initial[2][first,split],path[split:],
                     commands[copy,split:],steps[split:],gain[split:],shift[split:],
                     np.zeros(len(copy)),cap,None if recoil is None else recoil[split:])
    result=[]
    for full,branch in zip(initial,tail,strict=True):
        out=np.empty((batch,*full.shape[1:]),dtype=full.dtype)
        out[unique]=full
        out[copy,:split]=full[first,:split]
        out[copy,split:]=branch
        result.append(out)
    return result


class Arm:
    def __init__(self,player,threads=12,fraction=0.,margin=0.,fast=False,budget=0.,clock=1,
                 chain=False,follow=0,braking=0.,selective=0.,check=0,adaptive=False,net_buffer=0.,
                 self_avoid=0.,sweep=0.,tuck=0.):
        if not player.ddp:
            raise ValueError('Online aiming requires a sampled local feedback controller')
        self.model=Model(player.m,player.mot,threads=threads)
        if not 0.<=fraction<1.:
            raise ValueError('Expected a string-bed radius fraction in [0, 1)')
        self.fraction=fraction
        self.fast=fast
        self.adaptive=adaptive
        self.budget=budget
        self.chain=chain
        if follow and (not 0<follow<=8 or not margin):
            raise ValueError('Follow-through requires 1 to 8 ticks and a joint margin')
        self.follow=follow
        if not 0.<=braking<=.04 or (braking and not margin):
            raise ValueError('A braking preview needs a joint margin and 0 to 40 ms')
        self.braking=braking
        if not 0.<=selective<=.04 or (selective and (not margin or braking)):
            raise ValueError('Use one braking mode, with a positive joint margin')
        self.selective=selective
        if check and (not 0<check<=8 or not margin or braking or selective or follow):
            raise ValueError('Predictive braking needs a margin and exclusive use of 1 to 8 ticks')
        self.check=check
        if clock not in (1,2,3,4,5) or (not fast and clock>1):
            raise ValueError('Reduced derivative clocks require accelerated aiming')
        self.divider=clock
        self.coarse=None
        if clock>1:
            import copy
            m=copy.copy(player.m)
            m.opt.timestep=player.m.opt.timestep*clock
            self.coarse=Model(m,player.mot,threads=threads)
        if not 0.<=margin<.15:
            raise ValueError('Invalid joint limit margin')
        self.margin=margin
        self.player=player
        if not 0.<=tuck<=.045:
            raise ValueError('Free-arm clearance must be in [0, 45] mm')
        self.tuck=tuck
        self.proposal=None
        self.net_buffer=net_buffer
        self.self_avoid=self_avoid
        self.sweep=None
        if sweep:
            from .g1_ddp import BodyCost
            self.sweep=BodyCost(self.model,0.,0.,0.,0.,sweep=sweep)
        self.probe=None
        if self_avoid:
            from .g1_ddp import BodyCost
            if not 0.<self_avoid<=12.:
                raise ValueError('Invalid self-contact penalty')
            if check:
                self.probe=BodyCost(self.model,0.,0.,1.,0.)
        self.d=mujoco.MjData(player.m)

    def shaft_residual(self,states):
        """One residual per interval, starting at the measured pose."""
        return np.sqrt(self.sweep(states)[:,:-1])

    def residual(self,x,aim,sign,net=None):
        m,d,site=self.model.m,self.d,self.model.site
        d.qpos[:]=x[:36]
        d.qvel[:]=x[36:]
        mujoco.mj_fwdPosition(m,d)
        rotation=d.site_xmat[site].reshape(3,3)
        face=sign*rotation[:,2]
        delta=d.site_xpos[site]+face*OFFSET-aim.position
        err=string_residual(delta,rotation,sign,self.fraction)
        n=aim.normal
        point=aim.position-CORK*n
        J,_,response=reaction(m,d,site,n,point)
        speed=required_speed(aim.incoming,aim.outgoing,n,response)
        value=np.r_[err,(face-n)/.012,(n@J@d.qvel-speed)/.18]
        if net is not None:
            from .g1_rally import exchange
            # Estimate the normal where the cork meets the strings within
            # one servo interval. Positive depth means an earlier crossing.
            velocity=J@d.qvel
            shift=np.clip(-(delta@face)/max(1.,(velocity-aim.incoming)@face),-.00075,.00075)
            spin=np.empty_like(J)
            mujoco.mj_jacSite(m,d,None,spin,site)
            axis=face+shift*np.cross(spin@d.qvel,face)
            axis/=np.linalg.norm(axis)
            outgoing,_=exchange(aim.incoming,velocity,axis,response)
            value=np.r_[value,net.penalty(outgoing)]
        return value

    def select(self,begin,end,aim,loops,trim,retries=0):
        """Compare motor requests in scratch worlds without rewinding play."""
        if not 0<=retries<=3:
            raise ValueError('Expected 0 to 3 swing retries')
        segment=self.player.u[begin:end]
        original=segment.copy()
        best=None
        costs=[]
        elapsed=0.
        for i in range(retries+1):
            try:
                result=self.solve(begin,end,aim,loops,trim,i)
                costs.append(result['cost'][-1])
                elapsed+=result['sec']
                if best is None or costs[-1]<best['cost'][-1]:
                    best=dict(result,selected=i)
                    commands=segment.copy()
            finally:
                segment[:]=original
            if costs[-1]<.004:
                break
        segment[:]=commands
        return dict(best,attempts=costs,sec=elapsed)

    def solve(self,begin,end,aim,loops=8,trim=0,variant=0):
        start=time.perf_counter()
        p=self.player
        d=p.d
        model=self.model
        sign=p.plan['hits'][end,0]
        if sign==0. or begin+1>=end:
            raise ValueError('Empty swing endpoint')
        contact=end-begin
        follow=follow_ticks(p.plan['hits'],end,self.follow)
        stop=end+follow
        path=np.column_stack([p.nom[begin:stop+1],p.speed[begin:stop+1]])
        state=np.r_[d.qpos,d.qvel]
        warm=d.qacc_warmstart.copy()
        steps=np.diff(p.index[begin:stop+1])
        U=p.u[begin:stop].copy()
        K=p.K[begin:stop]*p.scale
        modes=swing_modes(p.hand,p.index[begin:end+1],model.span,variant)
        width=len(modes)
        if trim:
            modes=np.concatenate([modes,final_modes(p.hand,end-begin,model.span)])
            if self.chain:
                chain=chain_modes(p.hand,p.index[begin:end+1],model.span)
                modes=np.concatenate([modes,chain])
        # The original gain was designed to reject deviations from the old
        # face orientation. Keep that feedback on the legs, trunk and free
        # arm, and solve for the actual motor input of the striking arm.
        limit=p.cap if p.cap>0 else 1000.
        # The scratch rollout alone uses nominal recoil. The real world
        # exchanges momentum only when a swept string contact occurs.
        recoil=None
        if follow:
            modes=np.pad(modes,((0,0),(0,follow),(0,0)))
            self.d.qpos[:]=path[contact,:36]
            mujoco.mj_fwdPosition(model.m,self.d)
            _,response,_=reaction(model.m,self.d,model.site,aim.normal,
                                   aim.position-CORK*aim.normal)
            recoil=np.zeros((len(steps),35))
            recoil[contact]=-response*MASS*((aim.outgoing-aim.incoming)@aim.normal)
        _,base,_=model.shoot(state,warm,path,U,steps,K,np.zeros_like(U),[0.],limit,recoil)
        tuck=None
        tuck_report={}
        if self.tuck:
            from .g1_tuck import prepare
            tuck,tuck_report=prepare(model,state,warm,path[:contact+1],U[:contact],
                                     steps[:contact],K[:contact],limit,base[0,:contact],
                                     p.hand,self.tuck,lambda x:self.residual(x,aim,sign))
            if tuck is not None:
                U[:contact]+=tuck
                _,base,_=model.shoot(state,warm,path,U,steps,K,np.zeros_like(U),[0.],limit,recoil)
        j0=15 if p.hand=='left' else 22
        arm=slice(j0,j0+7)
        U[:contact,arm]=base[0,:contact,arm]
        original=K.copy()
        K[:contact,arm,:]=0.
        def rollout(params,scene=model,ticks=None):
            if ticks is None:
                ticks=steps
            command=U+np.einsum('bp,ptu->btu',params,modes[:params.shape[1]])
            if self.fast and params.shape[1]>width:
                return swing_batch(scene,state,warm,path,command,ticks,K,limit,
                                   recoil=recoil,contact=contact)
            return scene.shoot(state,warm,path,command,ticks,K,np.zeros_like(U),
                               np.zeros(len(params)),limit,recoil)
        braking=self.braking
        future=None
        net=NetGuard.prepare(aim,self.net_buffer)
        def residuals(pred):
            impact=np.array([self.residual(x,aim,sign,net) for x in pred[:,contact]])
            if self.sweep is not None:
                impact=np.column_stack([impact,self.shaft_residual(pred)])
            if self.margin:
                motion=pred[:,1:,7+j0:14+j0]
                limit=model.m.jnt_range[1+j0:8+j0]
                terms=[impact,range_residual(motion,limit,self.margin)]
                if future is not None:
                    terms.append(future(pred,self.margin)/.025)
                    if self.probe is not None:
                        # Keep residual size fixed when contact pairs change.
                        gap=contact_risk(self.probe,pred[:,1:])
                        terms.append(self.self_avoid*np.maximum(0.,gap-.006)/.009)
                if braking:
                    terms.append(braking_residual(pred[:,contact,7+j0:14+j0],
                                 pred[:,contact,42+j0:49+j0],limit,self.margin,braking))
                if self.chain:
                    terms.append(range_residual(pred[:,1:,19:22],model.m.jnt_range[13:16],
                                                self.margin))
                return np.column_stack(terms)
            return impact
        cache={}
        counts=[0,0]
        def evaluate(params):
            counts[0]+=len(params)
            pred,_,_=rollout(params)
            if self.coarse is not None:
                cache.clear()
                cache.update((row.tobytes(),x) for row,x in zip(params,pred,strict=True))
            return residuals(pred)
        jacobian=None
        if self.coarse is not None:
            ticks=reduced_clock(steps,self.divider)
            if np.all(ticks>0):
                def jacobian(params,h):
                    counts[1]+=len(params)+1
                    center=cache.get(params.tobytes())
                    if center is None:
                        counts[0]+=1
                        center=rollout(params[None])[0][0]
                    probe=params+h*np.eye(len(params)+1,len(params),k=-1)
                    perturbed=rollout(probe,self.coarse,ticks)[0]
                    states=anchor(center,perturbed)
                    return ((residuals(states)-residuals(center[None]))/h).T
        proposal=None
        if self.proposal is not None and not variant:
            proposal=self.proposal(p.names[p.last_stroke],state,aim,base[0,:contact],model.span)
        prior_report={}
        if tuck_report:
            prior_report['free_arm']=tuck_report
        params,history,e=iterate(evaluate,width,loops,trim,self.fast,self.budget,jacobian,
                                 polish=len(modes)-width,proposal=proposal,report=prior_report,
                                 adaptive=self.adaptive)
        # Restore feedback around the new local solution. No body state is
        # written to the simulator, only the upcoming servo references.
        pred,cmd,last_warm=rollout(params[None])
        safety={}
        check=follow_ticks(p.plan['hits'],end,self.check) if self.check and trim else 0
        if check:
            # One nominal continuation is much cheaper than differentiating
            # the extra 50 ms at every Newton step. Include the reserved
            # servo feedback and the impulse from this candidate's racket.
            stop=end+check
            starts=pred[0,contact]
            self.d.qpos[:]=starts[:36]
            mujoco.mj_fwdPosition(model.m,self.d)
            _,response,_=reaction(model.m,self.d,model.site,aim.normal,
                                   aim.position-CORK*aim.normal)
            kick=np.zeros((check,35))
            kick[0]=-response*MASS*((aim.outgoing-aim.incoming)@aim.normal)
            extra=np.diff(p.index[end:stop+1])
            dt=extra*model.m.opt.timestep
            ref=np.column_stack([p.nom[end:stop+1],p.speed[end:stop+1]])
            gain=p.K[end:stop]*p.scale
            more=p.u[end:stop]
            extension=model.shoot(starts,last_warm[0,contact],ref,more,extra,gain,
                                  np.zeros_like(more),[0.],limit,kick)[0]
            ranges=model.m.jnt_range[1+j0:8+j0]
            def risk(traj,margin=0.):
                return follow_risk(traj[:,:,7+j0:14+j0],traj[:,:,42+j0:49+j0],ranges,dt,margin)
            excess=float(np.abs(risk(extension)).max())
            safety=dict(predicted_excess=excess,brake_updated=False,check_ticks=check)
            collision=0.
            if self.probe is not None:
                continuation=np.concatenate([pred[:,1:contact],extension],axis=1)
                collision=float(contact_risk(self.probe,continuation).max())
                safety['predicted_self_m']=collision
            if excess>.015 or collision>.008:
                future=lambda x,m:risk(x[:,contact:],m)
                modes=np.pad(modes,((0,0),(0,check),(0,0)))
                U=np.vstack([U,more])
                K=np.concatenate([K,gain])
                path=np.vstack([path,ref[1:]])
                recoil=np.pad(kick,((contact,0),(0,0)))
                steps=np.r_[steps,extra]
                if jacobian is not None:
                    ticks=reduced_clock(steps,self.divider)
                    if not np.all(ticks>0):
                        jacobian=None
                cache.clear()
                initial=np.pad(params,(0,len(modes)-len(params)))
                alt,loss,err=iterate(evaluate,width,0,trim,self.fast,self.budget,jacobian,
                                      polish=len(modes)-width,initial=initial,adaptive=self.adaptive)
                alt_pred,alt_cmd,_=rollout(alt[None])
                after=float(np.abs(future(alt_pred,0.)).max())
                safety.update(trial_excess=after)
                if self.probe is not None:
                    after_body=float(contact_risk(self.probe,alt_pred[:,1:]).max())
                    safety['trial_self_m']=after_body
                    accept=accept_clearance(excess,after,collision,after_body,e,err)
                else:
                    accept=accept_follow(excess,after,e,err)
                if loss[-1]<loss[0] and accept:
                    safety.update(brake_updated=True,after_excess=after)
                    pred,cmd,params,e=alt_pred,alt_cmd,alt,err
                    history.extend(loss)
        if self.selective and trim:
            ranges=model.m.jnt_range[1+j0:8+j0]
            def excursion(x):
                return stop_excess(x[0,contact,7+j0:14+j0],x[0,contact,42+j0:49+j0],
                                   ranges,self.selective)
            excess=excursion(pred)
            safety=dict(predicted_excess=excess,brake_updated=False)
            if excess>.015:
                # Keep the feasible face and speed as the starting point. A new
                # motion is accepted only after a full-rate dynamics rollout.
                braking=self.selective
                initial=np.pad(params,(0,len(modes)-len(params)))
                alt,loss,err=iterate(evaluate,width,0,trim,self.fast,self.budget,jacobian,
                                      polish=len(modes)-width,initial=initial,adaptive=self.adaptive)
                alt_pred,alt_cmd,_=rollout(alt[None])
                if (excursion(alt_pred)<excess and loss[-1]<loss[0]
                        and np.linalg.norm(err[:7])<=max(.045,np.linalg.norm(e[:7]))):
                    safety.update(brake_updated=True,after_excess=excursion(alt_pred))
                    pred,cmd,params,e=alt_pred,alt_cmd,alt,err
                    history.extend(loss)
        if tuck is not None:
            p.u[begin:end]+=tuck
        p.u[begin:end,arm]=compensate(model,path[:contact],cmd[0,:contact],pred[0,:contact],
                                      original[:contact],limit)[:,arm]
        if self.chain and len(params)>width:
            # The waist kept its feedback throughout the trial, so add only
            # the feedforward offset. The leg targets are never touched.
            p.u[begin:end,12:15]+=np.einsum('p,ptu->tu',params,modes[:,:contact,12:15])
        return dict(first=int(begin),last=int(end),iterations=len(history)-1,
                    cost=history,change=float(np.linalg.norm(params)),
                    sec=round(time.perf_counter()-start,5),residual=e.tolist(),probes=counts,
                    **prior_report,**safety)


def lead_time(events,i,lead,full_smash,power=0.,drive=0.,lift=0.):
    """Allocate preparation according to stroke family and expected height."""
    if not 0.<=lift<=.36:
        raise ValueError('Lift lead must be between 0 and 360 ms')
    if not 0.<=drive<=.36:
        raise ValueError('Drive lead must be between 0 and 360 ms')
    if not 0.<=full_smash<=.36:
        raise ValueError('Full smash lead must be between 0 and 360 ms')
    if not 0.<=power<=.12:
        raise ValueError('Power preparation increment must be between 0 and 120 ms')
    extra=0.
    if power:
        speed=np.linalg.norm(events[i]['outgoing'])
        if not np.isfinite(speed):
            raise ValueError('Expected a finite requested stroke')
        extra=power*float(np.clip((speed-45.)/20.,0.,1.))
    wanted=max(lead+extra,full_smash if events[i].get('category')=='Smash(Full-length)' else 0.)
    if (lift and i and events[i].get('category') in ('Lift','Lift Return of Serve')
            and events[i]['point'][2]<=1.05):
        wanted=max(wanted,lift)
    if drive and i and events[i].get('category')=='Drive':
        # Reserve the compact swing for fast exchanges at the net.
        if events[i]['time']-events[i-1]['time']>=1.2:
            wanted=max(wanted,drive)
    if wanted<=lead:
        return lead
    since=events[i]['time']-(events[i-1]['time'] if i else 0.)
    return max(lead,min(wanted,since-.02))


class RallyAimer:
    def __init__(self,players,hits,lead=.091,loops=8,recover=0.,preview=30,trim=0,fraction=0.,
                 retries=0,placement=None,margin=0.,fast=False,budget=0.,clock=1,chain=False,
                 guard=0.,brake=0.,follow=0,braking=0.,selective=0.,check=0,rescue=0.,
                 full_smash=0.,power=0.,net_buffer=0.,self_avoid=0.,drift=0.,lock=0.,drive=0.,
                 shaft=0.,sweep=0.,lift=0.,tuck=0.):
        self.retries=retries
        self.placement=placement
        self.arms=[Arm(p,fraction=fraction,margin=margin,fast=fast,budget=budget,clock=clock,
                       chain=chain,follow=follow,braking=braking,selective=selective,check=check,
                       net_buffer=net_buffer,self_avoid=self_avoid,sweep=sweep,tuck=tuck)
                   for p in players]
        self.schedule=[]
        self.events=[]
        self.loops=loops
        self.trim=trim
        self.traces=[]
        self.ptr=0
        for i,e in enumerate(hits):
            side=e['side']
            p=players[side]
            t=e['time']
            if t>p.index[-1]*p.dt+.001:
                break
            end=np.argmin(abs(p.index*p.dt-t))
            if abs(p.index[end]*p.dt-t)>.001 or p.plan['hits'][end,0]==0.:
                raise ValueError('Strike time does not match control reference')
            windup=lead_time(hits,i,lead,full_smash,power,drive,lift)
            begin=int(np.searchsorted(p.index*p.dt,t-windup))
            self.events.append(dict(e,time=float(p.index[end]*p.dt)))
            self.schedule.append((side,begin,end))
            self.traces.append(int(p.index[begin]))
        self.hits=hits
        self.log=[]
        if (guard or brake or rescue or self_avoid or drift or lock or shaft or sweep) and not recover:
            raise ValueError('Preparation and braking require an active balance controller')
        self.balance=[Balance(p,preview,threshold=recover,guard=guard,brake=brake,rescue=rescue,
                              self_avoid=self_avoid,drift=drift,lock=lock,shaft=shaft,sweep=sweep)
                      for p in players] if recover else []
        self.blocked=[-1,-1]

    def observe(self,k,air,count):
        for side,bal in enumerate(self.balance):
            bal.observe(k,k<=self.blocked[side])
        if self.ptr>=len(self.schedule) or k!=self.traces[self.ptr]:
            return
        i=self.ptr
        self.ptr+=1
        if count!=i:
            return
        side,begin,end=self.schedule[i]
        e=self.events[i]
        goal=None
        if i+1<len(self.events):
            goal=self.events[i+1]
        elif i+1<len(self.hits):
            goal=self.hits[i+1]
        if goal is not None and self.placement is not None:
            actors=[a.player.d.qpos[:3].copy() for a in self.arms]
            incoming=air.state(e['time'])
            previous=self.events[i-1]['category'] if i else None
            goal,detail=self.placement.propose(e,goal,actors,previous,incoming[:3])
            self.placement.log.append(dict(index=i+1,**detail))
        aim=task(air,e,goal)
        if np.linalg.norm(aim.position-np.asarray(e['point']))>.52:
            return
        if self.balance and self.balance[side].lock:
            self.balance[side].before_swing(k,begin,end)
        info=self.arms[side].select(begin,end,aim,self.loops,self.trim,self.retries)
        self.blocked[side]=int(self.arms[side].player.index[end])
        record=dict(index=i+1,side=side,position=aim.position,outgoing=aim.outgoing,**info)
        self.log.append(record)
        print(f"aim {i+1}   {info['cost'][0]:.5f} -> {info['cost'][-1]:.5f}"
              f"   delta={info['change']:.5f}   sec={info['sec']:.3f}",flush=True)

def guard_error(dx,hand):
    """Additional approach triggers in the same units as the balance threshold."""
    j=21 if hand=='left' else 28
    return float(max(.04*np.linalg.norm(dx[j:j+7]),.0025*np.linalg.norm(dx[35+j:42+j]),
                     .067*np.linalg.norm(dx[18:21])))


def guard_index(hits,i,horizon):
    """The next reserved racket contact in the current preview, if any."""
    future=np.flatnonzero(hits[i+1:i+1+horizon,0])
    return int(i+1+future[0]) if len(future) else None


def brake_risk(measured,nominal,limits):
    """Largest excursion in a short extrapolation and future reference.

    Only for triggering the optimizer. In particular, do not truncate
    measured angles, angular rates or nominal setpoints at a joint stop.
    """
    q=measured[7:36]
    next_q=q+.012*measured[42:71]
    hi=np.maximum(np.maximum(q,next_q),nominal[:,7:36].max(0))
    lo=np.minimum(np.minimum(q,next_q),nominal[:,7:36].min(0))
    return float(max(0.,np.max(hi-limits[:,1]),np.max(limits[:,0]-lo)))


def ground_warning(probe,measured,plan,first,horizon):
    """Detect a low hand or limb before contact, even on a perfectly tracked path."""
    if probe is None:
        return False
    x=np.concatenate([measured[None],plan[first+1:first+horizon+1]])
    return bool(np.any(probe(x)>0.))


class Balance:
    """Recompute motor inputs from the observed state after disturbed support.

    The desired path here is the solved trajectory for the same 29 motors.
    The reference has no direct authority over the floating base. Only run
    this correction outside the short interval dedicated to aiming a stroke.
    """
    def __init__(self,player,horizon=30,commit=8,loops=2,threshold=.007,guard=0.,brake=0.,
                 tolerance=0.,settle=False,short_search=False,rescue=0.,linear_stride=1,
                 adaptive_commit=0,limb=0.,self_avoid=0.,drift=0.,lock=0.,shaft=0.,sweep=0.):
        from .g1_ddp import BodyCost,Objective
        self.p=player
        self.model=model=Model(player.m,player.mot,threads=10)
        plan=player.plan
        self.obj=obj=Objective(model,dict(plan,tau=np.zeros_like(plan['v'])),
                               effort=.17,terminal=15.,racket=0.,pose=1.5,rate=1.45)
        obj.U=plan['ctrl'].copy()
        obj.recoil=plan['recoil']
        if drift:
            from .g1_recovery import DriftCost
            obj.drift_cost=DriftCost(drift)
        if not 0.<=lock<=.4:
            raise ValueError('Invalid projected movement limit before swinging')
        self.lock=lock
        self.gain=player.K*player.scale
        self.horizon=horizon
        self.commit=commit
        self.loops=loops
        self.threshold=threshold
        if not 0.<=tolerance<=.060:
            raise ValueError('Invalid predicted tracking tolerance')
        self.tolerance=tolerance
        self.settle=settle
        self.short_search=short_search
        if linear_stride not in (1,2,3,4):
            raise ValueError('Invalid linearization stride')
        self.linear_stride=linear_stride
        if adaptive_commit and not commit<adaptive_commit<=32:
            raise ValueError('Adaptive commit must exceed the base commit and be at most 32')
        self.adaptive_commit=adaptive_commit
        if not 0.<=rescue<=.8:
            raise ValueError('Invalid balance re-planning threshold')
        self.rescue=rescue
        self.rest_ticks=0
        self.forecasts=0
        self.deferred=0
        if not 0.<=guard<=6.:
            raise ValueError('Invalid racket preview weight')
        self.guard=guard
        if not 0.<=brake<=12.:
            raise ValueError('Invalid joint braking weight')
        if not 0.<=limb<=.15:
            raise ValueError('Non-foot clearance must be between 0 and 150 mm')
        self.ground=BodyCost(model,0.,0.,0.,0.,rim=limb,limb=limb) if limb else None
        if not 0.<=self_avoid<=12.:
            raise ValueError('Invalid self-contact penalty')
        self.probe=BodyCost(model,0.,0.,1.,0.) if self_avoid else None
        self.shaft=(BodyCost(model,0.,0.,0.,0.,shaft=1.,sweep=float(bool(sweep)))
                    if shaft or sweep else None)
        self.brake=(BodyCost(model,brake,0.,self_avoid,0.,rim=limb,limb=limb,shaft=shaft,sweep=sweep)
                    if brake else None)
        self.obj.body_cost=(BodyCost(model,0.,0.,self_avoid,0.,rim=limb,limb=limb,shaft=shaft,sweep=sweep)
                            if self_avoid or shaft or sweep else self.ground)
        self.next=0
        self.log=[]

    def before_swing(self,k,begin,end):
        """Cover every tick that the arm solver will reserve, even on a late call."""
        from .g1_recovery import protect
        p=self.p
        if p.step!=begin or not begin<end<=len(p.u) or k!=p.index[begin]:
            raise ValueError('Expected a swing at the current control tick')
        if protect(self.obj.X[begin],np.r_[p.d.qpos,p.d.qvel],self.lock):
            self.observe(k,False,hold=end-begin)

    def observe(self,k,blocked,hold=0):
        from .g1_ddp import window
        p=self.p
        i=p.step
        if i>=len(p.u)-1 or k!=p.index[i] or (not hold and i<self.next) or blocked:
            return
        d=p.d
        x=np.r_[d.qpos,d.qvel]
        dx=self.model.diff(self.obj.X[i],x)
        rho=float(max(np.linalg.norm(dx[:3]),.18*np.linalg.norm(dx[3:6]),
                      .038*np.linalg.norm(dx[35:38]),.009*np.linalg.norm(dx[38:41])))
        hit=guard_index(self.obj.hits,i,self.horizon) if self.guard else None
        if hit is not None:
            rho=max(rho,guard_error(dx,p.hand))
        risk=0.
        if self.brake is not None:
            future=self.obj.X[i:i+min(self.horizon,16)+1]
            risk=brake_risk(x,future,p.m.jnt_range[1:])
        low=ground_warning(self.ground,x,self.obj.X,i,self.horizon)
        collision=0.
        if self.probe is not None:
            future=self.obj.X[i+1:i+1+min(self.horizon,18)]
            collision=float(contact_risk(self.probe,np.vstack([x,future])).max())
        shaft_risk=0.
        if self.shaft is not None:
            future=self.obj.X[i+1:i+1+min(self.horizon,24)]
            shaft_risk=float(.008*np.sqrt(self.shaft(np.vstack([x,future])).max()))
        intervene=risk>.023 or low or collision>.008 or hold>0 or shaft_risk>.004
        if rho<self.threshold and not intervene:
            return
        if self.settle and rho<.065 and not intervene and hit is None:
            from .g1_preview import quiet
            wait=quiet(self)
            if wait:
                self.next=i+wait
                self.rest_ticks+=wait
                return
        if self.tolerance and rho<=self.tolerance and not intervene and hit is None:
            from .g1_preview import defer
            self.forecasts+=1
            if defer(self,self.tolerance):
                self.next=i+min(6,self.commit)
                self.deferred+=1
                return
        cap=p.cap if p.cap>0. else 1000.
        # Retain the already reserved stroke when correcting a loss of
        # balance. The final arm solve still uses the incoming flight.
        weight,cost=self.obj.racket,self.obj.body_cost
        review=None
        try:
            if hit is not None:
                self.obj.racket=self.guard
            if intervene and self.brake is not None:
                self.obj.body_cost=self.brake
            horizon=max(self.horizon,hold+19) if hold else self.horizon
            best,line=window(self.obj,i,x,d.qacc_warmstart,horizon=horizon,
                             loops=max(self.loops,6 if hold else 4) if intervene else self.loops,
                             reg=.5,cap=cap,initial_gain=self.gain,short_search=self.short_search,
                             linear_stride=1 if intervene else self.linear_stride)
            if self.rescue:
                from .g1_recovery import rescue
                # The first sweep linearizes the unmodified forward rollout.
                # If that is already tipping, linearize the upright reference
                # and let the Riccati recursion account for the initial error.
                def alternative():
                    return window(self.obj,i,x,d.qacc_warmstart,horizon=horizon,
                                  loops=max(6,self.loops),reg=.31,cap=cap,
                                  initial_gain=self.gain,use_bridge=True,short_search=True)[0]
                ref=self.obj.X[i:i+len(best['X'])]
                best,review=rescue(ref,best,self.rescue,alternative)
        finally:
            self.obj.racket,self.obj.body_cost=weight,cost
        n=min(self.commit,len(best['U']),5) if intervene else min(self.commit,len(best['U']))
        if hold:
            n=hold
        if self.adaptive_commit and not intervene and hit is None:
            from .g1_preview import committed
            n=committed(self,i,best,n,self.adaptive_commit)
        s=slice(i,i+n)
        p.u[s]=compensate(self.model,self.obj.X[s],best['U'][:n],best['X'][:n],self.gain[s],cap)
        self.next=i+n
        self.log.append(dict(k=k,rho=rho,n=n,before=line[0][0],after=best['cost']))
        if hold:
            self.log[-1]['mode']='swing_support'
        if review is not None:
            self.log[-1]['rescue']=review
        if hit is not None:
            self.log[-1]['racket_at']=hit
        if low:
            self.log[-1]['floor_warning']=True
        if shaft_risk>.004:
            self.log[-1]['shaft_shortfall_m']=shaft_risk
        if collision>.008:
            self.log[-1]['self_warning_m']=collision
        if risk>.023:
            self.log[-1]['brake_rad']=risk
