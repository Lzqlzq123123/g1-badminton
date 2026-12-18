"""Reusable G1 feedback policies for rallying without a video clock.

All poses and impulses used in this module are references for local motor
controllers. The live simulator never installs a new pose between strokes.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import brentq,least_squares


def equilibrium(m,mot,hand,home):
    """Solve the six unactuated equilibrium equations under two-foot support."""
    if hand not in ('left','right') or len(home)!=2 or home[0]==0.:
        raise ValueError('Home must be on one court half')
    d=mujoco.MjData(m)
    q=m.qpos0.copy()
    q[:2]=home
    q[3:7]=[1.,0.,0.,0.] if home[0]<0. else [0.,0.,0.,1.]
    q[7:22]=[-.41,.15,.03,.74,-.405,-.15,-.41,-.15,-.03,.74,-.405,.15,0.,0.,0.]
    for j,s in ((22,1.),(29,-1.)):
        q[j:j+7]=([-.63,.84*s,-.16*s,.49,-.16*s,.17,-.06*s]
                  if (hand=='left')==(s>0.) else [-.32,.82*s,-.04*s,.75,-.21*s,.07,0.])
    def residual(u):
        d.qpos[:]=q
        d.qpos[2]=u[0]
        d.qpos[[11,17]]+=u[1]
        d.qpos[[12,18]]+=u[2]
        d.qvel[:]=0.
        d.qacc[:]=0.
        mujoco.mj_inverse(m,d)
        return d.qfrc_inverse[2:5].copy()
    height=brentq(lambda h:residual([h,.075,0.])[0],.73,.76)
    opt=least_squares(residual,[height,.075,0.],bounds=([.73,-.05,-.09],[.76,.21,.09]),
                      x_scale=[.001,.008,.008],ftol=1.e-14,xtol=1.e-13,max_nfev=240)
    residual(opt.x)
    tau=d.qfrc_inverse[6:].copy()
    if np.max(abs(d.qfrc_inverse[:6]))>1.e-5 or (abs(tau)>m.actuator_forcerange[mot.a,1]).any():
        raise ArithmeticError('No balanced stance in actuator limits')
    return d.qpos.copy(),d.qpos[7:]+tau/m.actuator_gainprm[mot.a,0]


def swing_seed(grip,ready,point,incoming,outgoing,trials=7):
    """Build a swing candidate for a specified interception in one free flight.

    The redundant arm and waist have many solutions with very different
    joint margins and mechanical advantages. Keep those which leave enough
    travel at the required forward speed. Try both sides of the strings.
    """
    from .g1_fit import stroke_speed
    p,a,b=map(np.asarray,(point,incoming,outgoing))
    n=b-a
    if n.shape!=(3,) or not np.isfinite(n).all() or np.linalg.norm(n)<.1:
        raise ValueError('Expected a nonzero shuttle impulse')
    n=n/np.linalg.norm(n)
    event=dict(point=p,incoming=a,outgoing=b,normal=n)
    cols=grip.index
    s=1. if grip.left else -1.
    x=ready.copy()
    start=ready[cols].copy()
    weight=1./np.array([.58,.26,.29,1.05,.78,1.21,1.16,1.37,.88,.89])
    margin=np.array([.09,.055,.055,.095,.097,.11,.096,.13,.14,.14])
    lb,ub=grip.lower+margin,grip.upper-margin
    rng=np.random.default_rng(254)
    seeds=[start,np.array([-.22*s,0.,-.12,-1.62,.23*s,-.48*s,.15,-.79*s,.2,.4*s]),
           np.array([.51*s,.12*s,.07,-1.16,.42*s,-1.56*s,.21,.9*s,-.1,.72*s]),
           np.array([-.5*s,-.28*s,-.22,-2.45,.59*s,.4*s,1.02,.45*s,.35,-.22*s])]
    for _ in range(max(0,trials-len(seeds))):
        seeds.append(rng.uniform(lb,ub))
    best=None
    for seed in seeds[:trials]:
        for sign in (-1.,1.):
            def err(z):
                x[cols]=z
                pos,axis=grip.at(x,sign)
                return np.r_[(pos-p)/.008,(axis-n)/.007,(z-start)*weight]
            def jac(z):
                x[cols]=z
                _,_,H,N=grip.jacobian(x,sign)
                return np.vstack((H[:,cols]/.008,N[:,cols]/.007,np.diag(weight)))
            fit=least_squares(err,seed.clip(lb,ub),jac=jac,bounds=(lb,ub),
                              ftol=1.e-6,max_nfev=55)
            if np.linalg.norm(fit.fun[:6])>.5:
                continue
            x[cols]=fit.x
            try:
                y=grip.aim(x,p,n,sign,tolerance=1.e-8)
                grip.at(y,sign)
                speed=stroke_speed(grip.m,grip.d,grip.site,event)
                v=grip.swing(y,np.zeros(35),n,speed,lead=.039)
            except ValueError:
                continue
            if any(0 not in grip.m.geom_bodyid[c.geom] for c in grip.d.contact):
                continue
            score=np.sum(((y[cols]-start)*weight)**2)+np.sum((v[cols]/grip.preferred)**2)*1.8
            if best is None or score<best[0]:
                best=(score,y,v,np.r_[sign,p,n,speed])
        if best and best[0]<2.4:
            break
    if best is None:
        raise ValueError('No speed-feasible inverse kinematics solution')
    return best[1:]


def swing_target(grip,ready,point,incoming,outgoing,lead=47,follow=62):
    """A local stroke prior, ending in the same stance without a pose reset."""
    from .motor_assay import render_pose
    from .g1_fit import Target
    if lead<20 or follow<24:
        raise ValueError('Stroke has too little time to accelerate or brake')
    x=render_pose(ready[None])[0]
    y,velocity,hit=swing_seed(grip,x,point,incoming,outgoing)
    prior=Target.constant(ready,lead+follow+1)
    time=prior.t-prior.t[lead]
    width=np.where(time<0.,lead-6,follow-10)*.01
    z=(time/width).clip(-1.,1.)
    phase=.5+.5*np.cos(z*np.pi)
    speed=-.5*np.pi/width*np.sin(z*np.pi)
    pulse=(time/.087)**2
    rate=time*np.exp(-pulse)*phase
    dr=np.exp(-pulse)*((1.-2.*pulse)*phase+time*speed)
    prior.q[:,7:]+=phase[:,None]*(y[6:]-x[6:])+rate[:,None]*velocity[6:]
    prior.v[:,6:]=speed[:,None]*(y[6:]-x[6:])+dr[:,None]*velocity[6:]
    prior.hits[lead]=hit
    return prior


def solve_swing(grip,ready,command,prior,impulse,threads=8,iterations=51,loops=6,commit=16,
                horizon=58,racket=3.4,fade=None,body=(1.41,1.24,1.63,.67),reg=.69,
                pinned=3,pose=1.4,rate=1.24,terminal=14.,effort=.3,archive=None,
                stages=(.05,.19,.58,1.35,2.35),release=.42,hold=0,precondition=0,pieces=1,
                init=None,finish=None,carry=False,limb=0.,close_gaps=0):
    """Solve a reachable controller via inverse dynamics and forward shooting."""
    from .g1_fit import Solver,optimize
    from .g1_ddp import Model,Objective,BodyCost,run,hit_terms
    m,mot=grip.m,grip.mot
    sim=Model(m,mot,threads)
    solver=Solver(m,mot,threads=threads)
    i,=np.flatnonzero(prior.hits[:,0])
    result,history=optimize(solver,prior,iterations,stages,
                            verbose=max(1,iterations//len(stages)),release=release,pinned=pinned,
                            fix_load=False,terminal=hold,init=init)
    plan=dict(result,t=prior.t,hits=prior.hits,impulse=np.zeros_like(prior.t))
    plan['impulse'][i]=impulse
    if archive is not None:
        np.savez_compressed(archive,t=prior.t,hits=prior.hits,desired=prior.q,
                            desired_v=prior.v,on=prior.on,stride=prior.stride,**result)
    obj=Objective(sim,plan,effort=effort,terminal=terminal,racket=racket,recoil=True,pose=pose,rate=rate)
    obj.body_cost=BodyCost(sim,*body,rim=.065,limb=limb)
    # Fade to the static target. No state of a simulated robot is overwritten.
    stop=np.r_[ready if finish is None else finish,np.zeros(35)]
    end=len(obj.X)
    first=i+11 if fade is None else end-int(fade)
    alpha=np.clip((np.arange(end)-first)/(end-first-13),0.,1.)
    alpha=(.5-.5*np.cos(np.pi*alpha))[:,None]
    obj.X+=alpha*(stop-obj.X)
    obj.X[0]=np.r_[ready,np.zeros(35)]
    obj.X[:,3:7]/=np.linalg.norm(obj.X[:,3:7],axis=1,keepdims=True)
    obj.U+=alpha[1:]*(command-obj.U)
    gain=None
    if precondition:
        from .g1_calibrate import fit
        u,gain,defect=fit(sim,obj.X[:,:36],obj.X[:,36:],obj.U,precondition,pieces=pieces)
        print('initial defects',defect,flush=True)
        obj.U=u
    out,log=run(obj,horizon=horizon,commit=commit,loops=loops,reg=reg,log=4,
                initial_gain=gain,pieces=pieces,carry=carry,close_gaps=close_gaps)
    if len(out['t'])!=end:
        raise ArithmeticError('Unstable candidate in free dynamics')
    strike=np.r_[out['q'][i],out['v'][i]]
    error,_=hit_terms(sim,grip.d,strike,prior.hits[i])
    delta=sim.diff(stop,np.r_[out['q'][-1],out['v'][-1]])
    # Stance feedback from a finite horizon about the exact two-support solution.
    F,_=sim.linearize(ready[None],np.zeros((1,35)),command[None],np.array([20]))
    from .g1_ddp import riccati
    H=np.diag(np.r_[obj.Q,obj.R])
    K,_=riccati(np.repeat(F,64,axis=0),np.zeros((64,70)),
               np.tile(H,(65,1,1)),np.zeros((65,99)))
    out.update(standing=command,rest_gain=K[0])
    return out,dict(inverse=history,history=log,residual=error.tolist(),
                    end_position=float(np.linalg.norm(delta[:3])),end_posture=float(np.linalg.norm(delta[3:35])),
                    end_speed=float(np.linalg.norm(delta[35:38])))


def make_example(hand,home,point,incoming,outgoing,folder,*,lead=47,follow=62,**args):
    from .video_grip import Grip
    from .g1_rally import MASS
    import json
    grip=Grip(hand=='left')
    ready,u=equilibrium(grip.m,grip.mot,hand,home)
    reference=swing_target(grip,ready,point,incoming,outgoing,lead,follow)
    impulse=MASS*np.linalg.norm(np.subtract(outgoing,incoming))
    out,doc=solve_swing(grip,ready,u,reference,impulse,**args)
    doc.update(hand=hand,side='near' if home[0]<0. else 'far',home=list(home),lead=lead,follow=follow,
               point=list(point),incoming=list(incoming),outgoing=list(outgoing),options=args)
    folder.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(folder/'control.npz',**out)
    (folder/'metrics.json').write_text(json.dumps(doc,indent=2,allow_nan=False))
    print('residual',np.round(doc['residual'],5),'end',doc['end_position'],doc['end_posture'],doc['end_speed'])
    return out,doc


def orient(x,source_side,source_hand,side,hand):
    """Rigid change of ends and optional sagittal reflection of the G1."""
    y=x.copy()
    direction=1.-2.*(source_side!=side)
    mirror=hand!=source_hand
    linear=np.array([direction,-direction if mirror else direction,1.])
    y[:,:3]*=linear
    y[:,5]-=source_side*np.pi
    if mirror:
        y[:,[3,5]]*=-1.
        leg=np.array([1.,-1.,-1.,1.,1.,-1.])
        arm=np.array([1.,-1.,-1.,1.,-1.,1.,-1.])
        y[:,6:12]=leg*x[:,12:18]
        y[:,12:18]=leg*x[:,6:12]
        y[:,18:21]*=[-1.,-1.,1.]
        y[:,21:28]=arm*x[:,28:35]
        y[:,28:35]=arm*x[:,21:28]
    yaw=np.unwrap(y[:,5])
    y[:,5]=yaw-2.*np.pi*np.rint(np.median(yaw)/(2.*np.pi))+side*np.pi
    return y,linear


def envelope(lead,follow,approach,recover):
    """Blend to the double-support stance and isolate the striking arm."""
    if lead<approach+9 or follow<recover+12 or min(approach,recover)<4:
        raise ValueError('Not enough time for recovery')
    t=np.arange(lead+follow+1)
    u=np.minimum((t-6.)/approach,(lead+follow-9.-t)/recover).clip(0.,1.)
    a=.5-.5*np.cos(np.pi*u)
    b=.5+.5*np.cos(np.pi*((abs(t-lead)-11.)/26.).clip(0.,1.))
    return a,b


def stroke_prior(grip,ready,hand,lead,follow,trial,meta,index,approach,recover,
                 space,offset,fi,fo,prev,dest,tempo=1.,stride=1.,style=1.,rebound=False):
    """Convert one *training* stroke to an isolated skill with a common stance.

    Transfer only the selected robot's biomechanics. An input velocity and
    desired output here specify the nominal linearization, never live contacts.
    """
    import json
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    from .g1_corpus import verify_teacher
    from .g1_fit import Target,stroke_speed
    from .motor_assay import render_pose
    from .video_pair import Air
    from .video_flight import shoot
    audit=trial.with_name(trial.name+'_audit')
    info=json.loads((trial/'metrics.json').read_text())
    verify_teacher(json.loads(meta.read_text()),info,json.loads((audit/'metrics.json').read_text()))
    ev=info['hits'][index-1]
    old=ev['side']
    original=info['handedness'][old]
    new=int(ready[0]>0.)
    profile,arm=envelope(lead,follow,approach,recover)
    prior=Target.constant(ready,len(profile))
    with np.load(audit/'samples.npz') as data:
        stamps=data[f't_{old}']
        angles=render_pose(data[f'q_{old}'])
        loads=gaussian_filter1d(data[f'load_{old}'],10.,axis=0)
    x,linear=orient(angles,old,original,new,hand)
    if hand!=original:
        loads=loads[:,::-1]
    dt=prior.t-prior.t[lead]
    # Preserve speed during the strike. Time scaling affects only the approach.
    phase=dt*(tempo+(1.-tempo)*np.exp(-(dt/.19)**2))
    if rebound:
        phase=np.where(phase>.095,.19-phase,phase)
    t=ev['time']+phase
    vals=np.stack([np.interp(t,stamps,a) for a in x.T],1)
    force=np.stack([np.interp(t,stamps,a) for a in loads.T],1)
    x0=render_pose(ready[None])[0]
    vals[:,5]+=np.round((x0[5]-vals[lead,5])/(2.*np.pi))*2.*np.pi
    native=np.array(ev['point'])*linear
    point=native.copy()
    centre=vals[lead,:2].copy()
    vals[:,:2]+=np.array(offset)
    vals[:,:2]=x0[:2]+space*(vals[:,:2]-x0[:2])
    point[:2]+=vals[lead,:2]-centre
    if stride!=1.:
        vals[:,:2]+=((stride-1.)*(vals[:,:2]-vals[lead,:2]))
    # Taper the return toward home, retaining the original weight shift.
    vals=x0+profile[:,None]*(vals-x0)
    c=21 if hand=='left' else 28
    w=np.maximum(arm,style*(.5+.5*np.cos(np.pi*((abs(dt)-.12)/.52).clip(0.,1.))))
    vals[:,c:c+7]=x0[c:c+7]+w[:,None]*(vals[:,c:c+7]-x0[c:c+7])
    prev=linear*np.asarray(ev['incoming']) if prev is None else Air(0.,np.array(prev),
                  shoot(point-prev,fi,steps=56)).state(fi)[3:]
    out=linear*np.asarray(ev['outgoing']) if dest is None else shoot(dest-point,fo,steps=56)
    n=(out-prev)/np.linalg.norm(out-prev)
    pose=vals[lead]
    _,normal=grip.at(pose,1.)
    sign=1. if n@normal>=0. else -1.
    p=grip.at(pose,sign)[0]
    face=stroke_speed(grip.m,grip.d,grip.site,dict(point=point,normal=n,incoming=prev,outgoing=out))
    print('lead-in',np.round(np.r_[point,n,face],4),'arm error',np.round(p-point,4),flush=True)
    # Constrain the normal, speed and position in the inverse and DDP objectives.
    # Measured posture and the momentum of the original swing are just priors.
    prior.q[:,:3]=vals[:,:3]
    prior.q[:,3:7]=Rotation.from_euler('xyz',vals[:,3:6]).as_quat(scalar_first=True)
    if prior.q[0,3:7]@ready[3:7]<0.:
        prior.q[:,3:7]*=-1.
    align=(prior.q[1:,3:7]*prior.q[:-1,3:7]).sum(1)
    prior.q[1:,3:7]*=np.cumprod(np.where(align<0.,-1.,1.))[:,None]
    prior.q[:,7:]=vals[:,6:]
    for i in range(1,len(vals)-1):
        mujoco.mj_differentiatePos(grip.m,prior.v[i],.02,prior.q[i-1],prior.q[i+1])
    prior.on[:]=np.where(force>22.,np.clip(force,56.,840.),0.)
    prior.on[profile<.075]=164.
    prior.hits[lead]=np.r_[sign,point,n,face]
    return prior,point,prev,out,ev['category']


def make_stroke(trial,meta,index,hand,folder,home=None,lead=128,follow=162,
                approach=36,recover=49,space=1.,offset=(0.,0.),fi=1.4,fo=1.31,prev=None,dest=None,
                tempo=1.,stride=1.,style=1.,rebound=False,**args):
    from .video_grip import Grip
    from .g1_rally import MASS
    import json
    if home is None:
        home=[-3.65 if hand=='left' else 3.65,-.48]
    grip=Grip(hand=='left')
    ready,u=equilibrium(grip.m,grip.mot,hand,home)
    reference,point,incoming,outgoing,category=stroke_prior(
        grip,ready,hand,lead,follow,trial,meta,index,approach,recover,
        space,offset,fi,fo,prev,dest,tempo,stride,style,rebound)
    impulse=MASS*np.linalg.norm(outgoing-incoming)
    args={'iterations':116,'loops':6,'commit':11,'horizon':63,'racket':2.5,'fade':38,
          'body':(.65,.46,.68,.27),'terminal':11.,**args}
    out,doc=solve_swing(grip,ready,u,reference,impulse,archive=folder.with_suffix('.npz'),**args)
    doc.update(hand=hand,side='near' if home[0]<0. else 'far',home=list(home),lead=lead,follow=follow,
               point=list(point),incoming=list(incoming),outgoing=list(outgoing),options=args,
               training=dict(source=str(trial),meta=str(meta),index=index,category=category,
               approach=approach,recover=recover,space=space,offset=offset,fi=fi,fo=fo,prev=prev,
               dest=dest,tempo=tempo,stride=stride,style=style,rebound=rebound))
    folder.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(folder/'control.npz',**out)
    (folder/'metrics.json').write_text(json.dumps(doc,indent=2,allow_nan=False))
    print('residual',np.round(doc['residual'],5),'end',doc['end_position'],doc['end_posture'],doc['end_speed'])
    return out,doc
