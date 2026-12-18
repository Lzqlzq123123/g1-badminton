"""Build faster stance-to-stance motor skills from already fitted rallies.

Retiming and stance translation are only applied to an offline inverse
dynamics target. The resulting reference must be re-solved with ground
forces, motor limits and forward dynamics before either player may use it.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from .g1_fit import Target


def clock(before,after,lead,follow,keep=11,*,landing=None):
    if min(before,after,lead,follow)<keep+10:
        raise ValueError('Duration cannot preserve the swing and support phases')
    if landing is None:
        landing=keep
    if not isinstance(landing,int) or landing<keep or landing>min(after,follow)-10:
        raise ValueError('Need an intact landing and time to brake')
    def side(old,new,hold,fixed):
        x=np.arange(new+1,dtype=float)
        phase=((x-fixed)/(new-hold-fixed)).clip(0.,1.)
        # A short eased ramp preserves angular rate near the two ends.
        ease=.17
        l=np.minimum(phase,1.-phase)
        a=np.where(l<ease,.5*l*l/ease,l-.5*ease)/(1.-ease)
        ix=x+(old-new)*np.where(phase<.5,a,1.-a)
        if np.min(np.diff(ix))<.05:
            raise ValueError('Requested time scaling is not monotonic')
        return ix
    return before+np.r_[-side(before,lead,4,keep)[:0:-1],side(after,follow,8,landing)]


def reshape(m,data,lead,follow,start=None,finish=None,offset=(0.,0.),takeoff=0,
            *,height=0.,stride=0.,landing=None):
    i,=np.flatnonzero(data['hits'][:,0])
    after=len(data['q'])-i-1
    if finish is not None and landing is not None:
        raise ValueError('Choose either a new exit stance or a recovery clock')
    grid=clock(i,after,lead,follow,landing=landing)
    if takeoff:
        if start is None or not isinstance(takeoff,int) or not 11<=takeoff<=min(i,lead)-20:
            raise ValueError('Need a run-up and a valid takeoff window')
        # Only stretch the approach. A stance blend through propulsion
        # would weaken the push and create fictitious support in flight.
        cut=lead-takeoff
        grid[cut:lead+1]=np.arange(i-takeoff,i+1)
        grid[:cut+1]=np.linspace(0.,i-takeoff,cut+1)
    elif start is not None:
        grid[:lead]=np.arange(i-lead,i).clip(0,i)
    if finish is not None:
        grid[lead:]=i+np.arange(follow+1).clip(0,after)
    def sample(name):
        arr=data[name]
        return CubicSpline(np.arange(len(arr)),arr,axis=0)(grid)
    base=data['q'][0]
    t=Target.constant(base,len(grid))
    q=sample('q')
    t.q[:]=sample('desired')
    t.on[:]=sample('on').clip(0.,1100.)
    t.hits[lead]=data['hits'][i]
    if height:
        if not .1<=t.hits[lead,3]+height<=3.3:
            raise ValueError('Requested racket height outside the playing envelope')
        # Raise the contact request alone. The forward solve must create
        # the hand elevation from joints, with the original ground level.
        t.hits[lead,3]+=height
    if not 0.<=stride<=6.:
        raise ValueError('Invalid horizontal stride weight')
    t.stride=stride
    load=sample('load')
    for point,span,sl,bound in [(start,lead,slice(None,lead+1),5),
                                (finish,follow,slice(None,lead-1,-1),8)]:
        if point is None:
            continue
        u=np.clip((np.arange(span+1)-bound)/(span-bound-11),0.,1.)
        w=.5+.5*np.cos(np.pi*u)
        end=base.copy()
        end[:2]=point
        if takeoff and sl.start is None:
            # Translate the entry while leaving the relative joint and
            # foot force trajectories at their original running phases.
            u=np.clip((np.arange(lead+1)-bound)/(cut-bound),0.,1.)
            ramp=1.-u*u*(3.-2.*u)
            for plan in [t.q,q]:
                plan[sl,:2]+=ramp[:,None]*(end[:2]-base[:2])
            w=.5+.5*np.cos(np.pi*np.clip((np.arange(lead+1)-bound)/12.,0.,1.))
        for plan in [t.q,q]:
            if end[3:7]@plan[lead,3:7]<0.:
                end[3:7]*=-1.
            plan[sl]+=w[:,None]*(end-plan[sl])
        t.on[sl]+=w[:,None]*(164.-t.on[sl])
        relation=np.zeros_like(load[sl])
        relation[:,:,:,2]=164./4.
        load[sl]+=w[:,None,None,None]*(relation-load[sl])
    # Widen the run-up in the inverse problem only. Preserve both stance
    # boundaries and the swing velocity in the impact window.
    shift=np.asarray(offset,dtype=float)
    if shift.shape!=(2,) or not np.isfinite(shift).all():
        raise ValueError('A finite XY displacement is required')
    if np.any(shift):
        u=np.arange(len(grid))
        u=np.clip(np.minimum((u-4)/(lead-max(11,takeoff)-4),(lead+follow-u-8)/(follow-19)),0.,1.)
        w=u**3*(10.-15.*u+6.*u**2)
        for plan in [q,t.q]:
            plan[:,:2]+=w[:,None]*shift
        t.hits[lead,1:3]+=shift
    for plan in [q,t.q]:
        plan[:,3:7]/=np.linalg.norm(plan[:,3:7],axis=1,keepdims=True)
    for j in range(1,len(grid)-1):
        mujoco.mj_differentiatePos(m,t.v[j],.02,t.q[j-1],t.q[j+1])
    return t,dict(q=q,load=load)


def reflect_archive(data):
    """Seed opposite-side IK. Never reflect applied controls, gains or a live state.

    The world reflection changes X, the limb reflection changes local Y.
    R' = diag(-1,1,1) R diag(1,-1,1). The four ground pads are ordered
    heel minus/plus Y, toe minus/plus Y in g1_plan.cc.
    """
    def reflect(q):
        out=q.copy()
        out[:,0]*=-1.
        out[:,3:7]=q[:,[6,5,4,3]]*[1.,-1.,-1.,1.]
        for a,b,sign in ((7,13,[1.,-1.,-1.,1.,1.,-1.]),
                         (22,29,[1.,-1.,-1.,1.,-1.,1.,-1.])):
            out[:,a:b]=q[:,b:b+len(sign)]*sign
            out[:,b:b+len(sign)]=q[:,a:b]*sign
        out[:,19:21]*=-1.
        return out
    load=data['load'][:,::-1][:,:,[1,0,3,2]]*[-1.,1.,1.]
    hits=data['hits'].copy()
    hits[:,[1,4]]*=-1.
    # reshape recomputes velocities. convert refits the normal sign,
    # effective strike speed, initial equilibrium, then inverse dynamics.
    return dict(q=reflect(data['q']),desired=reflect(data['desired']),
                load=load,on=data['on'][:,::-1].copy(),hits=hits)


def variation(source,role,data,share):
    """Move a training prior into a common stance and apportion a reach change.

    The inverse solve may move the hips and feet. The subsequent forward
    solve still has to meet the same racket position, normal and speed.
    """
    if (not 0.<=share<=1.4 or source['side']!=role['side'] or
            source['hand']!=role['hand'] or
            any(not np.allclose(v.get('finish_home',v['home']),v['home'])
                for v in (source,role))):
        raise ValueError('Expected two round trips with the same hand and side')
    slide=np.subtract(role['home'],source['home'])
    target=np.subtract(role['point'][:2],source['point'][:2])
    d=dict(data)
    for field in ('q','desired','hits'):
        d[field]=data[field].copy()
    for field in ('q','desired'):
        d[field][:,:2]+=slide
    d['hits'][d['hits'][:,0]!=0.,1:3]+=slide
    return d,(target-slide)*share


def check_warm(source,base,prior):
    """Only use a completed solve of this exact task as the next initial guess."""
    if (not prior.get('parent') or Path(prior['parent']).resolve()!=source.resolve()
            or any(base[k]!=prior[k] for k in ('side','hand'))
            or any(not np.allclose(base[k],prior[k],atol=1.e-8,rtol=0.)
                   for k in ('home','incoming','outgoing','point'))
            or not np.allclose(base.get('finish_home',base['home']),
                               prior.get('finish_home',prior['home']),atol=1.e-8,rtol=0.)):
        raise ValueError('Warm start would change the shot or support stances')


def check_mirror(base,seed):
    """The opposite inverse seed must describe exactly the reflected task."""
    if ({base['hand'],seed['hand']}!={'left','right'} or
            {base['side'],seed['side']}!={'near','far'}):
        raise ValueError('Opposite hands and ends required')
    for key in ('point','incoming','outgoing','home','finish_home'):
        first=np.asarray(base.get(key,base['home']),float)
        second=np.asarray(seed.get(key,seed['home']),float).copy()
        size=2 if key in ('home','finish_home') else 3
        if first.shape!=(size,) or second.shape!=(size,):
            raise ValueError('Bad mirror geometry')
        second[0]*=-1.
        if not np.allclose(first,second,rtol=0.,atol=1.e-8):
            raise ValueError('Opposite seed changes contact or stance')


def approach_shift(target,donor,start,share):
    """Re-use an approach from the requested entry with the same recovery."""
    exit_xy=lambda role:role.get('finish_home',role['home'])
    shift=np.subtract(target['point'],donor['point'])
    if (target['hand']!=donor['hand'] or target['side']!=donor['side'] or
            np.shape(start)!=(2,) or not np.allclose(start,donor['home'],rtol=0.,atol=1.e-8)
            or not np.allclose(exit_xy(target),exit_xy(donor),rtol=0.,atol=1.e-8)
            or not 0.<=share<=1.4 or shift.shape!=(3,) or not np.isfinite(shift).all()
            or any(not (.2<=abs(p[0])<=6.7 and abs(p[1])<=2.59 and p[0]*start[0]>0.)
                   for p in (target['point'],donor['point']))):
        raise ValueError('Incompatible run-up, exit or racket target')
    return shift[:2]*share


def bridge_target(a,b,ratio):
    """Homotopy for the *inverse* problem with an unaltered support sequence."""
    from copy import copy
    j=np.flatnonzero(a.hits[:,0])
    if (not 0.<=ratio<=1. or len(j)!=1 or a.hits.shape!=b.hits.shape or
            not np.array_equal(j,np.flatnonzero(b.hits[:,0])) or
            not np.allclose(a.on,b.on) or not np.allclose(a.q[:,2:],b.q[:,2:])):
        raise ValueError("Continuation needs a common clock, pose and support")
    i=int(j[0])
    out=copy(b)
    out.q=b.q.copy()
    out.v=b.v.copy()
    for name in ('q','v'):
        getattr(out,name)[:,:2]=((1.-ratio)*getattr(a,name)[:,:2]+ratio*getattr(b,name)[:,:2])
    out.hits=b.hits.copy()
    out.hits[i,1:]=(1.-ratio)*a.hits[i,1:]+ratio*b.hits[i,1:]
    norm=np.linalg.norm(out.hits[i,4:7])
    if norm<.35 or not np.isfinite(norm):
        raise ValueError('Incompatible stroke directions')
    out.hits[i,4:7]/=norm
    return out


def continue_approach(grip,base,prior,init,count,options):
    """Use the preceding feasible pose/load pair to start each larger step."""
    from .g1_fit import Solver,optimize
    solver=Solver(grip.m,grip.mot,threads=options.get('threads',1))
    for n in range(count):
        fraction=(n+1)/(count+1)
        goal=bridge_target(base,prior,fraction)
        init,rows=optimize(solver,goal,63,(.104,.232,.47,.91,1.62),
                           init=init,verbose=63,release=options.get('release',.74),
                           pinned=options.get('pinned',3),fix_load=False,terminal=options.get('hold',7))
        print('approach',fraction,'cost',rows[-1]['total'],flush=True)
    return init


def convert(source,folder,lead,follow,start=None,finish=None,*,prev=None,dest=None,
            fi=1.36,fo=1.31,reuse=True,offset=(0.,0.),takeoff=0,reflect=False,
            height=0.,stride=0.,landing=None,role=None,share=1.,warm=None,mirror_seed=None,
            approach_seed=None,continuation=0,**options):
    from .g1_skills import solve_swing,equilibrium
    from .g1_rally import MASS
    from .g1_fit import stroke_speed
    from .video_grip import Grip
    from .video_pair import Air
    from .video_flight import shoot
    source,folder=Path(source),Path(folder)
    if folder.exists() or folder.with_suffix('.npz').exists():
        raise FileExistsError(folder)
    doc=json.loads((source/'metrics.json').read_text())
    if continuation and (not approach_seed or not isinstance(continuation,int) or continuation<1):
        raise ValueError('A positive continuation count requires an alternate approach')
    if approach_seed is not None:
        if (reflect or warm or role or mirror_seed or height or takeoff or np.any(offset)
                or any(v is not None for v in (prev,dest,finish))):
            raise ValueError('The receiving role fixes the strike and recovery')
        approach_seed=Path(approach_seed)
        donor=json.loads((approach_seed/'metrics.json').read_text())
        offset=approach_shift(doc,donor,start,share)
    if mirror_seed is not None:
        if reflect or warm or role:
            raise ValueError('Use only one inverse seed transform')
        mirror_seed=Path(mirror_seed)
        check_mirror(doc,json.loads((mirror_seed/'metrics.json').read_text()))
    if warm is not None:
        warm=Path(warm)
        if (any(x is not None for x in (role,start,finish,prev,dest)) or
                np.any(offset) or height or reflect or not reuse):
            raise ValueError('A warm start only supports retiming')
        check_warm(source,doc,json.loads((warm/'metrics.json').read_text()))
    if reflect:
        doc['hand']={'right':'left','left':'right'}[doc['hand']]
        doc['side']={'near':'far','far':'near'}[doc['side']]
        for key in ('home','finish_home','point','incoming','outgoing'):
            if key in doc:
                doc[key][0]*=-1.
    hand=doc['hand']
    grip=Grip(hand=='left')
    with np.load((warm or mirror_seed or approach_seed or source).with_suffix('.npz')) as archive:
        data=reflect_archive(archive) if reflect or mirror_seed else archive
        if role is not None:
            if (any(v is not None for v in (start,finish,prev,dest)) or
                    np.any(offset) or height):
                raise ValueError('The role specifies the entire contact and stance')
            ref=json.loads((Path(role)/'metrics.json').read_text())
            data,offset=variation(doc,ref,data,share)
            doc.update({key:ref[key] for key in ('home','point','incoming','outgoing')})
            doc['finish_home']=ref['home']
        target,init=reshape(grip.m,data,
                            lead,follow,None if approach_seed else start,finish,offset,takeoff,height=height,stride=stride,
                            landing=landing)
        if continuation:
            first,init=reshape(grip.m,data,lead,follow,stride=stride,landing=landing)
    home=start if start is not None else doc['home']
    away=finish if finish is not None else doc.get('finish_home',doc['home'])
    ready,command=equilibrium(grip.m,grip.mot,hand,home)
    stop,_=equilibrium(grip.m,grip.mot,hand,away)
    if reflect or mirror_seed:
        # Preserve the exact foot and arm stance used by the new skill book.
        init['q'][:3]=ready
        target.q[:3]=ready
        target.v[:3]=0.
    point=np.array(doc['point'])
    if role is None and approach_seed is None:
        point[:2]+=offset
    point[2]+=height
    if not (.2<=abs(point[0])<=6.7 and abs(point[1])<=2.59 and point[0]*home[0]>0.):
        raise ValueError('Intercept is outside the singles half court')
    incoming=np.array(doc['incoming'])
    outgoing=np.array(doc['outgoing'])
    if prev is not None:
        incoming=Air(0.,np.array(prev),shoot(point-prev,fi,steps=56)).state(fi)[3:]
    if dest is not None:
        outgoing=shoot(dest-point,fo,steps=56)
    impulse=outgoing-incoming
    n=impulse/np.linalg.norm(impulse)
    grip.d.qpos[:]=init['q'][lead]
    mujoco.mj_fwdPosition(grip.m,grip.d)
    normal=grip.d.site_xmat[grip.site].reshape(3,3)[:,2]
    sign=1. if n@normal>0. else -1.
    speed=stroke_speed(grip.m,grip.d,grip.site,
                       dict(point=point,normal=n,incoming=incoming,outgoing=outgoing))
    target.hits[lead]=np.r_[sign,point,n,speed]
    args=dict(iterations=152,loops=7,commit=10,horizon=61,threads=6,racket=3.0,
              body=[.65,.46,.68,.27],fade=23,terminal=17.,reg=.74,release=.74,
              hold=7,precondition=4,pieces=2,stages=[.08,.18,.4,.79,1.4,2.34])
    args.update(options)
    if continuation:
        init=continue_approach(grip,first,target,init,continuation,args)
    out,details=solve_swing(grip,ready,command,target,MASS*np.linalg.norm(impulse),
               archive=folder.with_suffix('.npz'),init=init if reuse else None,finish=stop,**args)
    details.update(hand=hand,side=doc['side'],training=doc.get('training',{}),parent=str(source),
                   point=point.tolist(),incoming=incoming.tolist(),outgoing=outgoing.tolist(),
                   options=args,lead=lead,follow=follow,home=list(home),finish_home=list(away),
                   retime=dict(start=start,finish=finish,prev=prev,dest=dest,fi=fi,fo=fo,
                               reuse=reuse,offset=list(offset),takeoff=takeoff,reflect=reflect,
                            height=height,stride=stride,landing=landing))
    if role is not None:
        details.update(role=str(role),hip_share=share)
    if warm is not None:
        details['warm_start']=str(warm)
    if mirror_seed is not None:
        details['mirrored_inverse_seed']=str(mirror_seed)
    if approach_seed is not None:
        details.update(approach_seed=str(approach_seed),hip_share=share,continuation=continuation)
    folder.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(folder/'control.npz',**out)
    (folder/'metrics.json').write_text(json.dumps(details,indent=2,allow_nan=False))
    print('residual',np.round(details['residual'],5),'end',
          details['end_position'],details['end_posture'],details['end_speed'],flush=True)
    return out,details


def terminal_target(states,controls,lead,stop,stand,fade=32):
    """Fade an offline objective into the destination stance after the stroke."""
    if (len(controls)+1!=len(states) or fade<18 or lead<1 or
            len(states)-1-lead<24 or not np.isfinite(stop).all()):
        raise ValueError('Need the contact and at least 24 recovery ticks')
    last=len(states)-1
    begin=max(lead+11,last-fade)
    z=np.clip((np.arange(last+1)-begin)/(last-9-begin),0.,1.)
    w=(z**3*(10.+z*(-15.+6.*z)))[:,None]
    goal=np.array(stop,dtype=float)
    if goal[3:7]@states[-1,3:7]<0.:
        goal[3:7]*=-1.
    x=states+w*(goal-states)
    x[:,3:7]/=np.linalg.norm(x[:,3:7],axis=1,keepdims=True)
    return x,controls+w[1:]*(stand-controls)


def tighten(source,folder,*,threads=3,racket=6.,horizon=53,commit=8,loops=6,
            fade=34,pieces=1,body=(1.08,.77,1.5,.51),terminal=22.,reg=.68,limb=0.,
            foot_passage=0.):
    """Improve arm precision and stance recovery about a feasible motor rollout."""
    from .g1_ddp import Model,BodyCost,refine_prior,run,hit_terms
    from .g1_skills import equilibrium
    from .mimic_motor import build
    source,folder=Path(source),Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    desc=json.loads((source/'metrics.json').read_text())
    hand=desc['hand']
    m,d,mot=build(hand)
    model=Model(m,mot,threads)
    with np.load(source/'control.npz') as data:
        prior=dict(data)
    i,=np.flatnonzero(prior['hits'][:,0])
    if i!=desc['lead'] or len(prior['q'])-i-1!=desc['follow']:
        raise ValueError('Inconsistent skill times')
    obj=refine_prior(model,prior,.24,terminal,racket)
    ready,command=equilibrium(m,mot,hand,desc.get('finish_home',desc['home']))
    goal=np.r_[ready,np.zeros(35)]
    obj.X,obj.U=terminal_target(obj.X,obj.U,i,goal,command,fade)
    obj.body_cost=BodyCost(model,*body,rim=.08,limb=limb)
    if foot_passage:
        from .g1_passage import Passage
        obj.passage_cost=Passage(model,foot_passage)
    out,history=run(obj,horizon=horizon,commit=commit,loops=loops,reg=reg,
                    pieces=pieces,carry=True,log=5)
    if len(out['q'])!=len(prior['q']):
        raise ArithmeticError('Failed to reach the finish stance')
    error,_=hit_terms(model,d,np.r_[out['q'][i],out['v'][i]],out['hits'][i])
    delta=model.diff(goal,np.r_[out['q'][-1],out['v'][-1]])
    out.update(standing=prior['standing'],rest_gain=prior['rest_gain'])
    params=dict(threads=threads,racket=racket,horizon=horizon,commit=commit,loops=loops,
                fade=fade,pieces=pieces,body=body,terminal=terminal,reg=reg,limb=limb,
                foot_passage=foot_passage)
    doc=dict(desc,history=history,refined_from=str(source),refine_settings=params,
             residual=error.tolist(),end_position=float(np.linalg.norm(delta[:3])),
             end_posture=float(np.linalg.norm(delta[3:35])),
             end_speed=float(np.linalg.norm(delta[35:38])))
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'control.npz',**out)
    (folder/'metrics.json').write_text(json.dumps(doc,indent=2,allow_nan=False))
    print('residual',error.round(4),'end',doc['end_position'],doc['end_posture'],
          doc['end_speed'],flush=True)
    return out,doc
