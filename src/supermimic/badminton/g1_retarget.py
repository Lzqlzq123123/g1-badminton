"""Re-fit a suffix of a G1 swing, including alternate string-face solutions.

A new arm seed can go around a hip or shoulder that the original pose solver
went through. During fitting the preceding pose grid is locked. The motor
controller must subsequently roll through the changed interval from the
original dynamical state, not the new kinematic guess.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .g1_fit import Solver, Target, optimize
from .mimic_motor import build


def reset_swing(t,q,hand,interval,strength=1.,ramp=.24,ready=None):
    start,stop=interval
    if (hand not in ('left','right') or start>=stop or ramp<=0. or
            not 0.<=strength<=1. or q.shape!=(len(t),36)):
        raise ValueError('Invalid reset interval or arm seed')
    j=22 if hand=='left' else 29
    s=1. if j==22 else -1.
    if ready is None:
        ready=np.array([-.63,.84*s,-.16*s,.49,-.16*s,.17,-.06*s])
    phase=(np.minimum(t-start,stop-t)/ramp).clip(0.,1.)
    weight=.5*strength*(1.-np.cos(np.pi*phase))
    result=q.copy()
    result[:,j:j+7]+=weight[:,None]*(np.asarray(ready)-q[:,j:j+7])
    return result


def arm_window(t,init,desired,velocity,hand,interval,strength,prior,ramp,ready,free=False):
    """Choose a new IK basin for one arm without changing the opposite arm."""
    if free:
        hand='right' if hand=='left' else 'left'
        if ready is None:
            s=1. if hand=='left' else -1.
            ready=[-.32,.82*s,-.04*s,.75,-.21*s,.07,0.]
    j=22 if hand=='left' else 29
    seed=reset_swing(t,init,hand,interval,strength,ramp,ready)
    new=reset_swing(t,desired,hand,interval,prior,ramp,ready)
    velocity[:,j-1:j+6]+=np.gradient(new[:,j:j+7]-desired[:,j:j+7],t,axis=0)
    return seed,new


def step_seed(t,q,interval,strength):
    """Restart a crossed-leg local optimum from a separated, flexed stance.

    Only the inverse problem is seeded. The robot still has to place and
    accelerate the feet using its actuators and the original support schedule.
    """
    a,peak,b=interval
    if (not t[0]<=a<peak<b<=t[-1] or not 0.<=strength<=1. or
            q.shape!=(len(t),36) or not np.all(np.diff(t)>0.)):
        raise ValueError('Invalid step window')
    phase=np.minimum((t-a)/(peak-a),(b-t)/(b-peak)).clip(0.,1.)
    w=strength*phase**3*(10.-15.*phase+6.*phase**2)
    bent=np.array([-.57,.20,.035,1.03,-.49,-.19,
                   -.57,-.20,-.035,1.03,-.49,.19])
    out=q.copy()
    out[:,7:19]+=w[:,None]*(bent-q[:,7:19])
    return out


def densify(t,q,subdivide=8):
    """Probe sub-knot collision distances, accounting for quaternion signs."""
    if (not isinstance(subdivide,int) or subdivide<1 or len(t)<2 or
            not np.all(np.diff(t)>0.) or q.shape!=(len(t),36)):
        raise ValueError('Expected a strictly increasing pose grid')
    u=(np.arange(subdivide)/subdivide)[None,:,None]
    x=q.copy()
    flip=np.where((x[1:,3:7]*x[:-1,3:7]).sum(1)<0.,-1.,1.)
    x[1:,3:7]*=np.cumprod(flip)[:,None]
    sample=(1.-u)*x[:-1,None,:]+u*x[1:,None,:]
    sample=np.vstack([sample.reshape(-1,36),x[-1]])
    sample[:,3:7]/=np.linalg.norm(sample[:,3:7],axis=1,keepdims=True)
    time=t[:-1,None]+u[0,:,0]*np.diff(t)[:,None]
    return np.r_[time.ravel(),t[-1]],sample


def inspect(m,t,q,subdivide=8):
    time,poses=densify(t,q,subdivide)
    d=mujoco.MjData(m)
    grip=m.body('near/racket').id
    distances={'racket':(0.,None,None),'body':(0.,None,None)}
    for stamp,x in zip(time,poses,strict=True):
        d.qpos[:]=x
        mujoco.mj_fwdPosition(m,d)
        for c in d.contact:
            b=m.geom_bodyid[c.geom]
            if 0 in b:
                continue
            name='racket' if grip in b else 'body'
            if c.dist<distances[name][0]:
                distances[name]=(float(c.dist),float(stamp),[m.geom(i).name for i in c.geom])
    return distances


def fit_start(t,begin):
    """Allow a new initial stance only when refitting the full clip."""
    index=int(np.searchsorted(t,begin))
    if index+3>=len(t) or (begin!=t[0] and index<5):
        raise ValueError('Insufficient support on one side of refit start')
    return (0,0) if index==0 else (index-4,4)


def fit_finish(t,begin,through):
    """Use four knots of context for an interior edit, always restoring the tail."""
    if through is None:
        return len(t),0
    stop=int(np.searchsorted(t,through))
    if not np.isfinite(through) or stop+4>len(t) or stop<begin+3:
        raise ValueError('Insufficient support either side of refit end')
    return stop+4,4


def pinned_update(solver,target,q,load,steps,schedule,hold=4,release=0.,terminal=0):
    if not ((hold==0 or 2<=hold<len(q)-1) and len(target.t)==len(q)):
        raise ValueError('A committed prefix and at least two free poses are required')
    return optimize(solver,target,steps,schedule,init=dict(q=q,load=load),pinned=hold,
                    release=release,verbose=10,terminal=terminal)


def drive_window(t,approach,takeoff,gain):
    """Fade in a double-support cost during the last 170 ms of leg drive."""
    if not 0.<=gain<=8. or not approach<takeoff:
        raise ValueError('Invalid two-foot drive request')
    ramp=np.clip((t-takeoff+.17)/.09,0.,1.)
    return gain*(ramp*ramp*(3.-2.*ramp))*((t>=approach)&(t<takeoff))


def jump_stance(t,on,hits,approach,takeoff,landing,push=0.):
    """Suggest shared loading for the inverse solver, followed by flight.

    These are contact hypotheses. Forward dynamics has no access to the
    proposed loads. Actual takeoff is measured separately from foot contacts.
    """
    use=(t>=approach)&(t<takeoff)
    air=(t>=takeoff)&(t<landing)
    if (not t[0]<=approach<takeoff<landing<t[-1] or use.sum()<4 or not 0.<=push<=2. or
            np.count_nonzero(hits[air,0])!=1):
        raise ValueError('Expected one airborne stroke and an approach')
    target=on.copy()
    target[use]=np.maximum(265.,on[use].sum(1,keepdims=True)*.5)
    if push:
        # Inverse dynamics only. Ask both feet to contribute through the
        # last drive of the legs instead of unloading one before lift-off.
        profile=225.*push*np.exp(-.5*((t[use]-takeoff+.048)/.063)**2)
        target[use]=np.maximum(target[use],265.+profile[:,None])
    target[air]=0.
    return target


def push_seed(t,q,hits,approach,takeoff,landing,weight):
    """Bend both knees under the pelvis before extending into the jump."""
    from scipy.spatial.transform import Rotation
    if not 0.<=weight<=1.:
        raise ValueError('Stance weight must be in [0,1]')
    i,=np.flatnonzero((t>=takeoff)&(t<landing)&(hits[:,0]!=0.))
    def smooth(v):
        v=v.clip(0.,1.)
        return v**2*(3.-2.*v)
    a=weight*smooth((t-approach+.30)/.32)*smooth((landing+.215-t)/.27)
    push=smooth((t-takeoff+.145)/.17)
    jump=smooth((t-takeoff-.02)/.15)
    knee=1.30-.97*push+.48*jump
    out=q.copy()
    for leg,sign in enumerate((1,-1)):
        j=7+leg*6
        goal=np.column_stack([-.54*knee-.05+.16*sign*jump,
              sign*(.195-.068*push),.055*sign*(1.-push),
              knee,-.41*knee-.075,.13*sign*(push-1.)])
        out[:,j:j+6]+=a[:,None]*(goal-out[:,j:j+6])
    # A compact wind-up makes room for the trunk to accelerate through impact.
    orient=Rotation.from_quat(q[:,3:7],scalar_first=True).as_euler('xyz')
    yaw=np.unwrap(orient[:,2])
    desired=yaw[i]-.94*np.sign(yaw[i]-np.interp(approach,t,yaw))
    unwind=smooth((t-takeoff+.055)/(t[i]-takeoff+.067))
    orient[:,:2]*=(1.-.7*a[:,None])
    orient[:,2]=yaw+(desired-yaw)*a*(1.-unwind)
    use=a>0.
    rot=Rotation.from_euler('xyz',orient[use]).as_quat(scalar_first=True)
    rot[(rot*q[use,3:7]).sum(1)<0.]*=-1.
    out[use,3:7]=rot
    return out


def vertical_seed(t,q,v,approach,takeoff,landing,weight):
    """Seed the inverse fit with a crouch, a free-flight arc and a soft landing.

    The pelvis is an approximate COM cue. Only the offline cost and starting
    guess see this motion. The forward rollouts must generate all lift via
    foot contacts, with the same unactuated floating base as before.
    """
    from scipy.interpolate import CubicHermiteSpline
    duration=landing-takeoff
    if not (0.<=weight<=1. and .14<=duration<=.69
            and t[0]<=approach<takeoff-.08 and landing<t[-1]):
        raise ValueError("Invalid ballistic interval or weight")
    out=q.copy()
    vel=v.copy()
    start=approach-.19
    stop=landing+.38
    points=np.array([start,takeoff-.145,takeoff,landing,landing+.152,stop])
    z=np.interp(points,t,q[:,2])
    dz=np.interp(points,t,v[:,2])
    z[1:-1]=[.593,.765,.765,.598]
    dz[1:-1]=[0.,4.905*duration,-4.905*duration,0.]
    arc=CubicHermiteSpline(points,z,dz)
    mask=(t>start)&(t<stop)
    for dst,depth in ((out,0),(vel,1)):
        dst[mask,2]+=weight*(arc(t[mask],depth)-dst[mask,2])
    return out,vel


def push_velocity(m,t,q,desired_v,indices):
    """Only update the angular root velocity and the twelve leg joints.

    The wind-up rotates the pelvis but never translates it. Horizontal
    sprint cues, the racket and the free arm may have independent targets.
    """
    velocity=desired_v.copy()
    scratch=np.empty(m.nv)
    for k in indices:
        if k<1 or k>=len(t) or t[k]<=t[k-1]:
            raise ValueError('Invalid jump velocity interval')
        mujoco.mj_differentiatePos(m,scratch,t[k]-t[k-1],q[k-1],q[k])
        velocity[k,3:18]=scratch[3:18]
    return velocity


def landing_stance(t,on,first,last):
    """Distribute the first landing impulse, then unload for the recovery step."""
    mask=(t>=first)&(t<last)
    if first<0. or last>t[-1] or mask.sum()<4:
        raise ValueError('Expected a positive landing interval')
    out=on.copy()
    out[mask]=(168.+260.*np.exp(-((t[mask]-first)/.093)**2))[:,None]
    return out


def fixed_prefix(before,after,cut):
    """Check both sides of every committed contact, including its impulse."""
    fields=('time','side','point','normal','incoming','outgoing')
    for old,new in zip(before,after,strict=True):
        if min(old['time'],new['time'])<cut:
            if any(not np.array_equal(old[k],new[k]) for k in fields):
                raise ValueError('A revised flight changes a committed contact')


def change_shots(m,t,q,old,events,side):
    """Re-solve the same contact clock with new court positions and impulses."""
    from .g1_fit import stroke_speed
    from .g1_rally import OFFSET
    chosen=[h for h in events if h['side']==side]
    site=m.site('near/sweet_spot').id
    d=mujoco.MjData(m)
    hits=old.copy()
    for k,event in zip(np.flatnonzero(old[:,0]),chosen,strict=True):
        n=np.asarray(event['normal'])
        if (abs(event['time']-t[k])>m.opt.timestep*.51 or n.shape!=(3,)
                or not np.isclose(np.linalg.norm(n),1.,atol=1.e-6)):
            raise ValueError('Mismatched impact time or invalid string normal')
        d.qpos[:]=q[k]
        mujoco.mj_fwdPosition(m,d)
        center=dict(event,point=d.site_xpos[site]+OFFSET*n)
        hits[k,1:]=np.r_[event['point'],n,stroke_speed(m,d,site,center)]
    if not np.isfinite(hits).all():
        raise ValueError('Invalid contact requests')
    return hits


def restore_target(prior,part):
    """Preserve the original velocity weighting and per-frame camera evidence."""
    ref=Target(*(prior[k][part] for k in ('t','desired','desired_v','on','hits')))
    ref.stride=float(prior.get('stride',0.))
    if 'drive' in prior:
        ref.drive=prior['drive'][part]
    if 'clearance' in prior:
        ref.clearance=prior['clearance'][part]
    if not 0.<=ref.stride<=6.:
        raise ValueError('Invalid horizontal stride weight')
    if 'marks' in prior:
        ref.camera=prior['camera']
        ref.marks=prior['marks'][part]
        ref.visual=float(prior['visual'])
    return ref


def refit(args):
    doc=json.loads((args.plan/'metrics.json').read_text())
    prior=dict(np.load(args.plan/'plan.npz'))
    t=prior['t']
    m,_,mot=build(doc['hand'])
    solver=Solver(m,mot,threads=args.threads)
    start,hold=fit_start(t,args.begin)
    begin=start+hold
    finish,terminal=fit_finish(t,begin,args.through)
    suffix=slice(start,finish)
    if args.through is not None:
        if (not args.jump or args.retarget or args.interval or args.free_arm or args.land
                or args.step_window or args.flip or args.run_match or args.stride is not None
                or args.clearance is not None or args.recover_route or args.cadence):
            raise ValueError('--through edits only a local jump with existing shot targets')
        if any(a-.30<t[begin] or c+.38>=t[finish-terminal] for a,b,c in args.jump):
            raise ValueError('Insufficient room around the jump for an interior edit')
    if args.jump_share and not args.jump:
        raise ValueError('A two-foot drive requires a jump')
    if args.stride is not None:
        prior['stride']=args.stride
    elif 'stride' not in prior:
        prior['stride']=doc.get('settings',{}).get('stride',0.)
    side=int(doc['side']=='far')
    h=doc['hand']
    init=prior['q'].copy()
    if args.run_integrated and not args.run_match:
        raise ValueError('Integrated stride fitting needs a measured run report')
    if args.run_match:
        from .g1_running import apply_report
        report=json.loads(args.run_match.read_text())
        trial=args.run_match.parent.parent/report['trial']
        old=json.loads((trial/'metrics.json').read_text())
        controller=Path(old['plans'][side])
        source=Path(json.loads((controller/'metrics.json').read_text())['config']['plan'])
        if source.resolve()!=args.plan.resolve():
            raise ValueError('Run matching requires the plan that produced this trial')
        apply_report(prior,doc,report,args.run_gain,begin,integrated=args.run_integrated)
    if args.retarget:
        new=json.loads((args.retarget/'metrics.json').read_text())
        if new['handedness'][side]!=h:
            raise ValueError('Incompatible racket hand')
        if begin:
            old=json.loads((Path(doc['source'])/'metrics.json').read_text())
            fixed_prefix(old['hits'],new['hits'],(t[begin-1]+t[begin])*.5)
        changed=change_shots(m,t,init,prior['hits'],new['hits'],side)
        # The new inverse solve can only change uncommitted knots. Keep the
        # previous speed correction and sign at every preceding contact.
        prior['hits'][begin:]=changed[begin:]
        doc['source']=str(args.retarget)
    for a,b,c in args.jump:
        if a<args.begin:
            raise ValueError('Jump overlaps a committed interval')
        prior['on']=jump_stance(t,prior['on'],prior['hits'],a,b,c,args.push)
        if args.jump_share or 'drive' in prior:
            drive=prior.setdefault('drive',np.zeros_like(t,dtype=float))
            active=(t>=a)&(t<c)
            drive[active]=drive_window(t,a,b,args.jump_share)[active]
        if args.arc_weight:
            if begin and t[begin-1]>a-.19:
                raise ValueError('Takeoff preparation overlaps the fixed prefix')
            init,_=vertical_seed(t,init,prior['v'],a,b,c,args.arc_weight)
            prior['desired'],prior['desired_v']=vertical_seed(
                t,prior['desired'],prior['desired_v'],a,b,c,args.arc_weight)
        if args.tuck:
            init=push_seed(t,init,prior['hits'],a,b,c,args.tuck)
            prior['desired']=push_seed(t,prior['desired'],prior['hits'],a,b,c,args.tuck)
            u=(t>=a-.3)&(t<=c+.215)
            prior['desired_v']=push_velocity(m,t,prior['desired'],prior['desired_v'],
                                              np.flatnonzero(u)[1:])
        # Give both feet an initial load at their own contact points. The
        # optimizer must realize these with joint torques and court friction.
        push=(t>=a)&(t<b)
        prior['load'][push]=prior['load'][push].mean(1,keepdims=True)
        prior['load'][(t>=b)&(t<c)]=0.
    for a,b in args.land:
        if a<args.begin or any(max(a,lift)<min(b,land) for _,lift,land in args.jump):
            raise ValueError('Landing overlaps flight or a committed interval')
        prior['on']=landing_stance(t,prior['on'],a,b)
        mask=(t>=a)&(t<b)
        prior['load'][mask]=0.
        prior['load'][mask,:,:,2]=prior['on'][mask,:,None]/4.
    for interval in args.step_window:
        if interval[0]<args.begin:
            raise ValueError('Step overlaps the committed interval')
        init=step_seed(t,init,interval,args.strength)
        new=step_seed(t,prior['desired'],interval,args.prior)
        diff=new[:,7:19]-prior['desired'][:,7:19]
        prior['desired_v'][:,6:18]+=np.gradient(diff,t,axis=0)
        prior['desired']=new
    windows=[(a,b,False) for a,b in args.interval]+[(a,b,True) for a,b in args.free_arm]
    for a,b,free in windows:
        if a<args.begin:
            raise ValueError('Arm change overlaps the locked interval')
        if hold==0 and a==t[0] and b>a:
            a-=args.ramp
        init,prior['desired']=arm_window(t,init,prior['desired'],prior['desired_v'],h,(a,b),
                                        args.strength,args.prior,args.ramp,args.ready,free)
    events=json.loads((Path(doc['source'])/'metrics.json').read_text())['hits']
    for index in args.flip:
        if not 1<=index<=len(events) or events[index-1]['side']!=side:
            raise ValueError('The chosen player does not play this stroke')
        k=int(np.argmin(abs(t-events[index-1]['time'])))
        if k<begin or not prior['hits'][k,0]:
            raise ValueError('Missing or already committed shot')
        prior['hits'][k,0]*=-1.
    if args.ankle_seed and not args.cadence:
        raise ValueError('An ankle seed requires a cadence window')
    if args.cadence:
        from .g1_cadence import reseed
        init=reseed(m,mot,prior,init,begin,args.cadence,args.ankle_seed)
    if args.recover_route:
        from .g1_route import recovery_targets
        prior['desired'],prior['desired_v']=recovery_targets(prior,begin,*args.recover_route)
    if 'clearance' in prior:
        prior['clearance'][prior['on']>.5]=0.
    if args.clearance is not None:
        from .g1_steps import step_targets
        prior['clearance']=step_targets(m,mot,prior,args.clearance,begin)
    result,records=pinned_update(solver,restore_target(prior,suffix),init[suffix],prior['load'][suffix],
                                 args.iterations,args.stages,hold,args.release,terminal)
    for key in ('q','load'):
        prior[key][begin:finish-terminal]=result[key][hold:finish-start-terminal]
    # Recompute central differences and inverse dynamics on the entire timeline.
    # This includes the derivative straddling the old and new suffixes.
    probe=solver.evaluate(restore_target(prior,slice(None)),prior['q'],prior['load'],
                          args.stages[-1],release=args.release)
    for key in ('cost','a','v','tau'):
        prior[key]=probe[key]
    doc['parent']=str(args.plan)
    doc['refit']=vars(args)
    doc['history']=records
    doc['sweep']=inspect(m,t[suffix],prior['q'][suffix])
    print(doc['sweep'],flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/'plan.npz',**prior)
    (args.out/'metrics.json').write_text(json.dumps(doc,indent=2,allow_nan=False,default=str))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--begin',type=float,required=True)
    ap.add_argument('--through',type=float,help='Lock all future poses from this time onward')
    ap.add_argument('--retarget',type=Path,help='New shot requests at identical contact times')
    ap.add_argument('--interval',type=float,nargs=2,action='append',default=[])
    ap.add_argument('--free-arm',type=float,nargs=2,action='append',default=[],
                    help='Reseed the non-racket arm for clearance')
    ap.add_argument('--step-window',type=float,nargs=3,action='append',default=[],
                    metavar=('START','PEAK','END'),help='Reseed leg IK around a scissor step')
    ap.add_argument('--cadence',type=float,nargs=5,
                    metavar=('START','END','COUNT','FIRST','DUTY'),
                    help='Alternate support between hits. FIRST is 0 for left or 1 for right.')
    ap.add_argument('--ankle-seed',type=float,default=0.,
                    help='Seed ankle poses from travel direction before the inverse solve')
    ap.add_argument('--jump',type=float,nargs=3,action='append',default=[],
                    metavar=('LOAD','LIFT','LAND'))
    ap.add_argument('--tuck',type=float,default=0.)
    ap.add_argument('--push',type=float,default=0.,help='Late two-foot impulse prior for --jump')
    ap.add_argument('--jump-share',type=float,default=0.,
                    help='Emphasize simultaneous support during the final push in inverse dynamics')
    ap.add_argument('--arc-weight',type=float,default=0.,help='Vertical ballistic seed for the jump fit')
    ap.add_argument('--land',type=float,nargs=2,action='append',default=[])
    ap.add_argument('--ramp',type=float,default=.23)
    ap.add_argument('--ready',type=float,nargs=7)
    ap.add_argument('--strength',type=float,default=1.)
    ap.add_argument('--prior',type=float,default=.52)
    ap.add_argument('--flip',type=int,nargs='*',default=[])
    ap.add_argument('--stages',type=float,nargs='+',default=[.045,.13,.35,.87,1.55,2.45])
    ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--iterations',type=int,default=108)
    ap.add_argument('--release',type=float,default=0.)
    ap.add_argument('--stride',type=float,help='Override position and velocity weighting during sprints')
    ap.add_argument('--recover-route',type=float,nargs=2,metavar=('BLEND','GAIN'),
                    help='Plan early braking and recovery after a reversal on the unfrozen interval')
    ap.add_argument('--run-match',type=Path,help='A matching g1_running training report')
    ap.add_argument('--run-gain',type=float,default=1.,help='Gain on horizontal displacement corrections')
    ap.add_argument('--run-integrated',action='store_true',
                    help='Use a consistent displacement and velocity curve for --run-match')
    ap.add_argument('--clearance',type=float,help='Soft peak clearance for a long step in metres')
    refit(ap.parse_args())


if __name__=='__main__':
    main()
