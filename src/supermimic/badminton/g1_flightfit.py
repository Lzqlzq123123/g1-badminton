"""Jointly fit physically reachable intercepts to the original camera track.

This is a pre-training tool. Optimize only a small set of 3D intercepts. The
result is a shot request file for the robot controller. Individual observed
video ball samples never enter the runtime physics or contact solver.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .g1_goals import goals,landing_point
from .video_flight import court_pixel,face_velocity,flight,shoot,DRAG


def length(x):
    return np.linalg.norm(x,axis=-1)


def overhead_caps(prior,cap,centers,xyz,extra):
    """Allow a higher *request* on observed overheads during an elevated pose.

    A generic standing limit truncated jumps before full-body optimization.
    Keep the radius and speed constraints, and never alter a measured lead-in.
    """
    if not 0.<=extra<=.42:
        raise ValueError('Invalid overhead height allowance')
    allowed=(prior[:,2]>1.72)&(centers[:,2]>=.92)&(xyz[:,2]>cap)
    allowed[0]=False
    ceiling=np.minimum(np.minimum(2.58,centers[:,2]+1.46),xyz[:,2])
    return np.where(allowed,np.maximum(cap,np.minimum(ceiling,cap+extra)),cap)


class Geometry:
    def __init__(self,t,cam,arc,tau,pixels,prior,xyz,centers,incoming0=None,landing=None,*,
                 same_side=False,speed_limit=None,overhead=0.,point_weight=1.):
        self.t=t
        self.incoming0=incoming0
        if same_side and landing is None:
            raise ValueError('An own-side finish needs an observed landing')
        self.same_side=same_side
        self.end=None if landing is None else landing_point(landing,prior[-1],t[-1],same_side=same_side)
        self.dt=np.diff(t if self.end is None else np.r_[t,self.end[3]])
        self.cam=cam
        self.arc=arc
        self.tau=tau
        self.pixels=pixels
        self.prior,self.xyz,self.centers=prior,xyz,centers
        n=len(t)
        if (n<2 or (self.dt<=0.).any() or any(a.shape!=(n,3) for a in (prior,xyz,centers))
            or arc.ndim!=1 or arc.shape!=tau.shape or pixels.shape!=(len(arc),2)
            or (arc<0).any() or (arc>=len(self.dt)).any() or (tau<0.).any()
            or (tau>self.dt[arc]).any() or (prior[1:,0]*prior[:-1,0]>=0.).any()):
            raise ValueError('Invalid shot geometry or observations outside the arc')
        _,self.planes,self.directions,speed=self.evaluate(prior)
        self.limit=np.maximum(23.,speed+.08)
        # Penalise excessive normal speeds even if the initial reconstruction
        # already required them. Retime neither the swing nor the flight.
        if speed_limit is not None:
            if not np.isfinite(speed_limit) or speed_limit<=0.:
                raise ValueError('Expected a positive finite racket speed in m/s')
            self.limit=np.minimum(self.limit,speed_limit)
        self.zcap=np.maximum(prior[:,2]+.025,np.minimum(centers[:,2]+1.213,2.16))
        self.ceiling=np.maximum(2.36,prior[:,2])
        if overhead:
            self.zcap=overhead_caps(prior,self.zcap,centers,xyz,overhead)
            self.ceiling=np.maximum(self.ceiling,self.zcap)
        if not 0.<point_weight<=6.:
            raise ValueError('Invalid weight on the 3D estimate')
        self.point_weight=point_weight
        if incoming0 is None:
            self.zcap[0]=1.15
        self.reach=np.maximum(1.08,length(prior-centers-[0.,0.,.245]))
        self.pxweight=np.sqrt(19./np.maximum(10,np.bincount(arc)[arc]))
        self.owner=None

    def evaluate(self,x):
        dt=self.dt
        if self.end is not None:
            # The floor is a fixed endpoint. It creates a flight segment but
            # neither an extra robot nor an additional optimizable strike.
            last=np.broadcast_to(self.end[:3],(*x.shape[:-2],1,3))
            x=np.concatenate((x,last),axis=-2)
        v=shoot(np.diff(x,axis=-2),dt,steps=25)
        dx,arrival=flight(v,dt,steps=25)
        incoming=np.zeros_like(v)
        if self.incoming0 is not None:
            incoming[...,0,:]=self.incoming0
        incoming[...,1:,:]=arrival[...,:-1,:]
        n,face=face_velocity(incoming,v)
        # Keep the terminal arc in image and strike costs. A failed block
        # can land in the player's own half without intersecting the net.
        k=len(dt)-int(self.same_side)
        dt=dt[:k]
        tc=dt*x[...,:k,0]/(x[...,:k,0]-x[...,1:k+1,0])
        rate=length(v[...,:k,:])*DRAG
        tc=np.expm1(np.log1p(rate*dt)*tc/dt)/rate
        for _ in range(5):
            ds,u=flight(v[...,:k,:],tc,steps=20)
            plane=x[...,:k,:]+ds
            tc=(tc-plane[...,0]/u[...,0]).clip(0.,dt)
        at=x[...,self.arc,:]+flight(v[...,self.arc,:],self.tau,steps=20)[0]
        return court_pixel(self.cam,at)-self.pixels,plane,n,length(face)

    def residual(self,x,visual):
        diff,plane,n,speed=self.evaluate(x)
        # Pseudo-Huber cost on the joint pixel distance retains the correct
        # gradient near a good match and bounds the effect of false detections.
        root=np.sqrt(2./(1.+np.sqrt(1.+(length(diff)/7.)**2)))
        photo=visual*diff*(root*self.pxweight/8.)[...,None]
        max_gap=length(x-self.centers-[0.,0.,.245])-self.reach
        hinge=lambda a:a.clip(min=0.)
        pos=np.concatenate([
            (x-self.prior)/[.28,.285,.23],self.point_weight*(x-self.xyz)/[.57,.35,.32],
            hinge(x[...,2]-self.zcap)[...,None]/.022,
            hinge(.34-x[...,2])[...,None]/.018,
            hinge(max_gap)[...,None]/.15,
            hinge(abs(x[...,1])-2.53)[...,None]/.035],axis=-1)
        gap=1.596+.026*(plane[...,1]/3.05)**2-plane[...,2]
        wide=abs(plane[...,1])-2.55
        if self.same_side:
            zero=np.zeros_like(speed[...,-1:])
            gap=np.concatenate((gap,zero),axis=-1)
            wide=np.concatenate((wide,zero),axis=-1)
        swing=np.concatenate([(n-self.directions)/.30,
            hinge(speed-self.limit)[...,None]/.35,
            hinge(gap)[...,None]/.005,
            hinge(wide)[...,None]/.05],axis=-1)
        if self.owner is None:
            self.owner=np.concatenate([np.repeat(self.arc,2),
                         np.repeat(np.arange(len(self.t)),pos.shape[-1]),
                         np.repeat(np.arange(len(self.dt)),swing.shape[-1])])
        return np.concatenate([v.reshape(*x.shape[:-2],-1) for v in (photo,pos,swing)],axis=-1)

    def jacobian(self,x,visual):
        # Only i-1, i and i+1 can affect the residual owned by i. Perturb
        # every third shot simultaneously and expand the banded Jacobian.
        n=len(x)
        group=((np.arange(n)[:,None]%3)*3+np.arange(3)).ravel()
        pattern=np.eye(9)[group].T.reshape(9,n,3)
        eps=1.e-5
        data=self.residual(x+eps*np.vstack([pattern,-pattern]),visual)
        grad=(data[:9]-data[9:])/(2.*eps)
        J=grad[group].T.copy()
        distant=abs(self.owner[:,None]-np.repeat(np.arange(n),3))>1
        J[distant]=0.
        return J[:,3:]


def reachable_box(points,lateral,rise):
    """Restrict height changes for strokes already at the G1 reach limit."""
    if lateral<=0. or rise<=0.:
        raise ValueError('Positive reach bounds required')
    radius=np.full(points.shape,float(lateral))
    radius[:,0]*=.81
    radius[:,2]=np.where(points[:,2]>1.72,rise,np.minimum(.33,lateral*.88))
    return radius


def arm_landing(observed,source):
    """Keep the ground measurement distinct from a G1 timing objective."""
    if 'target_landing' not in source:
        return observed
    target=np.asarray(source['target_landing'],float)
    if (observed is None or target.shape!=(4,) or not np.all(np.isfinite(target))
            or not np.array_equal(target[:3],observed[:3])
            or not 0.<=target[3]-observed[3]<=.30000001):
        raise ValueError('An adjusted final shot must retain the observed landing point')
    return target.tolist()


def refine(fit,visual=1.,iterations=24,reach=None,*,finish_slack=0.,adjust_shots=None):
    """Optimize selected contacts using both adjacent flights, preserving the rest."""
    seed=fit.prior
    active=np.ones(len(seed)-1,dtype=bool)
    if adjust_shots is not None:
        picks=np.asarray(adjust_shots)
        if (picks.ndim!=1 or not len(picks) or picks.dtype.kind not in 'iu' or
                picks.min()<2 or picks.max()>len(seed) or len(np.unique(picks))!=len(picks)):
            raise ValueError('Select unique non-serve strike numbers')
        active[:]=False
        active[picks-2]=True
    coords=np.repeat(active,3)
    initial=seed[1:][active].ravel()
    def expand(x):
        out=seed.astype(float,copy=True)
        out[1:][active]=x.reshape(-1,3)
        return out
    def jacobian(x):
        return fit.jacobian(x,visual)[:,coords]
    side=np.sign(seed[1:,0])
    lo,hi=np.where(side>0.,.53,-6.88),np.where(side>0.,6.88,-.53)
    bottom=np.column_stack([lo,np.tile([-2.64,.25],(len(lo),1))]).ravel()
    top=np.column_stack([hi,np.tile([2.64,2.36],(len(hi),1))]).ravel()
    top[2::3]=fit.ceiling[1:]
    if reach is not None:
        bottom=np.maximum(bottom,(seed-reach)[1:].ravel())
        top=np.minimum(top,(seed+reach)[1:].ravel())
    bottom,top=bottom[coords],top[coords]
    if finish_slack:
        if (not 0.<finish_slack<=.30 or fit.end is None or fit.same_side):
            raise ValueError('Only an over-net final shot may target a later landing')
        # A full-height net and a lower G1 strike may need a slower return.
        # Refit its launch speed, never the measured impact clock or pixels.
        duration=fit.end[3]-fit.t[-1]
        def residual(z):
            fit.dt[-1]=duration+z[-1]
            return np.r_[fit.residual(expand(z[:-1]),visual),z[-1]/.028]
        def jac(z):
            fit.dt[-1]=duration+z[-1]
            x=expand(z[:-1])
            block=jacobian(x)
            step=1.e-5
            fit.dt[-1]+=step
            plus=fit.residual(x,visual)
            fit.dt[-1]-=2.*step
            minus=fit.residual(x,visual)
            fit.dt[-1]=duration+z[-1]
            g=np.zeros((len(plus)+1,len(z)))
            g[:-1,:-1]=block
            g[:-1,-1]=(plus-minus)/(2.*step)
            g[-1,-1]=1./.028
            return g
        res=least_squares(residual,np.r_[initial,finish_slack/2.],jac=jac,
                          bounds=(np.r_[bottom,0.],np.r_[top,finish_slack]),
                          ftol=1.e-6,max_nfev=iterations)
        res.finish_offset=float(res.x[-1])
        fit.dt[-1]=duration+res.finish_offset
        return expand(res.x[:-1]),res
    res=least_squares(lambda x:fit.residual(expand(x),visual),initial,
                      jac=lambda x:jacobian(expand(x)),bounds=(bottom,top),
                      ftol=1.e-6,max_nfev=iterations)
    return expand(res.x),res


def align_hits(rows,centres,weight,landing=None,*,same_side=False,backoff=None):
    """Move requested intercepts within the observed arm workspace, not the shuttle."""
    if (len(centres)!=len(rows) or {i for i,_ in centres}!=set(range(len(rows)))
            or not 0.<=weight<=1.):
        raise ValueError('Expected one motor estimate for each racket contact')
    from .g1_goals import BlockedArc
    weights={i+1:weight for i,_ in centres if i}
    while True:
        changes={}
        for i,point in centres:
            if i:
                w=weights[i+1]
                changes[i+1]=np.asarray(rows[i]['point'])*(1.-w)+np.asarray(point)*w
        try:
            return goals(rows,changes,landing,same_side=same_side)
        except BlockedArc as exc:
            # Moving a late contact toward the string centre can send a
            # tight net exchange into the tape. Retain more of the observed
            # positions on just that arc. Recheck its neighbours as well.
            pair=[i for i in (exc.number,exc.number+1) if weights.get(i,0.)>0.]
            if not pair or backoff is None:
                raise
            for i in pair:
                weights[i]=.5*weights[i] if weights[i]>.015 else 0.
                backoff[i]=weights[i]


def motor_centres(source,folders):
    import mujoco
    from .mimic_motor import build
    samples=[]
    for j,folder in enumerate(folders):
        plan=dict(np.load(folder/'control.npz'))
        meta=json.loads((folder/'metrics.json').read_text())
        if meta['hand']!=source['handedness'][j] or meta['side']!=('near','far')[j]:
            raise ValueError('Unexpected controller assignment')
        m,d,_=build(meta['hand'])
        site=m.site('near/sweet_spot').id
        events=[(i,e) for i,e in enumerate(source['hits']) if e['side']==j]
        for k,(i,e) in zip(np.flatnonzero(plan['hits'][:,0]),events,strict=True):
            if abs(plan['t'][k]-e['time'])>m.opt.timestep*.51:
                raise ValueError('Controller and reference use different event times')
            d.qpos[:]=plan['q'][k]
            mujoco.mj_fwdPosition(m,d)
            n=d.site_xmat[site].reshape(3,3)[:,2]*plan['hits'][k,0]
            samples.append((i,d.site_xpos[site]+.017*n))
    return sorted(samples)


def observation_times(frames,labels,fps,t,ground_time=None):
    """Reassign boundary pixels after fitting sub-frame impact times.

    The initial corner-based labels may precede the fit by a fraction
    of a video frame. Keep the measurement on the camera's own clock.
    """
    edge=np.asarray(t) if ground_time is None else np.r_[t,ground_time]
    if (not fps>0. or len(edge)<2 or np.any(np.diff(edge)<=0.) or
            np.ndim(frames)!=1 or np.shape(frames)!=np.shape(labels) or
            np.any(labels<0) or np.any(labels>=len(edge)-1)):
        raise ValueError('Invalid time labels for flight fitting')
    times=frames/fps
    if (np.any(times<edge[0]) or np.any(times>edge[-1]) or
        np.any(times<edge[labels]-1./fps) or np.any(times>edge[labels+1]+1./fps)):
        raise ValueError('Unrelated frame and stroke labels')
    arc=np.minimum(np.searchsorted(edge,times,side='right')-1,len(edge)-2)
    return frames,arc,times-edge[arc]


def terminal_time(source,obs,video,delay):
    """Optionally adapt the time of an off-screen landing for G1 reach.

    The 3-D contact coordinates, all observed event clocks and the inverse
    flight record stay unchanged. Synchronization inherits the same delay.
    """
    old=float(source.get('landing_delay_s',0.))
    landing=source.get('landing')
    if landing is None and old==delay==0.:
        return None
    if landing is None or 'landing' not in obs:
        raise ValueError('Missing landing')
    actual=np.asarray(landing,float)
    target=np.asarray(obs['landing'],float).copy()
    if actual.shape!=(4,) or target.shape!=(4,):
        raise ValueError('Expected XYZ and time of landing')
    if old or delay:
        if (video.get('landing_observed') is not False or
                (old and source.get('landing_observed') is not False)
                or not 0.<=old<=.30 or not 0.<=delay<=.30 or (old and delay)):
            raise ValueError('Only a new, unobserved terminal time may be relaxed')
    target[3]+=old
    if not np.allclose(actual,target,rtol=0.,atol=.00001):
        raise ValueError('Goal and recorded landing disagree')
    target[3]+=delay
    return target.tolist()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','flight','video','out'):
        ap.add_argument('--'+arg,type=Path,required=True)
    ap.add_argument('--name',default='point_071')
    ap.add_argument('--visual',type=float,default=1.)
    ap.add_argument('--landing-delay',type=float,default=0.,
                    help='Extend only an inferred off-screen final flight, in seconds')
    ap.add_argument('--aerial-body',type=Path,
                    help='Check measured hip and ankle elevation on visible overheads')
    ap.add_argument('--finish-slack',type=float,default=0.,
                    help='Maximum additional flight time for the G1 finishing aim in seconds')
    ap.add_argument('--speed-limit',type=float,
                    help='Soft upper bound in m/s on normal racket speed during the camera fit')
    ap.add_argument('--reach',type=float,nargs=2,metavar=('LATERAL','OVERHEAD'))
    ap.add_argument('--adjust-shots',type=int,nargs='+',
                    help='Refit these 1-based non-serve targets only. Use the full pixel evidence.')
    ap.add_argument('--sync',type=Path,nargs=2,metavar=('NEAR','FAR'))
    ap.add_argument('--adjust',type=float,default=.92)
    ap.add_argument('--backoff',action='store_true',
                    help='Locally reduce synchronization if it would block the flight')
    ap.add_argument('--overhead',type=float,default=0.,
                    help='Height allowance at measured elevated overheads (m)')
    ap.add_argument('--point-weight',type=float,default=1.)
    ap.add_argument('--mix',type=float,default=1.)
    ap.add_argument('--iterations',type=int,default=24)
    cfg=ap.parse_args()
    if cfg.sync and (cfg.speed_limit is not None or cfg.overhead or cfg.point_weight!=1.
                     or cfg.adjust_shots):
        ap.error('Camera fitting options require an unsynchronized input')
    if cfg.backoff and not cfg.sync:
        ap.error('Local backoff needs joint motor trajectories')
    if cfg.finish_slack and (cfg.sync or cfg.landing_delay or cfg.mix!=1.):
        ap.error('Fit the final aim once with an unmixed reference')
    if not 0.<cfg.mix<=1. or cfg.visual<=0.:
        ap.error('Use a positive weight and a mixture fraction in (0, 1]')
    source=json.loads((cfg.source/'metrics.json').read_text())
    raw=np.load(cfg.video/(cfg.name+'.npz'))
    video=json.loads((cfg.video/(cfg.name+'.json')).read_text())
    if video['split']!='train':
        raise ValueError('Evaluation clips are not fit targets')
    obs=np.load(cfg.flight/(cfg.name+'.npz'))
    prior=np.asarray([e['point'] for e in source['hits']])
    t=np.asarray([e['time'] for e in source['hits']])
    idx=obs['measurement_frame'].astype(int)
    arc=obs['measurement_arc']
    incoming0=None
    if 'opening' in source:
        # The incoming flight is fixed by the start state and still included
        # in the independent whole-rally score.
        idx,arc=idx[arc>=0],arc[arc>=0]
        incoming0=np.asarray(source['hits'][0]['incoming'])
    landing=terminal_time(source,obs,video,cfg.landing_delay)
    old_arc=arc
    idx,arc,tau=observation_times(idx,old_arc,float(raw['fps']),t,
                                    None if landing is None else landing[3])
    own=bool(obs.get('same_side',False))
    centers=obs['centers']
    elevated=[]
    if cfg.aerial_body:
        from .g1_jump_view import raise_centres
        centers,elevated=raise_centres(cfg.aerial_body,cfg.name,raw,obs,t)
    target=arm_landing(landing,source)
    if target!=landing and not cfg.sync:
        ap.error('Start new fits from the measured ground contact')
    fit=Geometry(t,raw['camera'],arc,tau,raw['shuttle'][idx,:2],prior,obs['xyz'],centers,
                 incoming0,target,same_side=own,speed_limit=cfg.speed_limit,
                 overhead=cfg.overhead,point_weight=cfg.point_weight)
    corrections={} if cfg.backoff else None
    if cfg.sync:
        hits=align_hits(source['hits'],motor_centres(source,cfg.sync),cfg.adjust,target,
                        same_side=own,backoff=corrections)
        x=np.asarray([e['point'] for e in hits])
        solver=None
    else:
        reach=reachable_box(prior,*cfg.reach) if cfg.reach else None
        result,solver=refine(fit,cfg.visual,cfg.iterations,reach,finish_slack=cfg.finish_slack,
                             adjust_shots=cfg.adjust_shots)
        if cfg.finish_slack:
            target=[*landing[:3],landing[3]+solver.finish_offset]
        x=prior+cfg.mix*(result-prior)
        hits=goals(source['hits'],{j+1:y for j,y in enumerate(x) if j},target,same_side=own)
    delta=length(x-obs['xyz'])
    miss,planes,n,speed=fit.evaluate(x)
    meta=dict(mode='camera_fitted_targets',handedness=source['handedness'],hits=hits,
              reassigned_pixels=int(np.count_nonzero(arc!=old_arc)),
              settings=vars(cfg),source=str(cfg.source),distance_video_m=delta.tolist(),
              distance_previous_m=length(x-prior).tolist(),visual_median_px=float(np.median(length(miss))),
              visual_p90_px=float(np.percentile(length(miss),90)),min_height=float(planes[:,2].min()),
              max_string_speed=float(speed.max()),nfev=int(solver.nfev) if solver else 0,
              converged=bool(solver.success) if solver else None)
    if corrections is not None:
        meta['reduced_adjustments']=corrections
    if elevated:
        meta['aerial_measurements']=elevated
    if target!=landing:
        meta.update(target_landing=target,target_extra_s=target[3]-landing[3])
    if 'opening' in source:
        meta['opening']=source['opening']
    if landing is not None:
        meta['landing']=landing
        if video.get('landing_observed') is False:
            meta.update(landing_observed=False,landing_prior=obs['landing'].tolist(),
                        landing_delay_s=source.get('landing_delay_s',0.)+cfg.landing_delay)
        meta['same_side']=own
    cfg.out.mkdir(parents=True,exist_ok=False)
    (cfg.out/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False,default=str))
    print({k:v for k,v in meta.items() if isinstance(v,(float,bool,int))})
    print('mean distance to 3D estimate',delta.mean(),'prior',length(prior-obs['xyz']).mean())


if __name__=='__main__':
    main()
