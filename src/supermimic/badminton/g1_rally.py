"""Live two-way G1 and shuttle simulation with 29 actuators per robot.

The G1s occupy opposite halves of the same metric court. Each floating-base
robot is integrated by the original native MuJoCo motor model. A common 5 g
point shuttle undergoes gravity, quadratic drag and a finite-mass normal
impact with the first intersecting moving string bed. No shot timing, target
or table of ball positions is passed into the contact solver.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .g1_fit import Solver
from .g1_servo import build,feedback,interpolated,bounded_torque
from .motor_assay import render_pose
from .video_pair import Air,opening,OFFSET,RADIUS,DRAG,CORK

MASS=.005
REST=.72


def exchange(velocity,face,n,response,mass=MASS):
    """Response is J M^-1 J^T n at the point of impact, in inverse kg."""
    approach=max(0.,float((face-velocity)@n))
    impulse=(1.+REST)*approach/(1./mass+n@response)
    return velocity+impulse*n/mass,-impulse*response


def required_speed(incoming,outgoing,n,response,mass=MASS):
    return float(incoming@n+((outgoing-incoming)@n)*(1.+mass*(n@response))/(1.+REST))


def reaction(m,d,site,n,p):
    """Inverse effective mass and generalized velocity response to unit impulse."""
    J=np.empty((3,m.nv))
    mujoco.mj_jac(m,d,J,None,p,m.site_bodyid[site])
    M=np.empty((m.nv,m.nv))
    mujoco.mj_fullM(m,d,M)
    impulse=np.linalg.solve(M,J.T@n)
    return J,impulse,J@impulse


class Player:
    def __init__(self,folder,skip=4,scale=1.,cap=.6,servo=0.,pupil=None,**params):
        data=json.loads((folder/'metrics.json').read_text())
        self.hand=data['hand']
        self.side=data['side']
        if pupil is not None:
            import torch
            from .g1_pupil import Pupil
            from .g1_program import execute
            torch.set_num_threads(1)
            self.ddp=True
            with np.load(folder/'reference.npz') as archive:
                self.plan=plan=execute(dict(archive),Pupil.load(pupil,self.hand))
        elif (folder/'finish.npz').exists():
            from .g1_finish import join
            self.ddp=True
            self.plan=plan=join(dict(np.load(Path(data['original'])/'control.npz')),
                                dict(np.load(folder/'finish.npz')))
        else:
            self.ddp=(folder/'control.npz').exists()
            self.plan=plan=dict(np.load(folder/('control.npz' if self.ddp else 'plan.npz')))
        self.m,self.d,self.mot=m,d,mot=build(self.hand)
        self.dt=dt=m.opt.timestep
        self.site=m.site('near/sweet_spot').id
        self.grip=m.site_bodyid[self.site]
        self.skip=skip
        self.scale,self.cap,self.servo=scale,cap,servo
        self.kp=m.actuator_gainprm[mot.a,0]
        self.kd=-m.actuator_biasprm[mot.a,2]
        self.limit=m.actuator_forcerange[mot.a,1]
        ticks=np.rint(plan['t']/dt).astype(int)
        self.delta=np.empty(m.nv*2)
        self.collision=mujoco.MjData(m)
        if self.ddp:
            self.index=ticks
            self.nom,self.speed=plan['q'],plan['v']
            self.K=plan['K']
            self.begin()
            return
        self.solver=Solver(m,mot)
        self.K=feedback(self.solver,plan,**params)
        self.index=np.unique(np.r_[np.arange(0,ticks[-1],skip),ticks]).astype(int)
        self.nom,self.speed,self.bins=interpolated(plan,self.index*dt)
        self.tau=plan['tau'][:,6:].copy()
        self.tau[0]=self.tau[1]
        self.tau[-1]=self.tau[-2]
        self.begin()

    def begin(self):
        mujoco.mj_resetData(self.m,self.d)
        if self.ddp:
            self.u=self.plan['ctrl'].copy()
        self.d.qpos[:]=self.nom[0]
        self.d.qvel[:]=self.speed[0]
        self.step=0
        self.previous=None
        self.last_contact=-1.

    def control(self,k):
        j=self.step
        if j>=len(self.index) or k!=self.index[j]:
            return
        self.step+=1
        m,d=self.m,self.d
        mujoco.mj_differentiatePos(m,self.delta[:35],1.,self.nom[j],d.qpos)
        self.delta[35:]=d.qvel-self.speed[j]
        if self.ddp:
            if j<len(self.u):
                corr=self.scale*(self.K[j]@self.delta)
                if self.cap>0.:
                    lim=self.cap*self.limit/self.kp
                    corr=np.clip(corr,-lim,lim)
                d.ctrl[self.mot.a]=self.u[j]+corr
            return
        i=self.bins[j]
        extra=bounded_torque(self.K[i],self.delta,self.kp,self.kd,self.limit,
                             self.scale,self.cap,self.servo)
        d.ctrl[self.mot.a]=self.nom[j,7:]+(self.tau[i]+self.kd*self.speed[j,6:]+extra)/self.kp
        mujoco.mj_forward(m,d)

    def collision_at(self,q,v,point,sign):
        d=self.collision
        d.qpos[:]=q
        d.qvel[:]=v
        mujoco.mj_fwdPosition(self.m,d)
        basis=d.site_xmat[self.site].reshape(3,3)
        centre=d.site_xpos[self.site]
        local=(point-centre)@basis
        n=sign*basis[:,2].copy()
        return local,n

    def intercept(self,t,air,ball):
        m,d=self.m,self.d
        if (t-self.last_contact<2.*self.dt or
                np.linalg.norm(d.qpos[:3]-ball[:3])>1.92):
            self.previous=None
            return None
        mujoco.mj_kinematics(m,d)
        R=d.xmat[self.grip].reshape(3,3)
        p=d.xpos[self.grip]+R@m.site_pos[self.site]
        z=(ball[:3]-p)@R[:,2]
        old=self.previous
        self.previous=(t,z,d.qpos.copy(),d.qvel.copy())
        if old is None:
            return None
        t0,z0,q0,v0=old
        sign=1. if z0>0. else -1.
        if abs(z0)<OFFSET or sign*z>=OFFSET:
            return None
        # Continuous pose on the last 0.5 ms physics step. Refine both the
        # intersection time and the geometric inclusion of the string ellipse.
        def at(w):
            stamp=t0+(t-t0)*w
            q=q0+(d.qpos-q0)*w
            q[3:7]/=np.linalg.norm(q[3:7])
            v=v0+(d.qvel-v0)*w
            y=air.state(stamp)
            point,axis=self.collision_at(q,v,y[:3],sign)
            return stamp,y,point,axis
        from scipy.optimize import brentq
        root=brentq(lambda u:sign*at(u)[2][2]-OFFSET,0.,1.,xtol=2.e-10)
        stamp,y,local,n=at(root)
        offset=np.linalg.norm(local[:2]/RADIUS)
        if offset>1.:
            return None
        # The contact lies on the spherical cork, not its centre.
        point=y[:3]-CORK*n
        J,unit,response=reaction(m,self.collision,self.site,n,point)
        face=J@self.collision.qvel
        if (face-y[3:])@n<=0.:
            return None
        outgoing,delta=exchange(y[3:],face,n,response)
        magnitude=MASS*((outgoing-y[3:])@n)
        return dict(time=float(stamp),point=y[:3].copy(),incoming=y[3:].copy(),
                    outgoing=outgoing,normal=n,face=face,impulse_ns=float(magnitude),
                    approach=float(n@(face-y[3:])),
                    offset=float(offset),effective_mass_kg=float(1./(n@response)),
                    recoil_mps=float(np.linalg.norm(delta)),dv=-unit*magnitude)


def nonfoot_floor(m,d,floor,soles):
    """Deepest non-foot ground contact at this instant, including the racket."""
    gap=0.
    name=None
    for c in d.contact:
        a,b=c.geom
        g=b if a==floor else a if b==floor else -1
        if g>=0 and g not in soles and c.dist<gap:
            gap=c.dist
            name=m.geom(g).name or m.body(m.geom_bodyid[g]).name
    return name,-gap


def recovery(players,start,seconds,commands=None,*,feedback=None):
    """Continue without another shuttle from the exact state at the whistle."""
    dt=players[0].dt
    n=int(round(seconds/dt))
    if n<1 or len(players)!=2 or players[1].dt!=dt:
        raise ValueError('Expected a positive two-player recovery interval')
    u=np.empty((n,2,29))
    q=np.empty((n+1,2,36))
    if feedback is not None and (commands is not None or len(feedback)!=len(players)):
        raise ValueError('Supply one feedback controller per player only for live recovery')
    if commands is not None and (commands.shape!=u.shape or not np.isfinite(commands).all()):
        raise ValueError('Malformed post-rally motor log')
    metrics=[]
    for side,p in enumerate(players):
        m,d=p.m,p.d
        floor=m.geom('floor').id
        soles=set(p.mot.foot_capsules.ravel().tolist())
        deepest=dict(geom=None,depth_m=0.)
        meter=getattr(p,'contact_audit',None)
        q[0,side]=d.qpos
        for j in range(n):
            if commands is not None:
                d.ctrl[p.mot.a]=commands[j,side]
            elif j:
                if feedback is not None and (start+j)%20==0:
                    feedback[side].observe(start+j,False)
                p.control(start+j)
            u[j,side]=d.ctrl[p.mot.a]
            mujoco.mj_step(m,d)
            if d.warning.number.any():
                raise ArithmeticError('Unstable recovery')
            q[j+1,side]=d.qpos
            name,depth=(nonfoot_floor(m,d,floor,soles) if meter is None else meter.floor_contact(d))
            if depth>deepest['depth_m']:
                deepest=dict(geom=name,depth_m=depth,after_s=j*dt)
        state=q[:,side]
        tilt=np.square(state[:,4:6]).sum(1)
        metrics.append(dict(duration_s=n*dt,nonfoot_floor=deepest,
                      min_height_m=float(state[:,2].min()),final_height_m=float(d.qpos[2]),
                      final_speed_mps=float(np.linalg.norm(d.qvel[:3])),
                      max_tilt_deg=float(np.degrees(2.*np.arcsin(np.sqrt(tilt.max().clip(0.,1.))))),
                      fell=bool((state[:,2]<.33).any() or (tilt>.41).any())))
    return dict(after_q=q,after_u=u),metrics


def simulate(players,serve,stop=None,aimer=None,save_inputs=False,tail=0.,cancel=None,*,samples=None):
    step=players[0].dt
    end=min(p.index[-1] for p in players)+round(tail/step)
    if stop is not None:
        end=min(end,round(stop/step))
    for p in players:
        p.begin()
    controls=[[] for p in players]
    initial=[np.r_[p.d.qpos,p.d.qvel] for p in players]
    air=opening(serve)
    arcs,hits,nets,frames=[],[],[],[]
    cross=None
    reason='end'
    cutoff=step*end
    fault='end'
    feed=isinstance(air,Air)
    if feed:
        # The incoming camera crop has no associated shot in the simulation.
        # Enforce its first fault, excluding its crossing from return counts.
        ends,cause=air.fault()
        if ends<cutoff:
            cutoff,fault=ends,cause
    for k in range(end+1):
        t=k*step
        if cancel is not None and cancel.requested and 0<k<end and t<cutoff:
            cutoff,fault=t,'interrupted'
        if t>=cutoff-1.e-12:
            t=cutoff
            reason=fault
        b=(samples.at(air,k,t) if samples is not None and isinstance(air,Air) else air.state(t))
        if cross is not None and cross<=t and cross<cutoff-1.e-8:
            nets.append(dict(time=cross,point=air.state(cross)[:3]))
            cross=None
        if aimer is not None and t<cutoff:
            aimer.observe(k,air,len(hits))
        for j,p in enumerate(players):
            p.control(k)
            if save_inputs and (k==0 or (p.step and p.index[p.step-1]==k)):
                controls[j].append((k,p.d.ctrl[p.mot.a].copy()))
        if reason=='end' and t<cutoff:
            candidates=[]
            for j,player in enumerate(players):
                hit=player.intercept(t,air,b)
                if hit is not None:
                    candidates.append(dict(hit,side=j))
            if candidates:
                item=min(candidates,key=lambda x:x['time'])
                j=item['side']
                if hits and (j==hits[-1]['side'] or len(nets)<len(hits)):
                    reason='double_hit'
                else:
                    # Equal and opposite mechanical impulse. No extra root
                    # support, position correction, or ball guidance.
                    players[j].d.qvel[:]+=item.pop('dv')
                    players[j].last_contact=item['time']
                    for p in players:
                        p.previous=None
                    hits.append(item)
                    air=Air(item['time'],item['point'],item['outgoing'])
                    arcs.append(air)
                    cross=air.net()
                    cutoff,fault=air.fault()
                    b=air.state(t)
        if any(p.d.qpos[2]<.33 or (p.d.qpos[4:6]@p.d.qpos[4:6]>.41) for p in players):
            reason='fall'
        if not feed and not hits and t>.8:
            reason='no_serve'
        if k%8==0 or k==end or reason!='end' or (hits and t-hits[-1]['time']<=step):
            frames.append((t,np.stack([p.d.qpos.copy() for p in players]),b.copy(),len(hits)-1))
        if k==end or reason!='end' or t>=cutoff-1.e-12:
            break
        for p in players:
            mujoco.mj_step(p.m,p.d)
            if p.d.warning.number.any():
                raise RuntimeError(f'MuJoCo warning at {t:.5f} s')
    t,q,ball,arc=map(np.stack,zip(*frames))
    x=np.stack([render_pose(q[:,i]) for i in range(2)],1)
    record=dict(t=t,x=x,q=q,ball=ball,arc=arc)
    if save_inputs:
        for j,control in enumerate(controls):
            ticks,values=map(np.stack,zip(*control))
            record[f'motor_ticks_{j}']=ticks
            record[f'motor_{j}']=values
            record[f'initial_{j}']=initial[j]
        record['physics_end']=np.array(k,dtype=np.int64)
        record['serve']=np.asarray(serve)
    info=dict(mode='actuated_guided',handedness=[p.hand for p in players],duration=float(t[-1]),
              contacts=len(hits),net_crossings=len(nets),fault=reason,mass=MASS,drag=DRAG,
              restitution=REST,hits=hits,nets=nets,assisted=True)
    if feed:
        info['opening']=np.asarray(serve)
    if aimer is not None:
        info['aim']=aimer.log
        info['balance']=[bal.log for bal in aimer.balance]
    return record,info


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plans',nargs=2,required=True,type=Path)
    p.add_argument('--pupils',nargs=2,type=Path,help='Motor models for stripped pose references')
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--skip',type=int,default=4)
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--cap',type=float,default=.6)
    p.add_argument('--servo',type=float,default=0.)
    p.add_argument('--stop',type=float)
    p.add_argument('--aim',action='store_true')
    p.add_argument('--fast-aim',action='store_true')
    p.add_argument('--rescue',type=float,default=0.,help='Re-plan from the nominal gait if projected drift exceeds this value')
    p.add_argument('--swing-clock',type=int,choices=range(1,6),default=1)
    p.add_argument('--swing-budget',type=float,default=0.)
    p.add_argument('--swing-chain',action='store_true')
    p.add_argument('--follow-through',type=int,default=0,
                   help='Servo ticks after impact to include in swing limit checks')
    p.add_argument('--guard-racket',type=float,default=0.)
    p.add_argument('--tuck',type=float,default=0.,
                   help='Preview clearance from the opposite arm before a swing in metres')
    p.add_argument('--shaft-guard',type=float,default=0.,
                   help='Preview racket shaft and torso or leg separation in balance control')
    p.add_argument('--shaft-sweep',type=float,default=0.,
                   help='Check racket shaft clearance inside the balance and arm control steps')
    p.add_argument('--joint-brake',type=float,default=0.)
    p.add_argument('--self-avoid',type=float,default=0.,
                   help='Self-contact penalty in balance and checked follow-through')
    p.add_argument('--check-follow',type=int,choices=range(9),default=0,
                   help='Recheck the next N servo ticks and refine risky arm movements')
    p.add_argument('--selective-brake',type=float,default=0.,
                   help='Refine only swings predicted to overshoot arm limits, seconds')
    p.add_argument('--swing-braking',type=float,default=0.,
                   help='Soft estimate of stopping distance at impact, in seconds')
    p.add_argument('--recover',type=float,default=0.)
    p.add_argument('--drift-cost',type=float,default=0.,help='Weight on projected velocity and position error')
    p.add_argument('--swing-support',type=float,default=0.,help='Replan leg support before a swing above this projected drift in metres')
    p.add_argument('--preview',type=int,default=30)
    p.add_argument('--lead',type=float,default=.091)
    p.add_argument('--drive-lead',type=float,default=0.,
                   help='Preparation in seconds for a drive after a flight of at least 1.2 s')
    p.add_argument('--lift-lead',type=float,default=0.,
                   help='Preparation in seconds for underhand lifts below 1.05 m')
    p.add_argument('--full-smash-lead',type=float,default=0.,
                   help='Guided preparation horizon in seconds for full-length smashes')
    p.add_argument('--net-buffer',type=float,default=0.,
                   help='Penalize predicted near-net shortfall in the arm solve, in metres')
    p.add_argument('--power-windup',type=float,default=0.,
                   help='Maximum additional preparation in seconds as target speed rises from 45 to 65 m/s')
    p.add_argument('--loops',type=int,default=8)
    p.add_argument('--trim',type=int,default=0)
    p.add_argument('--margin',type=float,default=0.,help='Swing arm joint clearance in radians')
    p.add_argument('--retries',type=int,choices=range(4),default=0)
    p.add_argument('--radius',type=float,default=0.,help='In-plane request variation in metres')
    p.add_argument('--intent',type=Path,help='Use receiver-zone priors to choose request directions')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--fraction',type=float,default=0.,
                   help='Radius fraction of the real string bed to allow in the aiming loss')
    p.add_argument('--tail',type=float,default=0.)
    p.add_argument('--after',type=float,default=0.,help='Additional seconds to test unassisted post-rally balance')
    p.add_argument('--save-inputs',action='store_true')
    p.add_argument('--serve-offset',type=float,nargs=3,default=[0.,0.,0.])
    return p


def main():
    p=parser()
    args=p.parse_args()
    source=json.loads((args.source/'metrics.json').read_text())
    players=[Player(folder,args.skip,args.scale,args.cap,args.servo,pupil=file)
             for folder,file in zip(args.plans,args.pupils or [None,None],strict=True)]
    aimer=None
    placement=None
    if args.radius or args.intent:
        from .g1_intent import Placement
        if not args.aim:
            p.error('Receiver variation requires --aim')
        placement=Placement.load(players,args.radius,args.seed,args.intent)
    if args.aim:
        from .g1_aim import RallyAimer
        aimer=RallyAimer(players,source['hits'],args.lead,args.loops,args.recover,args.preview,
                          args.trim,args.fraction,args.retries,placement,args.margin,
                          args.fast_aim,args.swing_budget,args.swing_clock,args.swing_chain,
                          args.guard_racket,args.joint_brake,args.follow_through,args.swing_braking,
                          args.selective_brake,args.check_follow,rescue=args.rescue,
                          full_smash=args.full_smash_lead,power=args.power_windup,drive=args.drive_lead,
                          net_buffer=args.net_buffer,self_avoid=args.self_avoid,
                          drift=args.drift_cost,lock=args.swing_support,shaft=args.shaft_guard,
                          sweep=args.shaft_sweep,lift=args.lift_lead,tuck=args.tuck)
    serve=np.array(source.get('opening',source['hits'][0]['point']),dtype=float)
    serve[:3]+=args.serve_offset
    out,info=simulate(players,serve,args.stop,aimer,args.save_inputs,args.tail)
    if placement:
        info['placement']=placement.log
    if args.after:
        if not args.save_inputs:
            raise ValueError('Post-rally balance check requires --save-inputs')
        extra,info['recovery']=recovery(players,int(out['physics_end']),args.after)
        out.update(extra)
    for j,h in enumerate(info['hits']):
        h['category']=source['hits'][j]['category']
    info['plans']=list(map(str,args.plans))
    info['config']=vars(args)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/'pair.npz',**out)
    (args.out/'metrics.json').write_text(json.dumps(info,default=lambda x: str(x) if isinstance(x,Path)
                                                        else x.tolist(),indent=2,allow_nan=False))
    print(info['duration'],info['contacts'],info['net_crossings'],info['fault'])


if __name__=='__main__':
    main()
