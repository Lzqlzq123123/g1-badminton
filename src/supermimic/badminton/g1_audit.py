"""Motor-only and free-flight audit of a two-robot G1 trial.

A second simulation shares the MuJoCo and impact implementation but receives
only the initial poses, velocities, held shuttle and motor inputs. In addition,
a separate RK45 solve checks all free flights and the incoming velocities. The
audit never imports a motion bank or any planned shot target.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.integrate import solve_ivp

from .deadline_native import LoadedSlip
from .g1_rally import Player,simulate,MASS,REST,CORK,nonfoot_floor,recovery
from .mimic_motor import build


def propulsion(t,load,jump):
    """Separate a flight phase from measured two-foot propulsion.

    This is an analysis convention for the simulation, not a BWF rule.
    Integrate measured floor-normal forces for the last 240 ms of stance.
    Require both feet to bear significant load at the same time and until
    shortly before takeoff. Earlier approach steps alone must not qualify.
    """
    if load.shape!=(len(t),2) or len(t)<2:
        raise ValueError('Expected two synchronized foot loads')
    missing=dict(bilateral=None,left_ns=None,right_ns=None,support_s=None)
    if not jump['both_feet_airborne'] or jump['flight_s']<.14 or jump['peak_low_foot_m']<.06:
        return missing
    end=jump['takeoff_s']
    if end is None or end-t[0]<.24-1.e-8 or end>t[-1]:
        return missing
    lo,hi=t.searchsorted([end-.24-1.e-8,end-1.e-8])
    dt=np.diff(t[lo:hi+1])
    pressure=load[lo:hi]
    if (not len(dt) or dt.min()<=0. or dt.max()>.01 or not np.isfinite(pressure).all()
            or pressure.min()<0.):
        raise ValueError('Invalid force history')
    force=dt@pressure
    support=pressure>=45.
    together=support.all(1)
    overlap=dt[together].sum()
    recent=support[t[lo:hi]>=end-.05-1.e-8].any(0)
    good=(overlap>=.04-1.e-8 and recent.all() and force.min()>=.15*force.sum())
    return dict(bilateral=bool(good),left_ns=round(float(force[0]),3),
                right_ns=round(float(force[1]),3),support_s=round(float(overlap),5))


def jump(t,sole,hit):
    above=sole.min(1)>.001
    i=int(abs(t-hit).argmin())
    a=b=i
    while a>0 and above[a-1] and above[i]:
        a-=1
    while b+1<len(t) and above[b+1] and above[i]:
        b+=1
    end=t[min(len(t)-1,b+1)]
    return dict(both_feet_airborne=bool(above[i]),flight_s=float(end-t[a] if above[i] else 0.),
                takeoff_s=float(t[a]) if above[i] else None,
                landing_s=float(end) if above[i] and b+1<len(t) else None,
                peak_low_foot_m=float(max(0.,sole[a:b+1].min(1).max())),
                nearest_tick_s=float(t[i]),left_m=float(sole[i,0]),right_m=float(sole[i,1]))


class ObstacleCheck:
    """Signed sphere-to-capsule clearance for the cork and non-string geoms."""
    def __init__(self,m):
        robot=m.body_rootid[m.geom_bodyid]==m.body('near/pelvis').id
        masks=robot&((m.geom_contype!=0)|(m.geom_conaffinity!=0))
        masks[m.geom('near/strings').id]=False
        self.geom=g=np.nonzero(masks)[0]
        types=m.geom_type[g]
        capsule=mujoco.mjtGeom.mjGEOM_CAPSULE
        if not np.all((types==capsule)|(types==mujoco.mjtGeom.mjGEOM_SPHERE)):
            raise ValueError('Non-string robot collision geoms must be capsules or spheres')
        self.radius=m.geom_size[g,0]+CORK
        self.extent=np.where(types==capsule,m.geom_size[g,1],0.)
        self.m=m
        self.lowest=None

    def gaps(self,d,point):
        axis=d.geom_xmat[self.geom,2::3]
        rel=point-d.geom_xpos[self.geom]
        along=np.einsum('ij,ij->i',axis,rel).clip(-self.extent,self.extent)
        return np.linalg.norm(rel-along[:,None]*axis,axis=1)-self.radius

    def observe(self,t,d,point):
        gap=self.gaps(d,point)
        j=gap.argmin()
        if self.lowest is None or gap[j]<self.lowest['gap_m']:
            self.lowest=dict(time_s=float(t),geom=self.m.geom(self.geom[j]).name,
                             gap_m=float(gap[j]))


class Operator(Player):
    """No feedback or shot data. Only integrate previous motor inputs."""
    def __init__(self,hand,record,j,sample_stride=4):
        self.ddp=False
        self.hand=hand
        self.m,self.d,self.mot=build(hand)
        self.dt=self.m.opt.timestep
        x=record[f'initial_{j}']
        self.nom=x[None,:36]
        self.speed=x[None,36:]
        self.ticks=record[f'motor_ticks_{j}']
        self.command=record[f'motor_{j}']
        end=int(record['physics_end'])
        if (not len(self.ticks) or self.ticks[0]!=0 or self.ticks[-1]>end or
                np.any(np.diff(self.ticks)<=0) or self.command.shape!=(len(self.ticks),29) or
                not np.isfinite(self.command).all()):
            raise ValueError('Expected finite commands and strictly increasing actuator ticks')
        self.index=np.unique(np.r_[self.ticks,end])
        self.site=self.m.site('near/sweet_spot').id
        self.grip=self.m.site_bodyid[self.site]
        self.collision=mujoco.MjData(self.m)
        self.scratch=mujoco.MjData(self.m)
        self.slip=LoadedSlip(self.m,self.mot)
        self.floor=self.m.geom('floor').id
        self.stride=sample_stride
        self.samples=[]
        self.max_external=0.
        self.penetration=0.
        self.body_contact=dict(geom=None,depth_m=0.)
        self.soles=set(self.mot.foot_capsules.ravel().tolist())
        self.worst_self=None
        self.obs=ObstacleCheck(self.m)

    def intercept(self,t,air,ball):
        # Evaluate at physics rate in the vicinity of this G1. Do not
        # insert an extra forward pass into the live MuJoCo integration.
        if np.linalg.norm(ball[:3]-self.d.qpos[:3])<=2.5:
            self.scratch.qpos[:]=self.d.qpos
            mujoco.mj_fwdPosition(self.m,self.scratch)
            self.obs.observe(t,self.scratch,ball[:3])
        return super().intercept(t,air,ball)

    def control(self,k):
        m,d=self.m,self.d
        if self.step<len(self.ticks) and k==self.ticks[self.step]:
            d.ctrl[self.mot.a]=self.command[self.step]
            self.step+=1
        if k%self.stride:
            return
        self.max_external=max(self.max_external,float(np.max(np.abs(d.qfrc_applied))),
                              float(np.max(np.abs(d.xfrc_applied))))
        scratch=self.scratch
        scratch.qpos[:]=d.qpos
        scratch.qvel[:]=d.qvel
        scratch.ctrl[:]=d.ctrl
        scratch.qacc_warmstart[:]=d.qacc_warmstart
        mujoco.mj_forward(m,scratch)
        ft=self.mot.sole_clearance(scratch)
        load=self.mot.loads(scratch)
        pressure=self.slip.measure(scratch)
        geom,depth=nonfoot_floor(m,scratch,self.floor,self.soles)
        if depth>self.body_contact['depth_m']:
            self.body_contact=dict(geom=geom,depth_m=depth,time_s=k*self.dt)
        for c in scratch.contact:
            if self.floor not in c.geom and -c.dist>self.penetration:
                self.penetration=-c.dist
                self.worst_self=dict(time_s=k*self.dt,
                    geoms=[m.geom(int(g)).name or m.body(m.geom_bodyid[g]).name for g in c.geom])
        torque=scratch.actuator_force[self.mot.a].copy()
        feet=scratch.xpos[[7,13]].copy()
        self.samples.append((k*self.dt,d.qpos.copy(),d.qvel.copy(),ft,load,pressure,torque,feet))

    def result(self):
        keys=('t','q','v','sole','load','slip','torque','feet')
        data=dict(zip(keys,map(np.asarray,zip(*self.samples)),strict=True))
        t,q,v,sole,load,slip,torque,feet=data.values()
        limit=self.m.actuator_forcerange[self.mot.a,1]
        frac=abs(torque)/limit
        bounds=self.m.jnt_range[1:]
        over=np.maximum(q[:,7:]-bounds[:,1],bounds[:,0]-q[:,7:]).clip(min=0.)
        speed=np.linalg.norm(v[:,:2],axis=1)
        path=np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1)
        separation=np.linalg.norm(feet[:,0,:2]-feet[:,1,:2],axis=1)
        step=int(round(.5/(t[1]-t[0]))) if len(t)>1 else 1
        travel=np.linalg.norm(q[step:,:2]-q[:-step,:2],axis=1)
        result=dict(hand=self.hand,seconds=float(t[-1]),path_m=float(path.sum()),
                    horizontal_peak_mps=float(speed.max()),horizontal_p95_mps=float(np.percentile(speed,95)),
                    max_half_second_distance_m=float(travel.max(initial=0.)),
                    max_feet_separation_m=float(separation.max()),both_airborne_peak_m=float(sole.min(1).max()),
                    airborne_time_s=float((sole.min(1)>.001).sum()*self.stride*self.dt),
                    joint_peak_rad_s=float(abs(v[:,6:]).max()),joint_p99_rad_s=float(np.percentile(abs(v[:,6:]),99)),
                    normalized_peak_torque=float(frac.max()),saturated_fraction=float(np.mean(frac>.999)),
                    max_joint_excess_rad=float(over.max()),max_external=self.max_external,
                    non_string_clearance=self.obs.lowest,
                    nonfoot_floor=self.body_contact,worst_self=self.worst_self,
                    self_penetration_m=self.penetration,max_sole_penetration_m=float(max(0.,-sole.min())),
                    min_root_height_m=float(q[:,2].min()),loaded_slip_mps=float(slip[:,0].sum()/max(1.,slip[:,1].sum())))
        return data,result


def independent_ball(trace,info):
    hits=info['hits']
    times=trace['t']
    errors=[0.]
    impulse=[0.]
    air=[0.]
    net=[]
    def rhs(_,y):
        v=y[3:]
        return np.r_[v,[0.,0.,-9.81]-float(info['drag'])*np.linalg.norm(v)*v]
    def plane(_,y):
        return y[0]
    # A clip can start mid-flight. Include that arc in the residual and
    # continuity checks but do not credit a return before the first swing.
    opening_gap=None
    if 'opening' in info:
        q=np.asarray(info['opening'],dtype=float)
        b=hits[0]['time'] if hits else float(times[-1])
        if q.shape!=(6,) or not np.isfinite(q).all() or q[2]<CORK or b<0.:
            raise ValueError('Invalid opening shuttle state')
        sol=solve_ivp(rhs,(0.,b),q,method='RK45',max_step=.005,
                      rtol=1.e-10,atol=1.e-11,events=plane,dense_output=True)
        if not sol.success:
            raise ArithmeticError(sol.message)
        ix=times<b if hits else times<=b
        if ix.any():
            err=sol.sol(times[ix]).T-trace['ball'][ix]
            errors.append(np.linalg.norm(err[:,:3],axis=1).max())
        if len(sol.y_events[0]):
            y=sol.y_events[0][0]
            opening_gap=float(y[2]-CORK-1.524-.026*(y[1]/3.05)**2)
        if hits:
            if (opening_gap is not None and opening_gap<=0.) or sol.y[2,-1]<CORK:
                raise ValueError('Opening flight ended before the first hit')
            air.append(np.linalg.norm(sol.y[:3,-1]-hits[0]['point']))
            air.append(np.linalg.norm(sol.y[3:,-1]-hits[0]['incoming']))
    for i,h in enumerate(hits):
        t=h['time']
        b=hits[i+1]['time'] if i+1<len(hits) else float(times[-1])
        pos=np.asarray(h['point'])
        v=np.asarray(h['incoming'])
        vf=np.asarray(h['face'])
        mass=h['effective_mass_kg']
        normal=np.asarray(h['normal'])
        measured=np.asarray(h['outgoing'])
        out=v+(1.+REST)*(normal@(vf-v))/(1.+MASS/mass)*normal
        impulse.append(np.linalg.norm(measured-out))
        if h['offset']>1.000001 or float((vf-v)@normal)<=0.:
            raise ValueError('Unphysical hit geometry')
        if b<=t:
            continue
        sol=solve_ivp(rhs,(t,b),np.r_[pos,out],method='RK45',max_step=.005,
                      rtol=1.e-10,atol=1.e-11,events=plane,dense_output=True)
        if not sol.success:
            raise ArithmeticError(sol.message)
        ix=(times>=t)&(times<b)
        if ix.any():
            err=sol.sol(times[ix]).T-trace['ball'][ix]
            errors.append(np.linalg.norm(err[:,:3],axis=1).max())
        if i+1<len(hits):
            before=hits[i+1]
            air.append(np.linalg.norm(sol.y[:3,-1]-before['point']))
            air.append(np.linalg.norm(sol.y[3:,-1]-before['incoming']))
        for y in sol.y_events[0]:
            net.append(float(y[2]-.013-1.524-.026*(y[1]/3.05)**2))
    return dict(max_position_error_m=float(max(errors)),max_continuity_error=float(max(air)),
                max_impulse_error_mps=float(max(impulse)),net_gap_m=net,opening_gap_m=opening_gap,
                legal_net_height_count=int(sum(x>0. for x in net)))

def recheck(trace,info):
    players=[Operator(hand,trace,j) for j,hand in enumerate(info['handedness'])]
    replay,run=simulate(players,trace['serve'])
    same_grid=np.array_equal(trace['t'],replay['t'])
    if same_grid:
        q_error=float(abs(trace['q']-replay['q']).max())
        ball_error=float(abs(trace['ball']-replay['ball']).max())
    else:
        q_error=ball_error=None
    report=dict(contacts=run['contacts'],net_crossings=run['net_crossings'],
                fault=run['fault'],duration=run['duration'],same_grid=same_grid,
                max_motor_q_error=q_error,max_ball_error=ball_error,robots=[],strokes=[])
    report['flight']=independent_ball(trace,info)
    if run['fault']=='fall':
        q=replay['q'][-1]
        report['during_falls']=((q[:,2]<.33)|((q[:,4:6]**2).sum(1)>.41)).tolist()
    if 'service' in info:
        from .g1_service import validate_serve,service_feet,formation
        rule=info['service']
        serve=validate_serve(run['hits'],rule['server'],rule['score'])
        station=formation(rule['score'])
        if run['hits']:
            serve['feet']=[service_feet(p,replay,run['hits'][0]['time'],j,station[j])
                           for j,p in enumerate(players)]
        if info['config'].get('steady_service'):
            from .g1_service import check_support
            serve=check_support(serve)
        report['service']=serve
    report['final_position']=replay['ball'][-1,:3].tolist()
    if 'after_u' in trace:
        if not same_grid:
            raise ValueError('Different impact times before recovery')
        extra,report['recovery']=recovery(players,int(trace['physics_end']),
                    len(trace['after_u'])*players[0].dt,trace['after_u'])
        if trace['after_q'].shape!=extra['after_q'].shape:
            raise ValueError('Mismatched post-rally trace')
        report['recovery_error']=float(np.max(abs(trace['after_q']-extra['after_q'])))
    allrows={}
    for j,p in enumerate(players):
        samples,metrics=p.result()
        report['robots'].append(metrics)
        allrows.update({f'{key}_{j}':a for key,a in samples.items()})
    for i,e in enumerate(run['hits']):
        j=e['side']
        t=allrows[f't_{j}']
        gaps=allrows[f'sole_{j}']
        k=int(np.argmin(abs(t-e['time'])))
        state=jump(t,gaps,e['time'])
        report['strokes'].append(dict(index=i+1,time=e['time'],side=j,
            push=propulsion(t,allrows[f'load_{j}'],state),
            position=e['point'].tolist(),outgoing_mps=float(np.linalg.norm(e['outgoing'])),
            string_radius_fraction=e['offset'],jump=state,load_n=allrows[f'load_{j}'][k].tolist()))
    return allrows,report


def audit(source,out):
    """Publish samples only after both motor and shuttle replays agree."""
    with np.load(source/'pair.npz') as file:
        trace=dict(file)
    info=json.loads((source/'metrics.json').read_text())
    data,report=recheck(trace,info)
    if (report['max_motor_q_error']!=0. or report['max_ball_error']!=0. or
        report['contacts']!=info['contacts'] or report['net_crossings']!=info['net_crossings'] or
        report['flight']['max_position_error_m']>1.e-5 or
        report['flight']['max_continuity_error']>1.e-5 or
        report['flight']['max_impulse_error_mps']>1.e-5 or
        report.get('recovery_error',0.)!=0. or
        report['flight']['legal_net_height_count']!=info['net_crossings']):
        raise RuntimeError('Motor or flight audit mismatch')
    payload=json.dumps(report,indent=2,allow_nan=False)
    out.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(out/'samples.npz',**data)
    (out/'metrics.json').write_text(payload)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    report=audit(args.source,args.out)
    print({k:v for k,v in report.items() if k not in ('robots','strokes','flight')})
    print('free-flight discrepancy',report['flight']['max_position_error_m'])


if __name__=='__main__':
    main()
