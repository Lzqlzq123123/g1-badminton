"""Whole-body G1 feedback on a dynamically optimized imitation target.

Only the actuator setpoints are applied in MuJoCo after initialisation.
The nominal contact forces inform the feedback design, not the simulator.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .g1_fit import Solver,pointer
from .mimic_motor import build
from .video_pair import Racket


def feedback(solver,plan,effort=.23,omega=62.,compliance=.035,loadcost=.48,
             posture=1.,velocity=1.,racket=1.,stick=.015):
    m=solver.free
    act=solver.mot.a
    n=len(plan['t'])
    data=np.stack([m.actuator_gainprm[act,0],-m.actuator_biasprm[act,2],m.actuator_forcerange[act,1]])
    par=np.asarray([effort,omega,compliance,loadcost,posture,velocity,racket,stick],float)
    if min(par[:3])<=0. or n<3:
        raise ValueError('Invalid LQR parameters')
    arrays=[data]
    for key,width in [('t',1),('q',36),('v',35),('a',35),('load',24),('hits',8)]:
        arrays.append(np.ascontiguousarray(plan[key],dtype=np.float64).reshape((n,width)))
    gain=np.empty((n,29,70))
    code=solver.lib.g1_lqr(pointer(m),n,solver.threads,m.site('near/sweet_spot').id,
                           *map(pointer,[*arrays,par,gain]))
    if code or not np.isfinite(gain).all():
        raise RuntimeError(f'LQR factorization failed at knot {code-1}')
    return gain


def interpolated(plan,t):
    grid=plan['t']
    after=np.searchsorted(grid,t,side='right').clip(1,len(grid)-1)
    before=after-1
    h=grid[after]-grid[before]
    w=((t-grid[before])/h).clip(0.,1.)[:,None]
    # Blend in the tangent space on each interval. Quaternions were
    # unwrapped at construction. Normalize after interpolation.
    q=(1.-w)*plan['q'][before]+w*plan['q'][after]
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    v=(1.-w)*plan['v'][before]+w*plan['v'][after]
    return q,v,np.where(w[:,0]<.5,before,after)


def actuation_map(m,d):
    """Linearize a change in applied joint torque at the current contact set."""
    if m.opt.cone!=mujoco.mjtCone.mjCONE_PYRAMIDAL:
        raise ValueError('Expected the original pyramidal contact model')
    A=np.empty((m.nv,m.nv))
    mujoco.mj_fullM(m,d,A)
    if d.nefc:
        if mujoco.mj_isSparse(m):
            jac=np.zeros((d.nefc,m.nv))
            for i,(offset,n) in enumerate(zip(d.efc_J_rowadr,d.efc_J_rownnz)):
                jj=slice(offset,offset+n)
                jac[i,d.efc_J_colind[jj]]=d.efc_J[jj]
        else:
            jac=d.efc_J.reshape(d.nefc,m.nv)
        # Some rows are marked quadratic at the zero-force edge of the
        # friction pyramid. Only loaded facets contribute to its tangent.
        active=d.efc_force>1.e-9
        J=jac[active]
        A+=J.T@(d.efc_D[active,None]*J)
    return np.linalg.solve(A,np.eye(m.nv)[:,6:])


def bounded_torque(gain,delta,kp,kd,lim,scale,cap,servo):
    torque=scale*(gain@delta)
    if cap>0.:
        torque=np.clip(torque,-cap*lim,cap*lim)
    if servo>0.:
        torque=torque-servo*(kp*delta[6:35]+kd*delta[41:])
    return torque


def trim(m,d,mot,lim,delta,nominal,weight,frequency=1.):
    """Control acceleration by redistributing bounded joint torque.

    The starting torque is the actual clipped actuator force. In flight
    the sensitivity automatically loses the support terms.
    """
    wn=frequency*np.array([15.,15.,19.,20.,20.,24.]+[42.,48.,48.,54.,62.,54.]*2+
                          [45.,46.,46.]+[66.,68.,66.,69.,78.,84.,84.]*2)
    sigma=np.array([3.,3.,5.,11.,11.,10.]+[27.,31.,29.,35.,58.,63.]*2+
                   [32.,36.,36.]+[62.,62.,65.,72.,85.,108.,108.]*2)
    target=nominal-wn*wn*delta[:35]-1.75*wn*delta[35:]
    delta_a=(target-d.qacc)/sigma
    jac=actuation_map(m,d)
    scaled=jac*lim[None]/sigma[:,None]
    H=scaled.T@scaled
    H.flat[::30]+=1./(weight*weight)
    rhs=scaled.T@delta_a
    base=d.actuator_force[mot.a]/lim
    step=np.linalg.solve(H,rhs)
    free=np.abs(step+base)<1.
    if not free.all() and free.any():
        step=np.clip(base+step,-1.,1.)-base
        step[free]+=np.linalg.solve(H[free][:,free],(rhs-H@step)[free])
    return np.clip(base+step,-1.,1.)*lim


def rollout(m,mot,plan,K,skip=4,initial=None,stop=None,feedback_scale=1.,fail_fast=True,
            feedforward=None,cap=0.,servo=0.,regulate=0.,frequency=1.):
    dt=m.opt.timestep
    ticks=np.rint(plan['t']/dt).astype(int)
    final=ticks[-1] if stop is None else min(ticks[-1],round(stop/dt))
    # Include every impact and phase boundary. This does not reset the state.
    idx=np.unique(np.r_[np.arange(0,final,skip),ticks[ticks<=final],final]).astype(int)
    t=idx*dt
    goal,speed,bins=interpolated(plan,t)
    kp=m.actuator_gainprm[mot.a,0]
    kd=-m.actuator_biasprm[mot.a,2]
    lim=m.actuator_forcerange[mot.a,1]
    tau=plan['tau'][:,6:].copy() if feedforward is None else feedforward
    tau[0]=tau[1]
    tau[-1]=tau[-2]
    site=m.site('near/sweet_spot').id
    jac,angular=np.empty((2,3,m.nv))
    d=mujoco.MjData(m)
    mujoco.mj_resetData(m,d)
    q0,v0=(goal[0],speed[0]) if initial is None else initial
    d.qpos[:]=q0
    d.qvel[:]=v0
    delta=np.empty(70)
    out={k:np.empty((len(idx),n)) for k,n in [('q',36),('v',35),('ctrl',29),('spot',3),
        ('normal',3),('speed',3),('omega',3),('clearance',2),('force',2),('action',29),('error',70)]}
    for j,k in enumerate(bins):
        mujoco.mj_differentiatePos(m,delta[:35],1.,goal[j],d.qpos)
        delta[35:]=d.qvel-speed[j]
        correction=bounded_torque(K[k],delta,kp,kd,lim,feedback_scale,cap,servo)
        d.ctrl[mot.a]=goal[j,7:]+(tau[k]+kd*speed[j,6:]+correction)/kp
        mujoco.mj_forward(m,d)
        if regulate:
            effort=trim(m,d,mot,lim,delta,plan['a'][k],regulate,frequency)
            d.ctrl[mot.a]=d.qpos[7:]+(effort+kd*d.qvel[6:])/kp
            mujoco.mj_forward(m,d)
        mujoco.mj_jacSite(m,d,jac,angular,site)
        out['q'][j]=d.qpos
        out['v'][j]=d.qvel
        out['ctrl'][j]=d.ctrl[mot.a]
        out['action'][j]=d.actuator_force[mot.a]
        out['spot'][j]=d.site_xpos[site]
        out['normal'][j]=d.site_xmat[site].reshape(3,3)[:,2]
        out['speed'][j]=jac@d.qvel
        out['omega'][j]=angular@d.qvel
        out['clearance'][j]=mot.sole_clearance(d)
        out['force'][j]=mot.loads(d)
        out['error'][j]=delta
        if fail_fast and (d.qpos[2]<.33 or d.xmat[mot.pelvis,8]<.18):
            break
        if j+1<len(idx):
            mujoco.mj_step(m,d,nstep=int(idx[j+1]-idx[j]))
            if any(w.number for w in d.warning):
                raise FloatingPointError(f'Physics warning after {t[j]:.4f}s')
    n=j+1
    out={k:a[:n] for k,a in out.items()}
    out['t']=t[:n]
    out['bin']=bins[:n]
    return out


def report(trace,plan):
    err=np.linalg.norm(trace['error'][:,:2],axis=1)
    n=np.flatnonzero(plan['hits'][:,0])
    hits=[]
    for i in n:
        j=np.searchsorted(trace['t'],plan['t'][i]-1.e-8)
        if j>=len(trace['t']):
            continue
        s,x,y,z,a,b,c,v=plan['hits'][i]
        N=np.array([a,b,c])
        face=s*trace['normal'][j]
        pos=trace['spot'][j]+face*.017
        delta=np.linalg.norm(pos-[x,y,z])
        deg=np.degrees(np.arccos(np.clip(N@face,-1.,1.)))
        hits.append(dict(time=float(trace['t'][j]),miss_m=float(delta),angle_deg=float(deg),
                         speed_error=float(trace['speed'][j]@N-v),feet=trace['clearance'][j].tolist()))
    return dict(seconds=float(trace['t'][-1]),end=float(plan['t'][-1]),
                fall=bool(trace['t'][-1]<plan['t'][-1]-.0001),mean_xy_m=float(err.mean()),
                max_xy_m=float(err.max()),p95_xy_m=float(np.percentile(err,95)),
                peak_speed=float(np.linalg.norm(trace['v'][:,:2],axis=1).max()),
                peak_lift=float(trace['clearance'].min(1).max()),
                min_root=float(trace['q'][:,2].min()),peak_rate=float(abs(trace['v'][:,6:]).max()),
                drive_mae=float(abs(trace['error'][:,6:35]).mean()),events=hits)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--skip',type=int,default=4)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--stop',type=float)
    p.add_argument('--feedback-scale',type=float,default=1.)
    p.add_argument('--cap',type=float,default=0.)
    p.add_argument('--servo',type=float,default=0.)
    p.add_argument('--regulate',type=float,default=0.)
    p.add_argument('--frequency',type=float,default=1.)
    p.add_argument('--effort',type=float,default=.23)
    p.add_argument('--omega',type=float,default=62.)
    p.add_argument('--compliance',type=float,default=.035)
    p.add_argument('--loadcost',type=float,default=.48)
    p.add_argument('--stick',type=float,default=.015)
    p.add_argument('--racket',type=float,default=1.)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    meta=json.loads((args.plan/'metrics.json').read_text())
    m,_,mot=build(meta['hand'])
    solver=Solver(m,mot,args.threads)
    plan=dict(np.load(args.plan/'plan.npz'))
    K=feedback(solver,plan,effort=args.effort,omega=args.omega,compliance=args.compliance,
               loadcost=args.loadcost,stick=args.stick,racket=args.racket)
    trace=rollout(m,mot,plan,K,args.skip,stop=args.stop,feedback_scale=args.feedback_scale,
                  cap=args.cap,servo=args.servo,regulate=args.regulate,frequency=args.frequency)
    doc=report(trace,plan)
    print(json.dumps(doc,allow_nan=False),flush=True)
    doc.update(config=vars(args),hand=meta['hand'],side=meta['side'])
    np.savez_compressed(args.out/'trace.npz',**trace)
    (args.out/'metrics.json').write_text(json.dumps(doc,default=str,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
