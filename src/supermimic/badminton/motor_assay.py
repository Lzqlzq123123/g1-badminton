"""Independent motor-only verification of uninterrupted G1 tracking.

The test reconstructs each rollout using only the first state and subsequent
actuator commands. No shuttle is present here. Stroke errors are relative to
guide events and do not count as returns.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .deadline_native import LoadedSlip
from .mimic_motor import build
from .video_pair import OFFSET


def render_pose(q):
    rpy=Rotation.from_quat(q[:,3:7],scalar_first=True).as_euler('xyz')
    return np.column_stack([q[:,:3],np.unwrap(rpy,axis=0),q[:,7:]])


def difference(hit,center,normal,velocity):
    n=np.array(hit['normal'])
    sign=-1. if normal@n<0. else 1.
    delta=center+sign*normal*OFFSET-hit['point']
    angle=float(np.degrees(np.arccos(np.clip(abs(normal@n),0.,1.))))
    return dict(miss_m=float(np.linalg.norm(delta)),angle_deg=angle,
                normal_error_mps=float(abs(n@(velocity-hit['face']))),
                speed_mps=float(np.linalg.norm(velocity)))


def reconstruct(file,side,guide,hits,hand,sample_hz=200):
    data=dict(np.load(file))
    m,d,mot=build(hand)
    slip=LoadedSlip(m,mot)
    dt=m.opt.timestep
    steps=round(.02/dt)
    per=round(1./sample_hz/dt)
    if steps%per or abs(per*dt*sample_hz-1.)>1.e-9:
        raise ValueError('The sample period must divide the control period')
    site=m.site('near/sweet_spot').id
    mpos=np.empty((3,m.nv))
    target={round(h['time']/dt): (j+1,h) for j,h in enumerate(hits) if h['side']==side}
    mujoco.mj_resetData(m,d)
    d.qpos[:]=data['q'][0]
    d.qvel[:]=data['v'][0]
    d.ctrl[mot.a]=d.qpos[mot.q]
    mujoco.mj_forward(m,d)
    frames=[]
    tests=[]
    ssum=weight=peak=0.
    end=(len(data['q'])-1)*steps
    ticks=np.unique(np.r_[np.arange(0,end+1,per),[k for k in target if k<=end]]).astype(int)
    # At intermediate samples only the duplicate undergoes forward dynamics,
    # preserving solver warm-start state between motor updates.
    snap=mujoco.MjData(m)
    last=0
    for k in ticks:
        if k>last:
            mujoco.mj_step(m,d,nstep=int(k-last))
        last=k
        if k%steps==0:
            if k:
                mujoco.mj_forward(m,d)
            compare=float(abs(d.qpos-data['q'][k//steps]).max())
            peak=max(peak,compare)
            if compare>1.e-7:
                raise ValueError(f'Actuator trace mismatch at frame {k//steps}, error {compare}')
            out=d
        else:
            snap.qpos[:]=d.qpos
            snap.qvel[:]=d.qvel
            snap.ctrl[:]=d.ctrl
            snap.qacc_warmstart[:]=d.qacc_warmstart
            mujoco.mj_forward(m,snap)
            out=snap
        if k in target:
            index,hit=target[k]
            mujoco.mj_jacSite(m,out,mpos,None,site)
            metric=difference(hit,out.site_xpos[site],out.site_xmat[site].reshape(3,3)[:,2],mpos@out.qvel)
            metric.update(index=index,time=float(k*dt),sole_m=mot.sole_clearance(out).tolist(),
                          ground_n=mot.loads(out).tolist())
            tests.append(metric)
        if k%per==0:
            total,normal=slip.measure(out)
            weight+=normal
            ssum+=total
            frames.append((out.qpos.copy(),out.qvel.copy(),mot.sole_clearance(out),mot.loads(out)))
        if k%steps==0 and k<end:
            d.ctrl[mot.a]=data['ctrl'][k//steps]
    q,v,clearance,load=map(np.stack,zip(*frames))
    x=render_pose(q)
    t=np.arange(len(x))/sample_hz
    target_xy=np.stack([np.interp(t,guide['t'],a) for a in guide['x'][:,side,:2].T],1)
    xy_error=np.linalg.norm(x[:,:2]-target_xy,axis=1)
    horizontal=np.linalg.norm(v[:,:2],axis=1)
    feet=clearance.min(1)
    flying=(load.max(1)<1.)&(feet>.01)
    edge=np.flatnonzero(np.diff(np.r_[False,flying,False]))
    # Remove tiny free-joint oscillations from distance with a 50 ms chord.
    st=max(1,int(sample_hz*.05))
    path=np.linalg.norm(np.diff(np.vstack([x[::st,:2],x[-1,:2]]),axis=0),axis=1).sum()
    stats=dict(hand=hand,trace=str(file),duration=float(t[-1]),observed_events=len(tests),
               planned_events=len(target),max_q_error=peak,mean_xy_m=float(xy_error.mean()),
               p95_xy_m=float(np.percentile(xy_error,95)),path_m=float(path),
               load_weighted_slip_mps=float(ssum/max(weight,1.)),peak_mps=float(horizontal.max()),
               p95_mps=float(np.percentile(horizontal,95)),min_root_height_m=float(x[:,2].min()),
               peak_flight_m=float(feet.max()),flight_time_s=float(flying.sum()/sample_hz),
               max_airborne_s=float((edge[1::2]-edge[::2]).max(initial=0)/sample_hz),
               p99_joint_speed_rad_s=float(np.quantile(np.abs(v[:,6:]),.99)),
               peak_joint_speed_rad_s=float(np.abs(v[:,6:]).max()),events=tests)
    if tests:
        for key in ('miss_m','angle_deg','normal_error_mps'):
            a=np.array([e[key] for e in tests])
            stats['median_'+key]=float(np.median(a))
            stats['mean_'+key]=float(np.mean(a))
        stats['within_10_cm']=sum(e['miss_m']<=.10 for e in tests)
    return t,x,stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--traces',nargs=2,type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    guide=dict(np.load(args.source/'pair.npz'))
    info=json.loads((args.source/'metrics.json').read_text())
    stats=[]
    paths=[]
    for side,file in enumerate(args.traces):
        hand=info['handedness'][side]
        t,x,row=reconstruct(file,side,guide,info['hits'],hand)
        print({key:v for key,v in row.items() if key not in ('events','trace')},flush=True)
        stats.append(row)
        paths.append(x)
    n=min(map(len,paths))
    ball=np.zeros((n,6))
    ball[:,2]=-1.
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/'pair.npz',t=t[:n],x=np.stack([x[:n] for x in paths],axis=1),ball=ball)
    meta=dict(mode='actuated_dry',source=str(args.source),handedness=info['handedness'],
              duration=float(t[n-1]),policy_hz=50,physics_hz=2000,stats=stats)
    (args.out/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
