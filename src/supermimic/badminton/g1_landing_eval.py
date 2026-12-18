"""Isolate post-impact recovery failures by a verified motor re-integration.

The regression environment starts after a measured hit and contains no ball
or second player. Its results cannot count towards the length of a rally.
"""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np

from .g1_audit import Operator
from .g1_rally import Player,simulate
from .g1_landing import centre


class MotorLog(Operator):
    intercept=Player.intercept

    def control(self,k):
        if self.step<len(self.ticks) and k==self.ticks[self.step]:
            self.d.ctrl[self.mot.a]=self.command[self.step]
            self.step+=1


class Observe:
    def __init__(self,robots,info,hits=None):
        self.robots=robots
        self.info=info
        if 'decisions' in info:
            from .g1_benchmark import attribution
            self.requests=[index for _,index in attribution(info)]
        else:
            self.requests=list(range(len(info['requests'])))
        self.hits=None if hits is None else set(hits)
        if hits is not None and (not hits or min(hits)<1 or max(hits)>len(info['hits'])):
            raise ValueError('Select existing one-based impacts')
        self.log=[]
        self.balance=[]
        self.previous=0

    def observe(self,k,air,count):
        if k%20 or count<=self.previous:
            return
        self.previous=count
        h=self.info['hits'][count-1]
        index=self.requests[count-1]
        if index is None:
            if self.hits is not None and count in self.hits:
                raise ValueError('No swing plan for a passive touch')
            return
        r=self.info['requests'][index]
        if (r['stroke']!='Jump Smash' if self.hits is None else count not in self.hits):
            return
        j=h['side']
        player=self.robots[j]
        d=player.d
        end=self.info['aim'][index]['last']
        if k//20-end not in (0,1,2):
            raise ValueError('Inconsistent swing clock')
        self.log.append(dict(number=count,side=j,slot=r['skill'],after=k//20-end,
                    tick=k,q=d.qpos.tolist(),v=d.qvel.tolist(),warm=d.qacc_warmstart.tolist()))


def capture(trial,out,hits=None):
    info=json.loads((trial/'metrics.json').read_text())
    if info['mode']!='closed_loop_rally' or (info['config'].get('landing') and hits is None):
        raise ValueError('Select impacts explicitly to revisit landings in a corrected rally')
    with np.load(trial/'pair.npz') as f:
        trace=dict(f)
    robots=[MotorLog(hand,trace,j) for j,hand in enumerate(info['handedness'])]
    obs=Observe(robots,info,hits)
    motion,info2=simulate(robots,trace['serve'],aimer=obs)
    if (not obs.log or (hits is not None and {r['number'] for r in obs.log}!=set(hits)) or
        info2['contacts']!=info['contacts'] or
        not all(np.array_equal(motion[k],trace[k]) for k in ('t','q','ball'))):
        raise ValueError('Motor trace did not reproduce the point')
    for r in obs.log:
        i=r['side']
        folder=Path(info['config'][('near','far')[i]][r['slot']])
        j=json.loads((folder/'metrics.json').read_text())['lead']+r['after']
        with np.load(folder/'control.npz') as f:
            a=centre(robots[i].m,r['q'],r['v'])-centre(robots[i].m,f['q'][j],f['v'][j])
        print(r['number'],np.round(a,4),'predicted support shift',np.round(a[:2]+.34*a[2:],4),flush=True)
    with out.open('x') as f:
        json.dump(dict(trial=str(trial),cfg=info['config'],jumps=obs.log),f,allow_nan=False)

def recover(cfg,state,gain,projection,preview=None,commit=None,loops=None,minimum=0.):
    from .g1_aim import Balance
    from .g1_exchange import Athlete,update_balance
    from .g1_landing import place
    side,slot=state['side'],state['slot']
    files=cfg[('near','far')[side]]
    robot=Athlete([Path(files[j]) for j in (0,slot)],3.)
    if cfg.get('pupils'):
        import torch
        from .g1_pupil import Pupil,install
        torch.set_num_threads(1)
        install(robot.book,Pupil.load(cfg['pupils'][side],robot.hand))
    balance=Balance(robot,preview or cfg['preview'],commit or cfg['commit'],
                    loops or cfg['balance_loops'],cfg['recover'])
    lead=robot.docs[1]['lead']
    robot.prepare(lead,1)
    update_balance(balance,0,robot.free)
    d=robot.d
    i0=lead+state['after']
    robot.step=i0
    d.time=state['tick']*robot.dt
    d.qpos[:]=state['q']
    d.qvel[:]=state['v']
    d.qacc_warmstart[:]=state['warm']
    data=place(balance,gain,projection,minimum)
    worst=0.
    max_tilt=0.
    h=d.qpos[2]
    for i in range(i0,robot.free+48):
        balance.observe(i*20,i<=lead)
        robot.control(i*20)
        mujoco.mj_step(robot.m,d,nstep=20)
        if d.qfrc_applied.any() or d.xfrc_applied.any() or any(w.number for w in d.warning):
            raise ValueError('Invalid isolated simulation')
        err=np.linalg.norm(d.qpos[:2]-robot.nom[i+1,:2])
        h=min(h,d.qpos[2])
        tilt=d.qpos[4:6]@d.qpos[4:6]
        max_tilt=max(max_tilt,tilt)
        worst=max(worst,err)
        if d.qpos[2]<.33 or tilt>.41:
            break
    final=np.linalg.norm(d.qpos[:2]-robot.home[:2])
    speed=np.linalg.norm(d.qvel[:3])
    return dict(number=state['number'],gain=gain,projection=projection,**data,
                horizon=balance.horizon,commit=balance.commit,loops=balance.loops,
                fell=bool(h<.33 or max_tilt>.41),worst=worst,final=final,seconds=(i-i0+1)*.01,
                speed=speed,tilt=np.degrees(2.*np.arcsin(np.sqrt(max_tilt))),min_height=h)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--trial',type=Path)
    mode.add_argument('--states',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--hits',nargs='+',type=int)
    ap.add_argument('--gains',nargs='+',type=float,default=[0.,1.])
    ap.add_argument('--lookahead',type=float,default=.34)
    ap.add_argument('--horizon',type=int)
    ap.add_argument('--commit',type=int)
    ap.add_argument('--loops',type=int)
    ap.add_argument('--minimum',type=float,default=0.)
    args=ap.parse_args()
    if args.trial:
        return capture(args.trial,args.out,args.hits)
    cases=json.loads(args.states.read_text())
    with args.out.open('x') as f:
        for s in cases['jumps']:
            if args.hits and s['number'] not in args.hits:
                continue
            for g in args.gains:
                record=recover(cases['cfg'],s,g,args.lookahead,args.horizon,args.commit,args.loops,args.minimum)
                print(json.dumps(record,allow_nan=False),file=f,flush=True)
                print(s['number'],g,record['fell'],[round(record[k],4)
                      for k in ('worst','final','speed','tilt','seconds')],flush=True)


if __name__=='__main__':
    main()
