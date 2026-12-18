"""Native 0.5 ms benchmark and 50 Hz inference for timed approach."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

from .deadline import Arrival


class NativeRunner:
    """NumPy execution for single-player control without torch dispatch per tick."""
    def __init__(self,model):
        self.layers=[] if model is None else [(m.weight.detach().cpu().numpy(),m.bias.detach().cpu().numpy())
               for m in model.actor if isinstance(m,torch.nn.Linear)]
        self.scales=np.array([.18,.14,.15,.22,.12,.10]*2+[.18,.11,.11])
        self.prev=np.zeros(19,np.float32)

    @classmethod
    def load(cls,path):
        if path=="heuristic":
            return cls(None)
        state=torch.load(path,map_location='cpu',weights_only=True)
        model=Arrival(state['obs_size'])
        model.load_state_dict(state['actor_critic'])
        return cls(model.eval())

    def snapshot(self):
        return self.prev.copy()

    def restore(self,state):
        self.prev=state.copy()

    def control(self,w,d,goal,heading,eta):
        p=w.pelvis
        R=d.xmat[p].reshape(3,3)
        yaw=np.arctan2(R[1,0],R[0,0])
        c,s=np.cos(yaw),np.sin(yaw)
        local=np.array([[c,s],[-s,c]])
        dv=d.qvel[w.angular-3:w.angular+3]
        root=d.qpos[w.model.jnt_qposadr[w.model.body_jntadr[p]]:][:3]
        err=local@(goal-root[:2])
        vel=local@dv[:2]
        angle=np.arctan2(np.sin(heading-yaw),np.cos(heading-yaw))
        if self.layers:
            feet=d.geom_xpos[w.foot_capsules].mean(1)
            obs=np.concatenate((err,vel,np.clip(err/max(.22,eta+.04),-3,3),
                [np.sin(angle),np.cos(angle),eta],R[2],dv[2:3],dv[3:]*.25,
                d.qpos[w.q],d.qvel[w.dq]*.05,np.clip(w.sole_clearance(d)*12.,-1.,3.),
                ((feet-root)@R).ravel()*2.,self.prev)).clip(-6.,6.).astype(np.float32)
            x=obs
            for i,(W,b) in enumerate(self.layers):
                x=W@x+b
                if i<len(self.layers)-1:
                    x=np.where(x>0,x,np.expm1(np.minimum(x,0.)))
            self.prev=.45*self.prev+.55*np.clip(x,-3.,3.)
        a=np.tanh(self.prev)
        vx,vy=(err-.145*vel)*(1.35/max(.26,min(.79,eta-.18)))+1.32*a[:2]
        vx,vy=max(-1.85,min(2.9,vx)),max(-2.05,min(2.05,vy))
        z=max(1.,np.hypot(vx/2.9,vy/2.05))
        cmd=np.array([vx/z,vy/z,max(-3.3,min(3.3,3.1*angle+2.25*a[2]))])
        return cmd,.74+.061*a[3],a[4:]*self.scales


def summarize(rows):
    def sub(mask):
        cases=[r for r in rows if mask(r)]
        return len(cases),sum(int(r['hit']) for r in cases)
    def mean(k):
        return float(np.mean([i[k] for i in rows]))
    total,arrivals=sub(lambda a:True)
    rev,revok=sub(lambda a:a['reverse'])
    long,longok=sub(lambda a:a['span']>=1.)
    return dict(attempts=total,arrivals=arrivals,reverse=rev,reverse_ok=revok,
                long=long,long_ok=longok,falls=sum(int(r['fall']) for r in rows),
                miss_m=mean("error"),speed=mean("speed"),slip=mean("slip"))


def courses(seed,n):
    rng=np.random.default_rng(seed)
    for k in range(n):
        side=1-2*(k%2)
        x,y=rng.uniform(.05,.68),side*rng.uniform(.85,1.75)
        if k%4>=2:
            x,y=rng.uniform(.85,1.65),side*rng.uniform(.05,.7)
            if (k//4)%2:
                x=-x
        t=round(rng.uniform(.86,1.40)*50)
        a=side*rng.uniform(.08,.78)
        yield [(x,y,a,t),(-.40*x,-.42*y,-.4*a,t+4),
               (-x,-y,-a,t-6),(.28*x,.32*y,.8*a,t+5),(0.,0.,0.,40)]


class LoadedSlip:
    def __init__(self,m,w):
        self.m=m
        self.floor=m.geom('floor').id
        self.foot=set(w.foot_capsules.flatten())
        self.jac=np.zeros((3,m.nv))
        self.force=np.zeros(6)
    def measure(self,d):
        slip=load=0.
        for i in range(d.ncon):
            c=d.contact[i]
            g,h=c.geom
            other=h if g==self.floor else g if h==self.floor else -1
            if other not in self.foot or c.efc_address<0:
                continue
            mujoco.mj_contactForce(self.m,d,i,self.force)
            w=max(0.,self.force[0])
            mujoco.mj_jac(self.m,d,self.jac,None,c.pos,self.m.geom_bodyid[other])
            slip+=w*np.linalg.norm(self.jac[:2]@d.qvel)
            load+=w
        return slip,load


def evaluate(model,n,seed,hand):
    from .deadline_warp import build_g1
    m,start,w,ready=build_g1(.0005,hand)
    initial=w.snapshot()
    runner=None if model in ('native','fast') else NativeRunner.load(model)
    meter=LoadedSlip(m,w)
    d=mujoco.MjData(m)
    results=[]
    for k,targets in enumerate(courses(seed,n)):
        mujoco.mj_copyData(d,m,start)
        w.restore(tuple(s.copy() if isinstance(s,np.ndarray) else s for s in initial))
        if runner:
            runner.prev.fill(0)
        failed=False
        for j,(x,y,angle,ticks) in enumerate(targets):
            goal=start.qpos[:2]+[x,y]
            origin=d.qpos[:2].copy()
            departure=goal-origin
            rev=departure@d.qvel[:2]<-.12
            fall=False
            sumslip=sumload=maxspeed=peak_turn=0.
            steps=0
            for t in range(ticks if not failed else 0):
                eta=(ticks-t)*.02
                ctrl=ready.copy()
                if runner:
                    cmd,height,delta=runner.control(w,d,goal,angle,eta)
                else:
                    limit=1.15
                    distance=np.linalg.norm(goal-d.qpos[:2])
                    if model=='fast' and eta>.30 and distance>.7:
                        limit=min(2.05,limit+1.6*(distance-.70))
                    cmd=w.command_to(d,goal,angle,speed=limit,lateral_speed=.8*limit)
                    height,delta=.74,0.
                w.apply(d,cmd,ctrl,height=height)
                ctrl[w.actuators]+=delta
                d.ctrl[:]=np.clip(ctrl,*m.actuator_ctrlrange.T)
                mujoco.mj_step(m,d,nstep=40)
                steps+=1
                slip,load=meter.measure(d)
                sumslip+=slip
                sumload+=load
                maxspeed=max(maxspeed,np.linalg.norm(d.qvel[:2]))
                peak_turn=max(peak_turn,abs(d.qvel[5]))
                if d.qpos[2]<.53 or d.xmat[w.pelvis,8]<.67:
                    fall=failed=True
                    break
            yaw=np.arctan2(d.xmat[w.pelvis,3],d.xmat[w.pelvis,0])
            err=np.linalg.norm(d.qpos[:2]-goal)
            hit=not failed and err<.36 and np.linalg.norm(d.qvel[:2])<1.5 and np.cos(angle-yaw)>.8 and d.xmat[w.pelvis,8]>.91
            results.append(dict(case=k,stage=j,error=float(err),heading=float(angle-yaw),
                hit=bool(hit),fall=fall,unavailable=failed and not fall,reverse=bool(rev),
                goal=[float(x),float(y)],span=float(np.linalg.norm(departure)),eta=ticks*.02,
                speed=float(maxspeed),peak_turn=float(peak_turn),slip=float(sumslip/max(1.,sumload)),
                ticks=steps,load_ns=float(sumload*.02)))
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--n',type=int,default=16)
    p.add_argument('--seed',type=int,default=68177)
    p.add_argument('--hand',default='right')
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True,exist_ok=False)
    for model in args.models:
        begin=perf_counter()
        rows=evaluate(model,args.n,args.seed,args.hand)
        valid=[r for r in rows if not r['unavailable']]
        summary=summarize(rows)
        summary.update(weighted_slip=float(sum(r['slip']*r['load_ns'] for r in valid)/max(1.,sum(r['load_ns'] for r in valid))),
                        peak_active_mean=float(np.mean([r['speed'] for r in valid])),
                        hit_by_stage=[sum(r['hit'] for r in rows if r['stage']==j) for j in range(5)])
        record=dict(model=model,wall_s=perf_counter()-begin,seed=args.seed,hand=args.hand,
                    summary=summary,rows=rows)
        (args.out/(Path(model).stem+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False))
        print(model,json.dumps(summary),record['wall_s'],flush=True)


if __name__=="__main__":
    main()
